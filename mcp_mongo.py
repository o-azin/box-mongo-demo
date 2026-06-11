"""
mcp_mongo.py
────────────
MongoDB MCP Server integration with a persistent session pool.

Spawns the official `mongodb-mcp-server` npm package as a stdio subprocess
once per process and reuses the same MCP session for every tool call.
This eliminates the ~2–4 s `npx` cold-start that a per-call spawn pays
each time, bringing typical tool dispatch to ~50–150 ms.

The pool lives on a dedicated background event loop; sync callers submit
coroutines into it via `asyncio.run_coroutine_threadsafe`, making it safe
to call from Streamlit / LangGraph / threads without owning an asyncio
context yourself.

Public surface:
  • `call_mcp_tool(name, args)` — async, returns text payload
  • `call_tool_sync(name, args)` — sync wrapper, used by dashboard + data layer
  • `list_mcp_tools()` / `list_tools_sync()` — tool discovery
  • `health_check()` — readiness probe for UI badges
  • `shutdown_pool()` — clean teardown (tests + atexit)

Writes are enabled by default. Set `MCP_READ_ONLY=1` to start the server
with `--readOnly` (only `find` / `aggregate` / `count` / etc. registered).
"""

import asyncio
import atexit
import logging
import os
import shutil
import threading
from concurrent.futures import Future
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# Errors that mean "the stdio subprocess / session is gone — restart the pool".
_DEAD_SESSION_ERRORS: tuple[type[BaseException], ...] = (
    ClosedResourceError, BrokenResourceError, EndOfStream,
)

load_dotenv(override=True)  # .env wins over stale shell exports
log = logging.getLogger(__name__)


def _resolve_npx() -> str:
    """Locate a working `npx` binary.

    Resolution order:
      1. `MCP_NPX_PATH` env override (lets ops pin a specific Node install)
      2. `shutil.which("npx")` against the current PATH (plus common Homebrew
         locations injected so we still find it when launched from GUIs like
         Streamlit that inherit a stripped PATH)
      3. Hard-fail with an actionable error.
    """
    override = os.environ.get("MCP_NPX_PATH")
    if override and os.path.exists(override):
        return override

    extra = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
    search_path = os.pathsep.join([os.environ.get("PATH", ""), *extra])
    found = shutil.which("npx", path=search_path)
    if found:
        return found

    raise RuntimeError(
        "Could not find `npx` on PATH. Install Node.js (>= 20.19) via "
        "`brew install node`, or set MCP_NPX_PATH to an `npx` binary."
    )


# Resolve lazily so importing the module never throws.
_NPX_PATH_CACHE: str | None = None


def npx_path() -> str:
    global _NPX_PATH_CACHE
    if _NPX_PATH_CACHE is None:
        _NPX_PATH_CACHE = _resolve_npx()
    return _NPX_PATH_CACHE


MONGO_URI = os.environ.get("MONGO_URI") or os.environ.get("MONGODB_URI", "")
MONGO_DB = os.environ.get("MONGO_DB_NAME", "box_invoices")


def _server_params() -> StdioServerParameters:
    """Build the stdio server parameters for mongodb-mcp-server."""
    if not MONGO_URI:
        raise RuntimeError(
            "MONGO_URI (or MONGODB_URI) is not set. The MCP server cannot "
            "connect to Atlas without a connection string."
        )
    npx = npx_path()
    # Ensure the dir containing npx is on PATH so the spawned `node` binary
    # is the same one `npx` resolves against.
    npx_dir = os.path.dirname(npx)
    args = ["-y", "mongodb-mcp-server@latest"]
    if os.environ.get("MCP_READ_ONLY", "").lower() in ("1", "true", "yes"):
        args.append("--readOnly")
    return StdioServerParameters(
        command=npx,
        args=args,
        env={
            **os.environ,
            "MDB_MCP_CONNECTION_STRING": MONGO_URI,
            "PATH": f"{npx_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        },
    )


# ── Session pool ─────────────────────────────────────────────────────────────
#
# One persistent stdio session, owned by a background event loop on its own
# daemon thread. Sync callers submit coroutines into the loop via
# `run_coroutine_threadsafe`; async callers can also `await pool.call_async(...)`
# from any loop (the future is awaited cross-loop).

_POOL_START_TIMEOUT_S = float(os.environ.get("MCP_POOL_START_TIMEOUT_S", "60"))
_POOL_CALL_TIMEOUT_S = float(os.environ.get("MCP_POOL_CALL_TIMEOUT_S", "60"))


def _extract_text(result) -> str:
    """Concatenate every text fragment from an MCP CallToolResult."""
    parts: list[str] = []
    for content in result.content:
        if hasattr(content, "text"):
            parts.append(content.text)
        elif hasattr(content, "data"):
            parts.append(str(content.data))
    return "\n".join(parts) if parts else str(result)


class MCPSessionPool:
    """Single persistent MCP stdio session bound to a background event loop."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._shutdown_evt: asyncio.Event | None = None
        self._session_task: asyncio.Task | None = None
        self._start_lock = threading.Lock()
        self._tool_names: list[str] = []

    # ── lifecycle ────────────────────────────────────────────────────────────

    def _session_is_live(self) -> bool:
        """The session is only usable while its holder task is still running."""
        return (
            self._session is not None
            and self._session_task is not None
            and not self._session_task.done()
        )

    def start(self) -> None:
        with self._start_lock:
            if self._loop is not None and self._session_is_live():
                return
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(
                    target=self._loop.run_forever,
                    daemon=True, name="mcp-pool-loop",
                )
                self._thread.start()
            self._session = None
            fut = asyncio.run_coroutine_threadsafe(self._init(), self._loop)
            fut.result(timeout=_POOL_START_TIMEOUT_S)

    async def _init(self) -> None:
        self._shutdown_evt = asyncio.Event()
        ready = asyncio.Event()

        async def _hold_session() -> None:
            params = _server_params()
            try:
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        try:
                            tools = await session.list_tools()
                            self._tool_names = [t.name for t in tools.tools]
                        except Exception:
                            self._tool_names = []
                        self._session = session
                        ready.set()
                        await self._shutdown_evt.wait()
            finally:
                self._session = None
                if not ready.is_set():
                    ready.set()

        self._session_task = asyncio.create_task(_hold_session())
        await ready.wait()
        if self._session is None:
            exc = self._session_task.exception() if self._session_task.done() else None
            raise RuntimeError(f"MCP session failed to initialize: {exc}")

    def shutdown(self) -> None:
        if self._loop and self._shutdown_evt:
            try:
                self._loop.call_soon_threadsafe(self._shutdown_evt.set)
            except RuntimeError:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        if self._loop and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except RuntimeError:
                pass
        self._loop = None
        self._thread = None
        self._session = None

    # ── dispatch ─────────────────────────────────────────────────────────────

    def _submit_call(self, tool_name: str, arguments: dict,
                     timeout: float | None) -> str:
        fut: Future[str] = asyncio.run_coroutine_threadsafe(
            self._call(tool_name, arguments), self._loop,
        )
        return fut.result(timeout=timeout or _POOL_CALL_TIMEOUT_S)

    def _force_restart(self) -> None:
        """Tear down a dead session and re-initialize on the same loop."""
        with self._start_lock:
            if self._loop and self._shutdown_evt:
                try:
                    self._loop.call_soon_threadsafe(self._shutdown_evt.set)
                except RuntimeError:
                    pass
            if self._session_task is not None and self._loop and not self._loop.is_closed():
                try:
                    fut = asyncio.run_coroutine_threadsafe(
                        self._await_task_done(), self._loop)
                    fut.result(timeout=5)
                except Exception:
                    pass
            self._session = None
            self._session_task = None

    async def _await_task_done(self) -> None:
        if self._session_task is None:
            return
        try:
            await asyncio.wait_for(self._session_task, timeout=4)
        except Exception:
            pass

    def call_sync(self, tool_name: str, arguments: dict,
                  timeout: float | None = None) -> str:
        self.start()
        try:
            return self._submit_call(tool_name, arguments, timeout)
        except _DEAD_SESSION_ERRORS as exc:
            log.warning("MCP session died (%s) — restarting pool and retrying once",
                        type(exc).__name__)
            self._force_restart()
            self.start()
            return self._submit_call(tool_name, arguments, timeout)

    async def _call(self, tool_name: str, arguments: dict) -> str:
        if self._session is None:
            raise RuntimeError("MCP session not initialized")
        result = await self._session.call_tool(tool_name, arguments)
        return _extract_text(result)

    def tool_names(self) -> list[str]:
        self.start()
        return list(self._tool_names)


_POOL: MCPSessionPool | None = None
_POOL_LOCK = threading.Lock()


def _pool() -> MCPSessionPool:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = MCPSessionPool()
        return _POOL


def shutdown_pool() -> None:
    """Tear down the singleton pool. Safe to call multiple times."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.shutdown()
            _POOL = None


atexit.register(shutdown_pool)


# ── Public API — routes through the pool ─────────────────────────────────────

async def list_mcp_tools() -> list[dict]:
    """List all tools the MCP server exposes (cached after first call)."""
    names = await asyncio.get_event_loop().run_in_executor(None, _pool().tool_names)
    return [{"name": n, "description": ""} for n in names]


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    """Async wrapper for a single MCP tool call (uses the persistent session)."""
    return await asyncio.get_event_loop().run_in_executor(
        None, _pool().call_sync, tool_name, arguments,
    )


def list_tools_sync() -> list[dict]:
    """Synchronous list of MCP tool names (cached after pool init)."""
    return [{"name": n, "description": ""} for n in _pool().tool_names()]


def call_tool_sync(tool_name: str, arguments: dict) -> str:
    """Synchronous MCP tool call routed through the persistent pool."""
    return _pool().call_sync(tool_name, arguments)


def health_check() -> dict:
    """Lightweight readiness probe for UI badges.

    Returns ``{"ok": bool, "npx": str | None, "tools": int, "error": str | None}``.
    Never raises — every failure mode is captured in the dict.
    """
    info: dict = {"ok": False, "npx": None, "tools": 0, "error": None}
    try:
        info["npx"] = npx_path()
    except Exception as e:
        info["error"] = str(e)
        return info
    if not MONGO_URI:
        info["error"] = "MONGO_URI / MONGODB_URI not set"
        return info
    try:
        tools = list_tools_sync()
        info["tools"] = len(tools)
        info["ok"] = True
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


if __name__ == "__main__":
    """Quick test: list available tools and run a sample query."""
    logging.basicConfig(level=logging.INFO)
    print("🔌  Connecting to MongoDB MCP Server...\n")

    try:
        tools = list_tools_sync()
    except Exception as e:
        print(f"❌  MCP server failed to start: {type(e).__name__}: {e}")
        raise SystemExit(1)

    print(f"📋  Available tools ({len(tools)}):")
    for t in tools:
        print(f"  • {t['name']}: {t['description'][:80]}")

    print("\n🔍  Running find on ap_documents collection...")
    result = call_tool_sync("find", {
        "collection": "ap_documents",
        "database": MONGO_DB,
        "filter": {"doc_type": "invoice"},
        "limit": 5,
    })
    print(result)
