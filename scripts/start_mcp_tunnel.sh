#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# start_mcp_tunnel.sh
# ───────────────────
# Starts the MongoDB MCP Server (HTTP transport, localhost:3000) and a
# Cloudflare Quick Tunnel that exposes it as a public https://*.trycloudflare.com
# URL so Anthropic's Managed Agent runtime can reach it from the cloud.
#
# The tunnel URL is written to `.mcp_tunnel_url` in the repo root; the
# managed-agent setup reads that file on startup and re-creates the agent if
# the URL has changed (Quick Tunnels are ephemeral).
#
# Foreground script — Ctrl+C tears down both children cleanly.
# ─────────────────────────────────────────────────────────────────────────────
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Load .env so MONGO_URI is available for the MCP server
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

CONN="${MONGO_URI:-${MONGODB_URI:-}}"
if [[ -z "$CONN" ]]; then
    echo "✗ MONGO_URI / MONGODB_URI not set — cannot start MCP server" >&2
    exit 1
fi

MCP_PORT="${MCP_HTTP_PORT:-3030}"
MCP_HOST="${MCP_HTTP_HOST:-127.0.0.1}"
MCP_LOG="/tmp/mcp_server.log"
TUNNEL_LOG="/tmp/mcp_tunnel.log"
URL_FILE="$REPO_ROOT/.mcp_tunnel_url"
MCP_PID_FILE="$REPO_ROOT/.mcp_server.pid"
TUNNEL_PID_FILE="$REPO_ROOT/.mcp_tunnel.pid"

cleanup() {
    echo
    echo "▶ Stopping tunnel + MCP server…"
    [[ -f "$TUNNEL_PID_FILE" ]] && kill "$(cat "$TUNNEL_PID_FILE")" 2>/dev/null || true
    [[ -f "$MCP_PID_FILE" ]] && kill "$(cat "$MCP_PID_FILE")" 2>/dev/null || true
    rm -f "$URL_FILE" "$MCP_PID_FILE" "$TUNNEL_PID_FILE"
    echo "✓ Stopped."
}
trap cleanup INT TERM EXIT

# ── Kill any leftovers from a previous (crashed) run ────────────────────────
for f in "$TUNNEL_PID_FILE" "$MCP_PID_FILE"; do
    if [[ -f "$f" ]]; then
        kill "$(cat "$f")" 2>/dev/null || true
        rm -f "$f"
    fi
done

# ── 1. Spawn MongoDB MCP server on localhost:$MCP_PORT ──────────────────────
if lsof -nP -iTCP:"$MCP_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "✗ Port ${MCP_PORT} already in use — set MCP_HTTP_PORT to a free port" >&2
    lsof -nP -iTCP:"$MCP_PORT" -sTCP:LISTEN >&2
    exit 1
fi
echo "▶ Starting mongodb-mcp-server on ${MCP_HOST}:${MCP_PORT}…"
: > "$MCP_LOG"
MDB_MCP_CONNECTION_STRING="$CONN" \
    npx -y mongodb-mcp-server@latest \
        --transport http \
        --httpHost "$MCP_HOST" \
        --httpPort "$MCP_PORT" \
        > "$MCP_LOG" 2>&1 &
MCP_PID=$!
echo "$MCP_PID" > "$MCP_PID_FILE"

# Wait for the server to be listening (max ~60 s — npx may need to download)
for i in $(seq 1 120); do
    if ! kill -0 "$MCP_PID" 2>/dev/null; then
        echo "✗ MCP server (pid $MCP_PID) exited before binding — see $MCP_LOG" >&2
        tail -30 "$MCP_LOG" >&2
        exit 1
    fi
    if nc -z "$MCP_HOST" "$MCP_PORT" 2>/dev/null; then
        break
    fi
    sleep 0.5
done
if ! nc -z "$MCP_HOST" "$MCP_PORT" 2>/dev/null; then
    echo "✗ MCP server failed to bind ${MCP_HOST}:${MCP_PORT} — see $MCP_LOG" >&2
    tail -30 "$MCP_LOG" >&2
    exit 1
fi
echo "✓ MCP server up (pid $MCP_PID)  log: $MCP_LOG"

# ── 2. Spawn Cloudflare Quick Tunnel (HTTP/2 to bypass QUIC port blocks) ────
echo "▶ Starting Cloudflare Quick Tunnel → http://${MCP_HOST}:${MCP_PORT}…"
: > "$TUNNEL_LOG"
cloudflared tunnel \
    --url "http://${MCP_HOST}:${MCP_PORT}" \
    --protocol http2 \
    > "$TUNNEL_LOG" 2>&1 &
TUNNEL_PID=$!
echo "$TUNNEL_PID" > "$TUNNEL_PID_FILE"

# Poll the tunnel log for the *.trycloudflare.com URL (max ~30 s)
TUNNEL_URL=""
for i in $(seq 1 60); do
    TUNNEL_URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -1 || true)
    [[ -n "$TUNNEL_URL" ]] && break
    sleep 0.5
done
if [[ -z "$TUNNEL_URL" ]]; then
    echo "✗ Tunnel never reported a public URL — see $TUNNEL_LOG" >&2
    tail -30 "$TUNNEL_LOG" >&2
    exit 1
fi

# Wait for the tunnel to actually register a connection (so it's reachable)
for i in $(seq 1 60); do
    if grep -q "Registered tunnel connection" "$TUNNEL_LOG"; then
        break
    fi
    sleep 0.5
done

printf '%s\n' "$TUNNEL_URL" > "$URL_FILE"
echo "✓ Tunnel up (pid $TUNNEL_PID)  log: $TUNNEL_LOG"
echo
echo "  Public URL:  $TUNNEL_URL"
echo "  Saved to:    $URL_FILE"
echo
echo "── ready ── press Ctrl+C to stop ──"

# Poll-loop instead of `wait -n` so we work on macOS bash 3.2 too. Exits as
# soon as either child dies *or* Cloudflare revokes the Quick Tunnel
# registration (silent failure mode that breaks the managed agent on the
# first MCP call). The EXIT trap handles cleanup.
while kill -0 "$MCP_PID" 2>/dev/null && kill -0 "$TUNNEL_PID" 2>/dev/null; do
    # Quick Tunnel revoked mid-life: cloudflared stays alive and keeps
    # re-registering but Cloudflare answers "Unauthorized: Tunnel not found"
    # every retry. Two occurrences = not a transient blip.
    REVOKED=$(grep -c "Unauthorized: Tunnel not found" "$TUNNEL_LOG" 2>/dev/null || echo 0)
    if [[ "$REVOKED" -ge 2 ]]; then
        echo "✗ Cloudflare revoked the Quick Tunnel (Unauthorized: Tunnel not found, x${REVOKED})." >&2
        echo "  Restart this script to get a fresh https://*.trycloudflare.com URL." >&2
        break
    fi
    sleep 2
done
if ! kill -0 "$MCP_PID" 2>/dev/null; then
    echo "✗ MCP server (pid $MCP_PID) exited — see $MCP_LOG" >&2
    tail -20 "$MCP_LOG" >&2
elif ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "✗ Tunnel (pid $TUNNEL_PID) exited — see $TUNNEL_LOG" >&2
    tail -20 "$TUNNEL_LOG" >&2
fi
exit 1
