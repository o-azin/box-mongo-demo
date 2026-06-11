"""
chat_memory.py
──────────────
MongoDB Atlas–backed conversational memory for the RAG tab.

Uses langchain_mongodb.MongoDBChatMessageHistory — the official
LangChain × MongoDB partnership package — to persist multi-turn chat
sessions in Atlas. Each session is identified by a UUID stored in
Streamlit session state, so refreshes preserve the conversation but
separate browser tabs get separate sessions.

Why Atlas (vs. process-local memory):
  • Persistence across page reloads and demo restarts
  • Showcases another LangChain × MongoDB integration point
  • Same Atlas cluster already powers vector search — one backend

Per-turn UI metadata (retrieved chunks, the LLM-rewritten search query,
the original raw question) round-trips through BaseMessage.additional_kwargs.
"""

import os
import uuid
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_mongodb.chat_message_histories import MongoDBChatMessageHistory

load_dotenv(override=True)  # .env wins over stale shell exports

CHAT_COLLECTION = "rag_chat_history"


def _connection_string() -> str:
    return os.environ["MONGO_URI"]


def _db_name() -> str:
    return os.environ.get("MONGO_DB_NAME", "box_invoices")


def get_history(session_id: str) -> MongoDBChatMessageHistory:
    """LangChain chat-history handle for a session, backed by Atlas."""
    return MongoDBChatMessageHistory(
        connection_string=_connection_string(),
        session_id=session_id,
        database_name=_db_name(),
        collection_name=CHAT_COLLECTION,
    )


def new_session_id() -> str:
    """Generate a fresh session id for a new conversation."""
    return f"rag-{uuid.uuid4()}"


def append_user(session_id: str, content: str) -> None:
    get_history(session_id).add_message(HumanMessage(content=content))


def append_assistant(
    session_id: str,
    content: str,
    chunks: list[dict] | None = None,
    rewritten_query: str | None = None,
    original_question: str | None = None,
    typo_correction: dict | None = None,
    vendor_search: dict | None = None,
) -> None:
    """
    Persist an assistant turn with rich UI metadata.

    Metadata is stuffed into BaseMessage.additional_kwargs so it
    round-trips through MongoDBChatMessageHistory's BSON serializer.
    Embeddings are stripped to keep documents small.

    typo_correction: {"original": str, "corrected": str, "score": float}
        Surfaces the silent Atlas Search fuzzy fix done before retrieval.
    vendor_search:   {"query": str, "results": list[dict]}
        Carries hybrid-search results when the assistant turn is a
        "find similar vendors" response instead of document RAG.
    """
    extra: dict[str, Any] = {}
    if chunks is not None:
        extra["chunks"] = [
            {k: v for k, v in c.items() if k != "embedding"}
            for c in chunks
        ]
    if rewritten_query:
        extra["rewritten_query"] = rewritten_query
    if original_question:
        extra["original_question"] = original_question
    if typo_correction:
        extra["typo_correction"] = typo_correction
    if vendor_search:
        extra["vendor_search"] = vendor_search
    get_history(session_id).add_message(
        AIMessage(content=content, additional_kwargs=extra)
    )


def load_turns(session_id: str) -> list[dict]:
    """
    Load all turns as plain dicts (the shape the dashboard render loop
    expects). Rich metadata is pulled back out of additional_kwargs.
    """
    out: list[dict] = []
    for msg in get_history(session_id).messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        item: dict[str, Any] = {"role": role, "content": msg.content}
        for key in ("chunks", "rewritten_query", "original_question",
                    "typo_correction", "vendor_search"):
            val = msg.additional_kwargs.get(key)
            if val is not None:
                item[key] = val
        out.append(item)
    return out


def clear(session_id: str) -> None:
    """Drop every message for a session (idempotent)."""
    get_history(session_id).clear()
