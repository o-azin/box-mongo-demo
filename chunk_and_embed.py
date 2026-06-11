"""
chunk_and_embed.py
──────────────────
LangChain + MongoDB partnership integration for unstructured data handling.

Uses the official `langchain-mongodb` and `langchain-voyageai` packages
from the LangChain × MongoDB partnership to build a complete RAG pipeline:

  1. Fetch document text from Box (via Box AI)
  2. Chunk with LangChain RecursiveCharacterTextSplitter
  3. Embed + store via MongoDBAtlasVectorSearch + VoyageAIEmbeddings
     (one call — the partnership package handles embed + index together)

This is the "Unstructured Data Handling" pillar:
  Process large files via Box APIs → chunk with LangChain →
  embed via Voyage AI → index in MongoDB Atlas for scalable retrieval.
"""

import logging
import os

from dotenv import load_dotenv
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_voyageai import VoyageAIEmbeddings
from pymongo import MongoClient, ASCENDING
from pymongo.operations import SearchIndexModel

load_dotenv(override=True)  # .env wins over stale shell exports
log = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBED_MODEL = "voyage-3-large"
EMBED_DIMS = 1024
COLLECTION_NAME = "document_chunks"
INDEX_NAME = "chunk_vector_index"

# Default chunking strategy used when callers don't specify one. Kept as a
# module-level constant so the dashboard, agent, and any future scripts share
# the same default.
DEFAULT_STRATEGY = "recursive"

# Catalogue of supported strategies surfaced in the UI selector. Each entry
# documents the splitter class, what `chunk_size` means for it, and a short
# one-liner used as the dropdown help text. Order is the dropdown order.
STRATEGIES: dict[str, dict] = {
    "recursive": {
        "label": "Recursive character (default)",
        "size_unit": "chars",
        "description": (
            "Tries paragraph → line → sentence → word → char separators in order. "
            "Best general-purpose splitter for prose and structured documents."
        ),
        "supports_size": True,
        "supports_overlap": True,
    },
    "character": {
        "label": "Fixed-size character",
        "size_unit": "chars",
        "description": (
            "Naive baseline: splits on a single separator (\\n\\n) and packs to size. "
            "Useful for showing why structure-aware splitters retrieve better."
        ),
        "supports_size": True,
        "supports_overlap": True,
    },
    "token": {
        "label": "Token-based (tiktoken)",
        "size_unit": "tokens",
        "description": (
            "Splits on token boundaries via tiktoken — chunks line up exactly with "
            "what the embedding model will see, so cost and context windows are predictable."
        ),
        "supports_size": True,
        "supports_overlap": True,
    },
    "semantic": {
        "label": "Semantic (Voyage embeddings)",
        "size_unit": "n/a",
        "description": (
            "Uses Voyage embeddings to detect topic shifts and break there. "
            "Chunks follow meaning, not character counts — slowest, but highest fidelity."
        ),
        "supports_size": False,
        "supports_overlap": False,
    },
}

_client: MongoClient | None = None


def _get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(os.environ["MONGO_URI"])
    return _client


def _get_embeddings() -> VoyageAIEmbeddings:
    """
    LangChain VoyageAI embedding model — from the langchain-voyageai package.

    `batch_size=128` overrides the package's default of 7 for voyage-3-large
    (the if/else chain in the SDK has no branch for voyage-3-large and falls
    back to DEFAULT_BATCH_SIZE=7). 128 fits any normal invoice's chunks in a
    single Voyage round-trip on Tier 3, eliminating sequential mini-batches.
    """
    return VoyageAIEmbeddings(
        model=EMBED_MODEL,
        voyage_api_key=os.environ["VOYAGE_API_KEY"],
        batch_size=128,
    )


_CHUNK_BTREE_INDEXES_READY = False


def _ensure_chunk_btree_indexes(collection) -> None:
    """B-tree indexes for the non-vector access paths on `document_chunks`.

    `chunk_and_store` deletes any prior chunks for a file before re-inserting,
    and `search_chunks` filters by box_file_id when scoped to a single file —
    both hit `box_file_id` as the primary predicate.
    """
    global _CHUNK_BTREE_INDEXES_READY
    if _CHUNK_BTREE_INDEXES_READY:
        return
    try:
        collection.create_index([("box_file_id", ASCENDING)])
        collection.create_index([("box_file_id", ASCENDING),
                                 ("chunk_index", ASCENDING)])
        _CHUNK_BTREE_INDEXES_READY = True
    except Exception as exc:
        log.warning("⚠️  Could not ensure document_chunks B-tree indexes: %s", exc)


def _ensure_vector_search_index(collection) -> None:
    """
    Idempotently create the Atlas Vector Search index on `document_chunks`
    if it does not already exist. Atlas builds the index asynchronously
    (typically 30–60s) — chunks added before the build completes will be
    picked up automatically once the index is READY.
    """
    _ensure_chunk_btree_indexes(collection)
    try:
        existing = {idx.get("name") for idx in collection.list_search_indexes()}
        if INDEX_NAME in existing:
            return
        model = SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": EMBED_DIMS,
                        "similarity": "cosine",
                    }
                ]
            },
            name=INDEX_NAME,
            type="vectorSearch",
        )
        collection.create_search_index(model=model)
        log.info("🍃 Created Atlas Vector Search index '%s' on %s",
                 INDEX_NAME, collection.name)
    except Exception as exc:
        log.warning("⚠️  Could not ensure vector search index '%s': %s",
                    INDEX_NAME, exc)


def _get_vector_store() -> MongoDBAtlasVectorSearch:
    """
    MongoDBAtlasVectorSearch — from the langchain-mongodb partnership package.

    This single object handles:
      - Embedding text via VoyageAI
      - Storing documents + vectors in MongoDB Atlas
      - Similarity search via Atlas Vector Search
    """
    client = _get_client()
    db_name = os.environ.get("MONGO_DB_NAME", "box_invoices")
    collection = client[db_name][COLLECTION_NAME]
    _ensure_vector_search_index(collection)

    return MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=_get_embeddings(),
        index_name=INDEX_NAME,
        text_key="chunk_text",
        embedding_key="embedding",
    )


# ── Text Splitter Factory ────────────────────────────────────────────────────

def _make_splitter(strategy: str, chunk_size: int, chunk_overlap: int):
    """
    Build the LangChain splitter for the named strategy.

    Raises ValueError on an unknown strategy. The semantic splitter is imported
    lazily so the optional `langchain-experimental` dep isn't required at import
    time when only character/token strategies are in use.
    """
    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    if strategy == "character":
        return CharacterTextSplitter(
            separator="\n\n",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    if strategy == "token":
        return TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if strategy == "semantic":
        from langchain_experimental.text_splitter import SemanticChunker
        return SemanticChunker(_get_embeddings())
    raise ValueError(
        f"Unknown chunking strategy {strategy!r}. "
        f"Supported: {sorted(STRATEGIES)}"
    )


# ── Core Functions ───────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    strategy: str = DEFAULT_STRATEGY,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into chunks using the requested LangChain strategy."""
    return _make_splitter(strategy, chunk_size, chunk_overlap).split_text(text)


def get_box_file_text(file_id: str, max_retries: int = 4, initial_delay: float = 1.0) -> str:
    """
    Get text content from a Box file using Box AI.

    Fast path: when `extract_invoice` has already pulled the verbatim text in
    parallel with the structured extract, it is sitting in the in-process
    cache — return it immediately and skip the Box round-trip entirely.

    Slow path (fallback): newly-uploaded files are not immediately indexed by
    Box AI — calls made before indexing finishes return HTTP 412
    ("precondition_failed: The resource has been modified"). We retry with
    exponential backoff so the parallel chunking thread can wait for Box.
    """
    from box_extractor import pop_box_text
    cached = pop_box_text(file_id)
    if cached is not None:
        log.info("⚡ Using pre-fetched Box text for %s (%d chars)", file_id, len(cached))
        return cached

    import time
    from box_extractor import get_box_client
    from box_sdk_gen import (
        AiItemAsk, AiItemAskTypeField, CreateAiAskMode,
    )
    from box_sdk_gen.box.errors import BoxAPIError

    client = get_box_client()
    delay = initial_delay
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.ai.create_ai_ask(
                mode=CreateAiAskMode.SINGLE_ITEM_QA,
                prompt=(
                    "Extract and return the complete text content of this document "
                    "verbatim. Include all text exactly as it appears."
                ),
                items=[
                    AiItemAsk(id=file_id, type=AiItemAskTypeField.FILE)
                ],
            )
            return response.answer or ""
        except BoxAPIError as exc:
            status = getattr(getattr(exc, "response_info", None), "status_code", None)
            # 412 = file still being indexed by Box AI; 404 can also occur briefly
            if status in (404, 412) and attempt < max_retries:
                log.info(
                    "⏳ Box AI not ready for file %s (HTTP %s) — retry %d/%d in %.1fs",
                    file_id, status, attempt, max_retries, delay,
                )
                time.sleep(delay)
                delay = min(delay * 1.6, 20.0)
                last_exc = exc
                continue
            last_exc = exc
            break
        except Exception as exc:
            last_exc = exc
            break

    log.warning("⚠️  Could not get text from Box file %s: %s", file_id, last_exc)
    return ""


def chunk_and_store(
    file_id: str,
    file_name: str,
    text: str | None = None,
    strategy: str = DEFAULT_STRATEGY,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict:
    """
    Full LangChain + MongoDB pipeline:
      1. Get text from Box
      2. Chunk with the requested LangChain strategy
      3. Embed + store via MongoDBAtlasVectorSearch (langchain-mongodb)

    All chunks share the `document_chunks` collection but are tagged with
    `chunk_strategy` so different strategies can coexist for the same file.
    Re-running with a new strategy replaces only that file's prior chunks
    (regardless of the strategy that produced them) so the demo always shows
    the most recently chosen strategy in the live dashboard.

    Returns a summary dict with chunk count, strategy, and status.
    """
    if strategy not in STRATEGIES:
        return {"status": "error",
                "message": f"Unknown chunking strategy {strategy!r}",
                "chunks": 0}

    if text is None:
        text = get_box_file_text(file_id)

    if not text or not text.strip():
        return {"status": "error", "message": "No text content found", "chunks": 0}

    chunks = chunk_text(text, strategy=strategy,
                        chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    log.info(
        "📄 LangChain split '%s' into %d chunks (strategy=%s, size=%d, overlap=%d)",
        file_name, len(chunks), strategy, chunk_size, chunk_overlap,
    )

    vector_store = _get_vector_store()

    # Replace any prior chunks for this file across every strategy so the
    # collection always reflects the most recent chunking decision per file.
    vector_store.collection.delete_many({"box_file_id": file_id})

    metadatas = [
        {
            "box_file_id": file_id,
            "file_name": file_name,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "chunk_chars": len(chunk),
            "chunk_strategy": strategy,
            "chunk_size_param": chunk_size,
            "chunk_overlap_param": chunk_overlap,
        }
        for i, chunk in enumerate(chunks)
    ]

    ids = vector_store.add_texts(texts=chunks, metadatas=metadatas)
    log.info(
        "🍃 langchain-mongodb stored %d chunks with Voyage AI embeddings in Atlas",
        len(ids),
    )

    return {
        "status": "success",
        "file_name": file_name,
        "box_file_id": file_id,
        "total_chunks": len(chunks),
        "chunk_strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embed_model": EMBED_MODEL,
        "embed_dims": EMBED_DIMS,
    }


def search_chunks(query: str, limit: int = 5) -> list[dict]:
    """
    Semantic search across document chunks using the LangChain + MongoDB
    partnership stack: VoyageAIEmbeddings + MongoDBAtlasVectorSearch.
    """
    vector_store = _get_vector_store()
    results = vector_store.similarity_search_with_score(query, k=limit)
    return [
        {
            "chunk_text": doc.page_content,
            "score": score,
            **doc.metadata,
        }
        for doc, score in results
    ]
