"""Chroma vector store backed by an on-disk PersistentClient.

PersistentClient writes the index (HNSW graph + SQLite metadata) to CHROMA_DIR,
so embeddings are computed once at ingest and survive restarts. (The in-memory
`chromadb.Client()` / EphemeralClient loses everything when the process exits.)
Cosine distance matches how MiniLM sentence embeddings are trained.
"""
import chromadb
from langchain_chroma import Chroma

from config import CHROMA_DIR, COLLECTION_NAME
from embeddings import get_embeddings

_vs = None
_client = None


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _client


def get_vectorstore():
    global _vs
    if _vs is None:
        _vs = Chroma(client=_get_client(), collection_name=COLLECTION_NAME,
                     embedding_function=get_embeddings(),
                     collection_metadata={"hnsw:space": "cosine"})
    return _vs


def reset_collection():
    global _vs
    try:
        _get_client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _vs = None
