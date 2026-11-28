"""Chroma vector store backed by an on-disk PersistentClient."""
import chromadb
from langchain_chroma import Chroma

from config import CHROMA_DIR, COLLECTION_NAME
from embeddings import get_embeddings

_vs = None


def get_vectorstore():
    global _vs
    if _vs is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _vs = Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=get_embeddings(),
        )
    return _vs
