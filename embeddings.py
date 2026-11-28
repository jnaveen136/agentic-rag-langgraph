"""all-MiniLM-L6-v2 embeddings, loaded once and reused."""
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBED_MODEL

_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return _embeddings
