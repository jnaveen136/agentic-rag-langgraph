"""Cross-encoder relevance grading.

Unlike a bi-encoder (embeddings), a cross-encoder reads the (query, doc) pair
jointly and outputs a single relevance logit -- this is the "relevance score"
that drives the conditional edges in the graph.
"""
from sentence_transformers import CrossEncoder

from config import CROSS_ENCODER_MODEL

_ce = None


def _model():
    global _ce
    if _ce is None:
        _ce = CrossEncoder(CROSS_ENCODER_MODEL)
    return _ce


def score_documents(query: str, documents):
    """Return list of (document, score) sorted high -> low."""
    if not documents:
        return []
    pairs = [(query, d.page_content) for d in documents]
    scores = _model().predict(pairs)
    ranked = list(zip(documents, [float(s) for s in scores]))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
