from typing import List, Optional, TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict):
    question: str            # current (possibly rewritten) query
    original_question: str   # what the user actually asked
    documents: List[Document]
    generation: str
    web_search: str          # "Yes" / "No" flag set by the grader
    retries: int
    metadata_filter: Optional[dict]
