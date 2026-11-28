import operator
from typing import Annotated, List, Optional, TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict, total=False):
    question: str            # current (possibly rewritten) retrieval query
    original_question: str   # what the user actually asked (used for the answer)
    documents: List[Document]
    generation: str
    web_search: str          # "Yes" / "No" flag set by the document grader
    web_searched: bool       # web search already ran once (no repeated searches)
    generations: int         # how many answers have been generated so far
    verdict: str             # result of the answer check: useful / not_supported / not_useful
    metadata_filter: Optional[dict]
    # Reducer: each node RETURNS a one-item list and LangGraph APPENDS it
    # (operator.add) instead of overwriting -> a full per-node trace.
    trace: Annotated[List[dict], operator.add]
