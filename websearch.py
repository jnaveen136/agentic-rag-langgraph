"""Free web-search edge via DuckDuckGo (no API key required)."""
from ddgs import DDGS
from langchain_core.documents import Document


def web_search(query: str, max_results: int = 4):
    docs = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            content = f"{r.get('title', '')}\n{r.get('body', '')}".strip()
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": r.get("href", ""), "category": "web"},
                )
            )
    return docs
