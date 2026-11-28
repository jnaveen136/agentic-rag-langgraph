"""Assemble the adaptive RAG graph.

    START -> translate_query -> retrieve -> grade_documents
    grade_documents --(fewer than MIN_RELEVANT_DOCS relevant)--> web_search -> generate
    grade_documents --(enough relevant)------------------------> generate
    generate --(no context: refusal, no LLM)--> END
    generate --> check_answer                     (every answer is checked, including the last)
    check_answer --useful------------------------> END
    check_answer --retry budget used-------------> END   (verdict says why it failed)
    check_answer --not grounded (hallucination)--> generate   (retry WITH the judge's feedback)
    check_answer --doesn't answer----------------> web_search -> generate  (only once)
"""
from langgraph.graph import END, START, StateGraph

from graph import nodes
from graph.state import RAGState


def build():
    g = StateGraph(RAGState)

    g.add_node("translate_query", nodes.translate_query)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("grade_documents", nodes.grade_documents)
    g.add_node("web_search", nodes.do_web_search)
    g.add_node("generate", nodes.generate)
    g.add_node("check_answer", nodes.check_answer)

    g.add_edge(START, "translate_query")
    g.add_edge("translate_query", "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", nodes.decide_to_generate,
                            {"web_search": "web_search", "generate": "generate"})
    g.add_edge("web_search", "generate")
    g.add_conditional_edges("generate", nodes.route_after_generate, {"check": "check_answer", "end": END})
    g.add_conditional_edges("check_answer", nodes.route_after_check,
                            {"end": END, "generate": "generate", "web_search": "web_search"})
    return g.compile()


def initial_state(question: str, metadata_filter: dict | None = None) -> dict:
    return {"question": question, "original_question": question, "documents": [],
            "generation": "", "web_search": "No", "web_searched": False, "generations": 0,
            "verdict": "", "metadata_filter": metadata_filter, "trace": []}
