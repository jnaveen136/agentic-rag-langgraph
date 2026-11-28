"""Assemble the adaptive RAG graph.

Flow:
    START -> translate_query -> retrieve -> grade_documents
        grade_documents --(few relevant)--> web_search -> generate
        grade_documents --(enough)-------> generate
    generate --(grounded & answers)--------> END
    generate --(not grounded)-------------> generate   (bounded by MAX_RETRIES)
    generate --(off-topic)---------------> web_search -> generate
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

    g.add_edge(START, "translate_query")
    g.add_edge("translate_query", "retrieve")
    g.add_edge("retrieve", "grade_documents")

    g.add_conditional_edges(
        "grade_documents",
        nodes.decide_to_generate,
        {"web_search": "web_search", "generate": "generate"},
    )
    g.add_edge("web_search", "generate")

    g.add_conditional_edges(
        "generate",
        nodes.grade_generation,
        {
            "useful": END,
            "not_useful": "web_search",
            "not_supported": "generate",
        },
    )

    return g.compile()
