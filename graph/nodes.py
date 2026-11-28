"""Nodes and conditional-edge routers for the adaptive RAG graph."""
from langchain_core.output_parsers import StrOutputParser

from config import MAX_RETRIES, MIN_RELEVANT_DOCS, RELEVANCE_THRESHOLD, TOP_K
from grader import score_documents
from llm import get_llm
from prompts import (
    ANSWER_PROMPT,
    GENERATION_PROMPT,
    HALLUCINATION_PROMPT,
    QUERY_REWRITE_PROMPT,
)
from vectorstore import get_vectorstore
from websearch import web_search


# ---------- nodes ----------
def translate_query(state):
    chain = QUERY_REWRITE_PROMPT | get_llm() | StrOutputParser()
    better = chain.invoke({"question": state["question"]}).strip()
    print(f"[translate] '{state['question']}' -> '{better}'")
    return {
        "question": better,
        "original_question": state.get("original_question", state["question"]),
    }


def retrieve(state):
    vs = get_vectorstore()
    flt = state.get("metadata_filter") or None
    docs = vs.similarity_search(state["question"], k=TOP_K, filter=flt)
    print(f"[retrieve] {len(docs)} docs (filter={flt})")
    return {"documents": docs}


def grade_documents(state):
    scored = score_documents(state["question"], state["documents"])
    kept = [d for d, s in scored if s >= RELEVANCE_THRESHOLD]
    web = "Yes" if len(kept) < MIN_RELEVANT_DOCS else "No"
    print(f"[grade] kept {len(kept)}/{len(state['documents'])} "
          f"relevant docs -> web_search={web}")
    return {"documents": kept, "web_search": web}


def do_web_search(state):
    results = web_search(state["question"])
    print(f"[web] added {len(results)} web docs")
    return {"documents": state["documents"] + results}


def generate(state):
    chain = GENERATION_PROMPT | get_llm() | StrOutputParser()
    context = "\n\n".join(d.page_content for d in state["documents"])
    gen = chain.invoke(
        {"context": context, "question": state["original_question"]}
    )
    return {"generation": gen, "retries": state.get("retries", 0) + 1}


# ---------- conditional edges ----------
def decide_to_generate(state):
    return "web_search" if state["web_search"] == "Yes" else "generate"


def grade_generation(state):
    """Adaptive check: is the answer grounded AND does it answer the question?
    Retry cap prevents infinite loops."""
    if state.get("retries", 0) >= MAX_RETRIES:
        return "useful"

    llm = get_llm()
    docs = "\n\n".join(d.page_content for d in state["documents"])

    grounded = (
        (HALLUCINATION_PROMPT | llm | StrOutputParser())
        .invoke({"documents": docs, "generation": state["generation"]})
        .strip()
        .lower()
    )
    if "no" in grounded:
        print("[grade-gen] not grounded -> regenerate")
        return "not_supported"

    useful = (
        (ANSWER_PROMPT | llm | StrOutputParser())
        .invoke(
            {
                "question": state["original_question"],
                "generation": state["generation"],
            }
        )
        .strip()
        .lower()
    )
    if "yes" in useful:
        print("[grade-gen] useful -> END")
        return "useful"
    print("[grade-gen] doesn't answer -> web search")
    return "not_useful"
