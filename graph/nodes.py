"""Nodes and conditional-edge routers for the adaptive (corrective + self-checking) RAG graph.

Nodes do work and return a partial state update. Routers only READ state and
return the name of the next edge, so every decision is visible in the trace.
"""
import functools
import re
import time

from langchain_core.output_parsers import StrOutputParser

from config import MAX_RETRIES, MIN_RELEVANT_DOCS, RELEVANCE_THRESHOLD, TOP_K
from grader import score_documents
from llm import get_llm
from prompts import (ANSWER_PROMPT, GENERATION_PROMPT, HALLUCINATION_PROMPT, QUERY_REWRITE_PROMPT,
                     RETRY_GENERATION_PROMPT)
from vectorstore import get_vectorstore
from websearch import web_search


# ---------- helpers ----------
def traced(name):
    """Observability: time each node and record what it did in state['trace']."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(state):
            t0 = time.perf_counter()
            update = fn(state) or {}
            info = update.pop("_info", "")
            entry = {"node": name, "ms": round((time.perf_counter() - t0) * 1000), "info": info}
            print(f"[{name:15s}] {entry['ms']:6d} ms  {info}")
            return {**update, "trace": [entry]}
        return inner
    return wrap


def parse_yes_no(text: str):
    """Strict binary parse of a grader reply: True / False / None (unparseable).

    The original used `"no" in text`, which also matches "not", "know", "cannot".
    """
    m = re.match(r"\W*(yes|no)\b", text.strip().lower())
    return None if m is None else m.group(1) == "yes"


def _grade(query, docs):
    """Cross-encoder score every doc against the query; keep those at/above the threshold."""
    scored = score_documents(query, docs)
    for d, s in scored:
        d.metadata["relevance"] = round(s, 3)
    kept = [d for d, s in scored if s >= RELEVANCE_THRESHOLD]
    return kept, scored


# ---------- nodes ----------
@traced("translate_query")
def translate_query(state):
    chain = QUERY_REWRITE_PROMPT | get_llm() | StrOutputParser()
    better = chain.invoke({"question": state["original_question"]}).strip().strip('"') or state["question"]
    return {"question": better, "_info": f"'{state['original_question']}' -> '{better}'"}


@traced("retrieve")
def retrieve(state):
    """Search with BOTH the rewritten and the original question and merge the hits.

    Query rewriting usually helps, but an LLM can drift ("reimbursed" ->
    "covered by insurance"); keeping the original query is a cheap safety net.
    """
    flt = state.get("metadata_filter") or None
    vs = get_vectorstore()
    queries = list(dict.fromkeys([state["question"], state["original_question"]]))
    docs, seen = [], set()
    for q in queries:
        for d in vs.similarity_search(q, k=TOP_K, filter=flt):
            key = d.metadata.get("chunk_id") or d.page_content
            if key not in seen:
                seen.add(key)
                docs.append(d)
    return {"documents": docs, "_info": f"{len(docs)} unique chunks from {len(queries)} queries (filter={flt})"}


@traced("grade_documents")
def grade_documents(state):
    # Judge relevance against what the USER asked, not the LLM's rewrite (which can drift).
    kept, scored = _grade(state["original_question"], state["documents"])
    web = "Yes" if len(kept) < MIN_RELEVANT_DOCS else "No"
    scores = [round(s, 2) for _, s in scored]
    return {"documents": kept, "web_search": web,
            "_info": f"cross-encoder scores {scores} -> kept {len(kept)} (threshold {RELEVANCE_THRESHOLD}), web={web}"}


@traced("web_search")
def do_web_search(state):
    try:
        results = web_search(state["question"])
    except Exception as e:                      # network / rate limit: degrade, don't crash
        return {"web_searched": True, "_info": f"web search failed ({type(e).__name__}); using local docs only"}
    # Web results pass the SAME cross-encoder threshold as local chunks. (An earlier
    # version always kept the best web hit even when it scored below the threshold,
    # which let irrelevant snippets into the prompt and bypassed the no-context refusal.)
    kept, scored = _grade(state["original_question"], results)
    scores = [round(s, 2) for _, s in scored]
    return {"documents": state["documents"] + kept, "web_searched": True,
            "_info": f"{len(results)} results, scores {scores} -> kept {len(kept)}"}


NO_CONTEXT_ANSWER = ("I couldn't find information about this in the knowledge base or the web "
                     "search results, so I won't guess.")


@traced("generate")
def generate(state):
    n = state.get("generations", 0) + 1
    if not state["documents"]:
        # Guardrail: nothing to ground an answer in -> refuse instead of letting the LLM guess.
        return {"generation": NO_CONTEXT_ANSWER, "generations": n, "verdict": "no_context",
                "_info": "no relevant context -> refusal (no LLM call)"}
    context = "\n\n".join(f"[{d.metadata.get('source', '?')}]\n{d.page_content}" for d in state["documents"])
    inputs = {"context": context, "question": state["original_question"]}
    if state.get("verdict") == "not_supported":
        # Self-correction: the judge rejected the last answer as ungrounded. At temperature 0
        # the same prompt would give the same answer, so pass the feedback and the rejected answer.
        prompt, mode = RETRY_GENERATION_PROMPT, "retry with judge feedback"
        inputs["previous"] = state["generation"]
    else:
        prompt, mode = GENERATION_PROMPT, "fresh"
    gen = (prompt | get_llm() | StrOutputParser()).invoke(inputs)
    # verdict is reset: it must always describe the CURRENT answer, never a previous one.
    return {"generation": gen, "generations": n, "verdict": "",
            "_info": f"attempt {n} ({mode}), {len(state['documents'])} docs in context"}


@traced("check_answer")
def check_answer(state):
    """Self-RAG style checks (LLM-as-judge): grounded in the docs? answers the question?"""
    llm = get_llm()
    docs = "\n\n".join(d.page_content for d in state["documents"])
    grounded = parse_yes_no((HALLUCINATION_PROMPT | llm | StrOutputParser()).invoke(
        {"documents": docs, "generation": state["generation"]}))
    if grounded is False:
        return {"verdict": "not_supported", "_info": "not grounded in the documents"}
    useful = parse_yes_no((ANSWER_PROMPT | llm | StrOutputParser()).invoke(
        {"question": state["original_question"], "generation": state["generation"]}))
    if useful is False:
        return {"verdict": "not_useful", "_info": "grounded but does not answer the question"}
    note = " (a grader reply was unparseable; accepted)" if None in (grounded, useful) else ""
    return {"verdict": "useful", "_info": "grounded and useful" + note}


# ---------- conditional edges (pure functions of the state) ----------
def decide_to_generate(state):
    return "web_search" if state["web_search"] == "Yes" else "generate"


def route_after_generate(state):
    """A refusal needs no LLM check; every real answer, including the last one, is checked."""
    return "end" if not state["documents"] else "check"


def route_after_check(state):
    """Decide what to do with a checked answer. The final verdict always belongs to the final answer.

    MAX_RETRIES = how many EXTRA answers may be generated after the first one.
    """
    verdict = state["verdict"]
    if verdict == "useful":
        return "end"
    if state.get("generations", 0) > MAX_RETRIES:
        return "end"                   # budget used: stop, verdict honestly says why it failed
    if verdict == "not_useful" and state.get("web_searched"):
        return "end"                   # already searched the web once: don't loop
    return {"not_supported": "generate", "not_useful": "web_search"}[verdict]
