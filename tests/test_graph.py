"""Offline tests of the graph's routing. No models, no network: the LLM,
vector store, cross-encoder and web search are replaced with stubs."""
import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import graph.nodes as nodes
from graph.build_graph import build, initial_state
from ingest import chunk_id


def make_llm(grounded=("yes",), useful=("yes",), prompts=None):
    """A fake chat model that answers each prompt type with a scripted reply.
    Each scripted list is consumed in order; its last reply then repeats.
    If `prompts` is a list, every prompt text is appended to it (to inspect them)."""
    replies = {"grounded": list(grounded), "useful": list(useful)}

    def respond(prompt_value):
        text = prompt_value.to_string()
        if prompts is not None:
            prompts.append(text)
        if "Rejected previous answer" in text:
            return "corrected answer"
        if "rewrite user questions" in text:
            return "rewritten query"
        if "fully grounded" in text:
            return replies["grounded"].pop(0) if len(replies["grounded"]) > 1 else replies["grounded"][0]
        if "address the question" in text:
            return replies["useful"].pop(0) if len(replies["useful"]) > 1 else replies["useful"][0]
        return "generated answer"
    return RunnableLambda(respond)


class FakeVS:
    def __init__(self, n):
        self.n = n

    def similarity_search(self, q, k, filter=None):
        return [Document(page_content=f"doc {i}", metadata={"source": f"d{i}.md"}) for i in range(self.n)]


@pytest.fixture
def wire(monkeypatch):
    def _wire(n_docs=3, relevant=3, llm=None, web_fails=False, web_score=3.0):
        monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: llm or make_llm())
        monkeypatch.setattr(nodes, "get_vectorstore", lambda: FakeVS(n_docs))
        # first `relevant` docs score 5.0, the rest -5.0 (threshold 0.0); web docs score web_score
        monkeypatch.setattr(nodes, "score_documents", lambda q, docs: [
            (d, web_score if d.metadata.get("category") == "web" else (5.0 if i < relevant else -5.0))
            for i, d in enumerate(docs)])

        def web(q):
            if web_fails:
                raise ConnectionError("offline")
            return [Document(page_content="web result", metadata={"source": "http://x", "category": "web"})]
        monkeypatch.setattr(nodes, "web_search", web)
        return build()
    return _wire


def path(result):
    return [t["node"] for t in result["trace"]]


def test_enough_relevant_docs_goes_straight_to_generate(wire):
    r = wire(n_docs=3, relevant=3).invoke(initial_state("q"))
    assert path(r) == ["translate_query", "retrieve", "grade_documents", "generate", "check_answer"]
    assert r["verdict"] == "useful" and not r["web_searched"]


def test_no_relevant_docs_triggers_web_search(wire):
    r = wire(n_docs=3, relevant=0).invoke(initial_state("q"))
    assert "web_search" in path(r)
    assert any(d.metadata.get("category") == "web" for d in r["documents"])


def test_hallucination_retry_uses_judge_feedback_and_is_rechecked(wire):
    prompts = []
    r = wire(llm=make_llm(grounded=("no", "yes"), prompts=prompts)).invoke(initial_state("q"))
    assert path(r) == ["translate_query", "retrieve", "grade_documents",
                       "generate", "check_answer", "generate", "check_answer"]
    # the retry is NOT the same prompt again: it carries the rejected answer + feedback
    retry = [p for p in prompts if "Rejected previous answer" in p]
    assert len(retry) == 1 and "generated answer" in retry[0]
    assert r["generation"] == "corrected answer" and r["verdict"] == "useful"


def test_persistent_hallucination_stops_with_an_honest_verdict(wire):
    r = wire(llm=make_llm(grounded=("no",))).invoke(initial_state("q"))
    # check fails -> regenerate once (MAX_RETRIES=1) -> that answer is checked too -> END
    assert path(r).count("generate") == 2 and path(r).count("check_answer") == 2
    assert r["verdict"] == "not_supported"     # describes the FINAL answer, not a stale one


def test_unhelpful_answer_searches_web_once_and_checks_the_new_answer(wire):
    r = wire(llm=make_llm(useful=("no", "yes"))).invoke(initial_state("q"))
    assert path(r)[-4:] == ["check_answer", "web_search", "generate", "check_answer"]
    assert path(r).count("web_search") == 1 and r["verdict"] == "useful"


def test_irrelevant_web_results_are_dropped_and_guardrail_refuses(wire):
    # no relevant local docs, and the web result scores BELOW the threshold
    r = wire(n_docs=3, relevant=0, web_score=-4.0).invoke(initial_state("q"))
    assert r["web_searched"] and r["documents"] == []
    assert r["generation"] == nodes.NO_CONTEXT_ANSWER and r["verdict"] == "no_context"


def test_web_failure_degrades_gracefully_and_refuses(wire):
    r = wire(n_docs=3, relevant=0, web_fails=True).invoke(initial_state("q"))
    # no local docs, web down -> guardrail: refuse, no LLM answer, no grader call
    assert r["web_searched"] and r["generation"] == nodes.NO_CONTEXT_ANSWER
    assert r["verdict"] == "no_context" and "check_answer" not in path(r)


def test_retrieve_merges_original_and_rewritten_queries(wire):
    r = wire(n_docs=3, relevant=3).invoke(initial_state("q"))
    assert r["trace"][1]["info"].startswith("3 unique chunks from 2 queries")


@pytest.mark.parametrize("text,expected", [
    ("yes", True), ("Yes.", True), ("no", False), ("No, it is not.", False),
    ("not sure", None), ("I don't know", None), ("cannot tell", None)])
def test_parse_yes_no_is_strict(text, expected):
    assert nodes.parse_yes_no(text) is expected   # "not"/"know"/"cannot" no longer read as "no"


def test_chunk_ids_are_deterministic():
    a = Document(page_content="same text", metadata={"source": "a.md"})
    b = Document(page_content="same text", metadata={"source": "a.md"})
    c = Document(page_content="same text", metadata={"source": "b.md"})
    assert chunk_id(a) == chunk_id(b) != chunk_id(c)
