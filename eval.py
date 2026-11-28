"""Evaluate retrieval (and optionally the full graph) on a small labelled set.

    python eval.py            # retrieval only: no LLM needed
    python eval.py --graph    # also run the LangGraph pipeline end-to-end (needs the LLM)

Retrieval strategies compared (k = TOP_K):
  vector           bi-encoder top-k                         (all-MiniLM-L6-v2 + Chroma)
  vector+filter    same, restricted to the question's category (metadata filter)
  vector+rerank    bi-encoder top-20 -> cross-encoder -> top-k
  filter+rerank    both

Metrics per strategy:
  hit@1 / hit@3    fraction of questions whose expected source file is ranked 1st / in the top 3
  MRR              mean reciprocal rank of the expected source (1 = always first, 0 = never found)
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from config import TOP_K
from grader import score_documents
from vectorstore import get_vectorstore

# (question, category, expected source file)
LABELLED = [
    ("How is trunk height initialized before the robot starts walking?", "robotics", "robotics/go1_walk.md"),
    ("Why does the robot collapse when using position actuators?", "robotics", "robotics/go1_walk.md"),
    ("How do I fix the NumPy error with MuJoCo bindings?", "robotics", "robotics/go1_walk.md"),
    ("What algorithm trains the walking policy?", "robotics", "robotics/rl_locomotion.md"),
    ("When is a policy update skipped during training?", "robotics", "robotics/rl_locomotion.md"),
    ("How does ROS2 transport messages between nodes?", "robotics", "robotics/ros2_notes.md"),
    ("How many days of annual leave do employees get?", "hr", "hr/leave_policy.md"),
    ("How many unused leave days can be carried forward?", "hr", "hr/leave_policy.md"),
    ("What is the policy for parental leave?", "hr", "hr/leave_policy.md"),
    ("What is the daily meal allowance abroad?", "hr", "hr/expense_policy.md"),
    ("Who must approve an expense claim above 25,000 rupees?", "hr", "hr/expense_policy.md"),
    ("How many days a week can I work from home?", "hr", "hr/remote_work.md"),
    ("Is the home internet bill reimbursed?", "hr", "hr/remote_work.md"),
    ("Why is a cross-encoder more accurate than a bi-encoder?", "ml", "ml/cross_encoders.md"),
    ("What relevance threshold should a cross-encoder use?", "ml", "ml/cross_encoders.md"),
    ("Why do chunks overlap when splitting documents?", "ml", "ml/chunking.md"),
    ("What is HyDE in query translation?", "ml", "ml/query_translation.md"),
    ("How does multi-query retrieval merge results?", "ml", "ml/query_translation.md"),
]
OUT_OF_CORPUS = ["Who won the most recent FIFA World Cup?", "What is the capital of Australia?"]


def ranked_sources(docs):
    seen, out = set(), []
    for d in docs:
        s = d.metadata.get("source")
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def strategy(vs, q, cat, filt, rerank):
    flt = {"category": cat} if filt else None
    docs = vs.similarity_search(q, k=20 if rerank else TOP_K, filter=flt)
    if rerank:
        docs = [d for d, _ in score_documents(q, docs)][:TOP_K]
    return ranked_sources(docs)


def eval_retrieval():
    vs = get_vectorstore()
    rows = {}
    for name, filt, rerank in [("vector", False, False), ("vector+filter", True, False),
                               ("vector+rerank", False, True), ("filter+rerank", True, True)]:
        hits1 = hits3 = rr = 0.0
        ms = []
        for q, cat, expected in LABELLED:
            t0 = time.perf_counter()
            srcs = strategy(vs, q, cat, filt, rerank)
            ms.append((time.perf_counter() - t0) * 1000)
            rank = srcs.index(expected) + 1 if expected in srcs else None
            hits1 += rank == 1
            hits3 += rank is not None and rank <= 3
            rr += 1 / rank if rank else 0
        n = len(LABELLED)
        rows[name] = {"hit@1": round(hits1 / n, 3), "hit@3": round(hits3 / n, 3),
                      "MRR": round(rr / n, 3), "median_ms": round(statistics.median(ms), 1)}
    return rows


def eval_graph():
    from graph.build_graph import build, initial_state
    app, out = build(), []
    cases = [(q, cat, exp) for q, cat, exp in LABELLED[::3]] + [(q, None, None) for q in OUT_OF_CORPUS]
    for q, cat, expected in cases:
        t0 = time.perf_counter()
        r = app.invoke(initial_state(q, {"category": cat} if cat else None))
        out.append({"question": q, "path": [t["node"] for t in r["trace"]],
                    "web_search": r.get("web_searched", False), "verdict": r.get("verdict") or "-",
                    "cited_expected": bool(expected) and any(d.metadata.get("source") == expected
                                                             for d in r["documents"]),
                    "seconds": round(time.perf_counter() - t0, 1), "answer": r["generation"][:200]})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true")
    a = ap.parse_args()
    res = {"retrieval": eval_retrieval(), "questions": len(LABELLED), "top_k": TOP_K}
    print(f"Retrieval on {len(LABELLED)} labelled questions (k={TOP_K}):")
    for name, m in res["retrieval"].items():
        print(f"  {name:14s} hit@1={m['hit@1']:.2f}  hit@3={m['hit@3']:.2f}  MRR={m['MRR']:.2f}  {m['median_ms']} ms")
    if a.graph:
        res["graph"] = eval_graph()
        for r in res["graph"]:
            print(f"\n{r['question']}\n  path: {' -> '.join(r['path'])}\n  web={r['web_search']} "
                  f"verdict={r['verdict']} cited_expected={r['cited_expected']} {r['seconds']}s")
    Path("results").mkdir(exist_ok=True)
    Path("results/eval.json").write_text(json.dumps(res, indent=2))
