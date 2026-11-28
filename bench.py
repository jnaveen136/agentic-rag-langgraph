"""Measure your OWN retrieval numbers so any resume metric is defensible.

Compares:
  (a) naive top-k similarity search
  (b) metadata-filtered search
  (c) similarity + cross-encoder rerank

Reports median latency and how much the cross-encoder reorders the top-k
(a proxy for "semantic efficiency"). Replace QUERIES with questions that
match your own ingested corpus.

Usage:
    python bench.py --category robotics
"""
import argparse
import statistics
import time

from config import TOP_K
from grader import score_documents
from vectorstore import get_vectorstore

QUERIES = [
    "how is trunk height initialized",
    "what controls actuator torque",
    "numpy version incompatibility fix",
    "open loop position control walking",
]


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, (time.perf_counter() - t0) * 1000  # ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default=None)
    args = ap.parse_args()

    vs = get_vectorstore()
    flt = {"category": args.category} if args.category else None

    naive_ms, filt_ms, rerank_moves = [], [], []

    for q in QUERIES:
        _, t = timed(vs.similarity_search, q, k=TOP_K)
        naive_ms.append(t)

        docs, t = timed(vs.similarity_search, q, k=TOP_K, filter=flt)
        filt_ms.append(t)

        ranked = score_documents(q, docs)
        # how many of the top-k changed position after rerank
        before = [d.metadata.get("chunk_id") for d in docs]
        after = [d.metadata.get("chunk_id") for d, _ in ranked]
        rerank_moves.append(sum(1 for a, b in zip(before, after) if a != b))

    def med(x):
        return round(statistics.median(x), 2)

    print(f"queries               : {len(QUERIES)}")
    print(f"naive top-k latency   : {med(naive_ms)} ms (median)")
    print(f"filtered top-k latency: {med(filt_ms)} ms (median)")
    print(f"avg positions reranked: {round(statistics.mean(rerank_moves), 2)}/{TOP_K}")
    print("\nUse these real numbers on your resume -- not round guesses.")


if __name__ == "__main__":
    main()
