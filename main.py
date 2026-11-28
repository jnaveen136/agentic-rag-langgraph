"""Ask the agentic RAG pipeline a question.

Usage:
    python main.py "How is trunk height initialized in the walk controller?"
    python main.py "..." --category robotics      # metadata-filtered retrieval
"""
import argparse

from graph.build_graph import build, initial_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--category", help="restrict retrieval to a metadata category")
    args = ap.parse_args()

    flt = {"category": args.category} if args.category else None
    result = build().invoke(initial_state(args.question, flt))

    print("\n" + "=" * 60 + "\nANSWER\n" + "=" * 60)
    print(result["generation"])
    print("\nSOURCES (cross-encoder relevance)")
    seen = set()
    for d in result["documents"]:
        src = d.metadata.get("source", "?")
        if src not in seen:
            seen.add(src)
            print(f"  - {src} [{d.metadata.get('category', '?')}] score={d.metadata.get('relevance', '-')}")
    path = " -> ".join(t["node"] for t in result["trace"])
    total = sum(t["ms"] for t in result["trace"])
    print(f"\nVERDICT {result.get('verdict') or '-'}   (judge's verdict on THIS final answer)")
    print(f"PATH  {path}\nTOTAL {total} ms")


if __name__ == "__main__":
    main()
