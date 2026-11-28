"""Ask the agentic RAG pipeline a question.

Usage:
    python main.py "How does the walk controller initialize trunk height?"
    python main.py "..." --category robotics      # metadata-filtered retrieval
"""
import argparse

from graph.build_graph import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--category", help="restrict retrieval to a metadata category")
    args = ap.parse_args()

    app = build()
    flt = {"category": args.category} if args.category else None

    state = {
        "question": args.question,
        "original_question": args.question,
        "documents": [],
        "generation": "",
        "web_search": "No",
        "retries": 0,
        "metadata_filter": flt,
    }

    result = app.invoke(state)

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(result["generation"])
    print("\nSOURCES")
    seen = set()
    for d in result["documents"]:
        src = d.metadata.get("source", "?")
        if src in seen:
            continue
        seen.add(src)
        print(f"  - {src} [{d.metadata.get('category', '?')}]")


if __name__ == "__main__":
    main()
