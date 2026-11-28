"""Ingest .txt/.md files into Chroma with metadata for later filtering.

Folder layout drives metadata: files under sample_docs/<category>/ get
metadata {"category": "<category>"}. Files directly in the root get "general".

Usage:
    python ingest.py                     # ingests ./sample_docs
    python ingest.py --folder ./my_docs
"""
import argparse
import glob
import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vectorstore import get_vectorstore


def load_files(folder: str):
    docs = []
    pattern = os.path.join(folder, "**", "*")
    for path in glob.glob(pattern, recursive=True):
        if os.path.isdir(path):
            continue
        if not path.lower().endswith((".txt", ".md")):
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        parent = os.path.basename(os.path.dirname(path))
        category = parent if parent and parent != os.path.basename(folder) else "general"
        docs.append(
            Document(
                page_content=text,
                metadata={"source": os.path.basename(path), "category": category},
            )
        )
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="./sample_docs")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--chunk-overlap", type=int, default=120)
    args = ap.parse_args()

    raw = load_files(args.folder)
    if not raw:
        print(f"No .txt/.md files found under {args.folder}")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
    )
    chunks = splitter.split_documents(raw)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i

    vs = get_vectorstore()
    vs.add_documents(chunks)
    print(f"Ingested {len(chunks)} chunks from {len(raw)} files into Chroma "
          f"(categories: {sorted({c.metadata['category'] for c in chunks})}).")


if __name__ == "__main__":
    main()
