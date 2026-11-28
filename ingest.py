"""Ingest .txt/.md files into Chroma with metadata for later filtering.

The first sub-folder under the root becomes the category:
    sample_docs/robotics/go1_walk.md  -> {"category": "robotics"}
    sample_docs/general.md            -> {"category": "general"}

Re-running is safe: every chunk gets a deterministic id (hash of its source
path + text), and Chroma upserts by id, so unchanged chunks are not duplicated.
Editing a file is also safe: chunks of a re-ingested file that no longer exist
(e.g. the old "24 days" text after you changed it to "26 days") are deleted, so
the store is a true sync of each file, not an ever-growing pile.

Usage:
    python ingest.py                     # ingests ./sample_docs
    python ingest.py --folder ./my_docs --reset
"""
import argparse
import glob
import hashlib
import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vectorstore import get_vectorstore, reset_collection


def load_files(folder: str):
    root = os.path.normpath(folder)                  # "docs/" and "docs" behave the same
    docs = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if os.path.isdir(path) or not path.lower().endswith((".txt", ".md")):
            continue
        rel = os.path.relpath(path, root)
        parts = rel.split(os.sep)
        category = parts[0] if len(parts) > 1 else "general"
        with open(path, encoding="utf-8") as f:
            docs.append(Document(page_content=f.read(),
                                 metadata={"source": rel, "category": category}))
    return docs


def chunk_id(doc: Document) -> str:
    return hashlib.sha1(f"{doc.metadata['source']}\n{doc.page_content}".encode()).hexdigest()


def ingest(folder: str, chunk_size: int = 800, chunk_overlap: int = 120, reset: bool = False):
    raw = load_files(folder)
    if not raw:
        print(f"No .txt/.md files found under {folder}")
        return []
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # Identical text twice in one file gives the same id; Chroma rejects duplicate ids
    # in one call, and a duplicate adds nothing, so keep the first occurrence only.
    by_id = {}
    for c in splitter.split_documents(raw):
        by_id.setdefault(chunk_id(c), c)
    ids, chunks = list(by_id), list(by_id.values())
    for i, c in zip(ids, chunks):
        c.metadata["chunk_id"] = i[:12]
    if reset:
        reset_collection()
    vs = get_vectorstore()
    stale = remove_stale_chunks(vs, {d.metadata["source"] for d in raw}, set(ids))
    vs.add_documents(chunks, ids=ids)   # upsert by id
    print(f"Ingested {len(chunks)} chunks from {len(raw)} files, removed {stale} stale chunks "
          f"(categories: {sorted({c.metadata['category'] for c in chunks})}).")
    return chunks


def remove_stale_chunks(vs, sources, keep_ids):
    """Delete stored chunks of these source files whose id is not in the new set.

    A chunk id is a hash of its text, so an edited paragraph gets a NEW id; without
    this, the old version would stay in the store and could be retrieved next to
    the new one (contradictory context). Files not being ingested are untouched.
    """
    stale = []
    for src in sources:
        stored = vs.get(where={"source": src}, include=[])["ids"]
        stale += [i for i in stored if i not in keep_ids]
    if stale:
        vs.delete(ids=stale)
    return len(stale)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="./sample_docs")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--chunk-overlap", type=int, default=120)
    ap.add_argument("--reset", action="store_true", help="delete the collection first")
    a = ap.parse_args()
    ingest(a.folder, a.chunk_size, a.chunk_overlap, a.reset)
