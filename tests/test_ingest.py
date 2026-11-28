"""Offline tests of ingestion as a sync: a real (in-memory) Chroma collection with
fake deterministic embeddings, so no model download and no network."""
import uuid

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

import ingest


@pytest.fixture
def store(monkeypatch):
    vs = Chroma(client=chromadb.EphemeralClient(), collection_name=f"t{uuid.uuid4().hex}",
                embedding_function=DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(ingest, "get_vectorstore", lambda: vs)
    return vs


def stored_texts(vs):
    return sorted(vs.get()["documents"])


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_reingest_unchanged_files_is_idempotent(store, tmp_path):
    write(tmp_path / "hr" / "leave.md", "Employees get 24 days of annual leave.")
    ingest.ingest(str(tmp_path))
    ingest.ingest(str(tmp_path))
    assert stored_texts(store) == ["Employees get 24 days of annual leave."]


def test_editing_a_file_removes_its_stale_chunks(store, tmp_path):
    write(tmp_path / "hr" / "leave.md", "Employees get 24 days of annual leave.")
    write(tmp_path / "hr" / "expense.md", "Meals abroad: 50 USD per day.")
    ingest.ingest(str(tmp_path))
    write(tmp_path / "hr" / "leave.md", "Employees get 26 days of annual leave.")
    ingest.ingest(str(tmp_path))
    # the old "24 days" chunk is gone; the untouched file is unaffected
    assert stored_texts(store) == ["Employees get 26 days of annual leave.",
                                   "Meals abroad: 50 USD per day."]


def test_other_folders_are_not_pruned(store, tmp_path):
    write(tmp_path / "a" / "x" / "one.md", "first corpus")
    write(tmp_path / "b" / "y" / "two.md", "second corpus")
    ingest.ingest(str(tmp_path / "a"))
    ingest.ingest(str(tmp_path / "b"))
    assert stored_texts(store) == ["first corpus", "second corpus"]


def test_duplicate_chunks_in_one_file_do_not_crash(store, tmp_path):
    para = "Same paragraph. " * 3
    write(tmp_path / "g" / "dup.md", f"{para}\n\n{para}")
    ingest.ingest(str(tmp_path), chunk_size=60, chunk_overlap=0)
    ids = store.get()["ids"]
    assert len(ids) == len(set(ids)) >= 1
