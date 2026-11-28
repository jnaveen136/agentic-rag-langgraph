# Agentic RAG via LangGraph

An adaptive, corrective RAG pipeline built with LangGraph. Runs **fully offline
and free** using local models (Ollama + sentence-transformers + Chroma), with an
optional free-tier cloud LLM (Groq).

## What it does (maps 1:1 to the resume bullets)

| Resume phrase | Where it lives |
|---|---|
| LangGraph & Flow Engineering, dynamic node traversal | `graph/build_graph.py`, `graph/nodes.py` |
| Retriever / Document Grader / Web Search edges | nodes: `retrieve`, `grade_documents`, `web_search` |
| Conditional control based on relevance score | `decide_to_generate`, cross-encoder score in `grader.py` |
| PersistentClient Chroma DB | `vectorstore.py` (`chromadb.PersistentClient`) |
| all-MiniLM-L6 embeddings | `embeddings.py` |
| Document grading via Cross-Encoders | `grader.py` (`ms-marco-MiniLM-L-6-v2`) |
| Metadata filter | `ingest.py` tags docs; `retrieve` filters by category |
| Query Translation | `translate_query` node + `prompts.py` |

## Cost: ₹0

Only the LLM ever costs money in RAG. Two free paths:
- **Ollama (default)** — model runs locally, no key, no bill.
- **Groq free tier** — set `LLM_PROVIDER=groq` and a free key.

Embeddings, cross-encoder, Chroma, and DuckDuckGo web search are all local/free.

## Setup

```bash
# 1. env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 2. local LLM (skip if using Groq)
#    install Ollama from ollama.com, then:
ollama pull llama3.1:8b

# 3. build the vector DB from your docs
python ingest.py                 # ingests ./sample_docs

# 4. ask
python main.py "How is trunk height initialized in the walk controller?"
python main.py "..." --category robotics   # metadata-filtered
```

First run downloads the embedding + cross-encoder weights from Hugging Face
(~100 MB, cached afterwards). Needs open internet on that first run.

## Adding your own knowledge base

Drop `.txt` / `.md` files into `sample_docs/`. Put them in a subfolder to tag a
category (e.g. `sample_docs/robotics/foo.md` -> `category: "robotics"`), then
re-run `python ingest.py`.

## About the "2x / 4x" numbers

Those are unverified round figures. `bench.py` measures the *real* latency and
rerank behaviour on your own corpus so whatever you put on the resume is
something you can defend in an interview. Run it, use the actual output.

```bash
python bench.py --category robotics
```

## Architecture

```
START -> translate_query -> retrieve -> grade_documents
   grade_documents --few relevant--> web_search --> generate
   grade_documents --enough--------> generate
generate --grounded & answers----> END
generate --not grounded----------> generate   (capped by MAX_RETRIES)
generate --off-topic-------------> web_search -> generate
```
