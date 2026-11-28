# Agentic RAG via LangGraph

An **adaptive, corrective RAG** (retrieval-augmented generation) pipeline built as a LangGraph state machine. It runs **fully offline and free**: Ollama for the LLM, sentence-transformers for embeddings and reranking, Chroma for the vector store. Groq's free tier is an optional cloud LLM.

```
START → translate_query → retrieve → grade_documents
   grade_documents ──(no relevant chunk)──▶ web_search ──▶ generate
   grade_documents ──(relevant chunks)────▶ generate
   generate ──(no context at all)──────────▶ END   (guardrail: refuse, don't guess)
   generate ──▶ check_answer                (every answer is checked, the last one too)
   check_answer ──grounded & useful──▶ END
   check_answer ──retry budget used──▶ END   (verdict records why the answer failed)
   check_answer ──not grounded───────▶ generate   (retry WITH the judge's feedback; MAX_RETRIES)
   check_answer ──doesn't answer─────▶ web_search ▶ generate   (only once)
```

| Resume phrase | Where it lives |
|---|---|
| LangGraph, dynamic node traversal | `graph/build_graph.py` (StateGraph, conditional edges), `graph/nodes.py` |
| Retriever / Web Search edges | nodes `retrieve`, `web_search`; router `decide_to_generate` |
| Conditional control based on the cross-encoder relevance score | `grade_documents` → `decide_to_generate` |
| PersistentClient Chroma DB | `vectorstore.py` (`chromadb.PersistentClient`, cosine HNSW) |
| all-MiniLM-L6 embeddings | `embeddings.py` |
| Grading via cross-encoders | `grader.py` (`ms-marco-MiniLM-L-6-v2`), used for local *and* web results |
| Metadata filtering | `ingest.py` tags each chunk with its category; `retrieve` filters on it |
| Query translation | `translate_query` node + `prompts.py`; retrieval merges the original and rewritten queries |

## Results (`python eval.py --graph`, CPU only, LLM `qwen2.5:1.5b` via Ollama)

**Retrieval** on 18 labelled questions over a 10-file, 3-category corpus (k = 5):

| Strategy | hit@1 | hit@3 | MRR | Median latency |
|---|---|---|---|---|
| Bi-encoder (MiniLM) vector search | 0.94 | 1.00 | 0.97 | 9 ms |
| + metadata filter | 0.94 | 1.00 | 0.97 | 10 ms |
| + cross-encoder rerank (top-20 → 5) | **1.00** | 1.00 | **1.00** | 245 ms |
| filter + rerank | **1.00** | 1.00 | **1.00** | **65 ms** |

Reranking fixes the one ranking error, at about 20× the latency. Filtering first gives the reranker fewer candidates, so it's about 4× cheaper.

**End to end** (8 questions): all 6 in-corpus questions were answered from the correct source document, judged grounded and useful, with no web search, in 2–6 s each on CPU. Both out-of-corpus questions routed to web search. DuckDuckGo returns a bot challenge to cloud-server IPs, so here the search failed gracefully and the guardrail refused rather than guessing. On a normal network it returns results.

Example (`python main.py "Why does the robot collapse when using position actuators?" --category robotics`):
```
[translate_query]  841 ms
[retrieve       ]  685 ms  5 unique chunks from 1 queries (filter={'category': 'robotics'})
[grade_documents]  684 ms  cross-encoder scores [3.15, -7.55, -8.88, -11.41, -11.44] -> kept 1, web=No
[generate       ] 4766 ms  attempt 1, 1 docs in context
[check_answer   ] 1160 ms  grounded and useful
ANSWER  ...qfrc_applied is not zeroed each step, so the actuators and the applied force cancel...
SOURCES robotics/go1_walk.md [robotics] score=3.152
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# local LLM (skip if using Groq): install Ollama from ollama.com, then
ollama pull llama3.1:8b          # or qwen2.5:1.5b on a CPU-only laptop (set OLLAMA_MODEL)

python ingest.py                 # builds ./chroma_db from ./sample_docs (safe to re-run)
python main.py "How many days of annual leave do employees get?" --category hr
python eval.py                   # retrieval metrics (no LLM needed)
python eval.py --graph           # + full pipeline runs
pytest -q                        # 20 offline tests (fake LLM / fake embeddings, no network)
```

Add your own files to `sample_docs/<category>/` and re-run `python ingest.py`. Editing a file and
re-ingesting replaces its old chunks (no stale versions are left behind).

## What changed from the first version

| Problem | Effect | Fix |
|---|---|---|
| `grade_generation` stopped as soon as `retries >= MAX_RETRIES`, but `generate` set `retries = 1` on its first run | With the default `MAX_RETRIES=1`, the hallucination and answer checks **never ran** | Count generations; the checks run first, and `MAX_RETRIES` = extra attempts |
| LLM judges parsed with `"no" in reply` | "not", "know" and "cannot" read as "no" | Strict first-word yes/no parse (`parse_yes_no`), tested |
| Routers made LLM calls | Decisions invisible, harder to test | `check_answer` is a node that writes a `verdict`; routers are pure functions of the state |
| Web results never graded; a search error crashed the graph | Irrelevant web text in context; brittle | Cross-encoder grading of web results; try/except with graceful fallback |
| `MIN_RELEVANT_DOCS=2` | Web search even when one perfect chunk was found (scores 7.9 / −3.8) | Default 1 |
| Retrieval and grading used only the LLM-rewritten query | "Is the internet bill reimbursed?" was rewritten to "covered by insurance?" and missed | Retrieve with both queries; grade against the user's original question |
| No-context answers judged "grounded" by the small LLM judge | Confident answers with no sources | Guardrail: no relevant context → refuse without calling the LLM |
| `ingest.py` re-runs duplicated every chunk; a trailing `/` broke the category | Duplicates skew retrieval | Deterministic chunk ids (SHA-1) + upsert; normalised paths |
| No tests, evaluation or tracing | Unverifiable behaviour | 14 offline tests; `eval.py` (hit@k, MRR, latency, routes); a per-node trace via a LangGraph reducer |

### Second review

| Problem | Effect | Fix |
|---|---|---|
| A regeneration used the same prompt, documents and temperature 0 | The "self-correcting" retry just reproduced the rejected answer | The retry prompt states why the last answer was rejected and shows it (`RETRY_GENERATION_PROMPT`) |
| `route_after_generate` ended the graph once the retry budget was used | The regenerated answer, and the answer after the web-search path, were never checked; `verdict` still described the *previous* answer, so traces and `eval.py` misreported it | Every answer goes to `check_answer`; the budget is enforced after the check; `generate` resets `verdict` |
| Web results were kept with `keep_at_least=1` | The best web hit entered the prompt even when it scored below the relevance threshold, and the no-context refusal could never fire once the web returned anything | Web results use the same threshold as local chunks |
| Chunk ids hash the chunk text, and ingest only upserted | Editing a file left its old chunks in the store: after changing "24 days" to "26 days" in `hr/leave_policy.md`, the leave question retrieved **both** chunks as the top two hits. Identical text twice in a file crashed ingest (`DuplicateIDError`) | Before upserting a file, delete its stored chunks that are no longer present; de-duplicate ids. Verified on the real corpus (13 chunks stay 13; only the new text is retrieved) |

How these were verified: 6 new offline tests, each of which **fails on the previous code and passes now**
(20 tests in total), plus the real-model edit demo above and `python eval.py` (retrieval unchanged:
hit@1 0.94 → 1.00 with reranking). The end-to-end LLM run in *Results* was measured before this review and has
not been re-run since. For questions answered correctly on the first attempt, the code path is unchanged.
