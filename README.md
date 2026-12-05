# Company Knowledge Assistant (RAG)

A Retrieval-Augmented Generation (RAG) assistant that answers employee questions from company documents
(policies, FAQs, guides, handbooks, announcements) and says **"I don't know"** when the documents don't cover it.

Built while following a Udemy RAG course, then adapted: DeepSeek instead of OpenAI, free local embeddings,
reranking, question-level semantic caching, metadata filtering, RAGAS evaluation and an optional MCP agent.

## Architecture

```
            ┌───────────── ingest (POST /ingest) ─────────────┐
 data/<category>/*.pdf|docx|md|txt                             │
   → LangChain loaders → chunk (900 chars, 120 overlap)        │
   → FastEmbed BAAI/bge-small-en-v1.5 (384-dim, local, free)   │
   → Postgres + pgvector (HNSW index, cosine)  ◄───────────────┘
                     │
 question ──► Redis semantic cache (question-level, per category) ──hit──► answer
                     │ miss
                     ▼
   vector search top-10 (optional category filter)
   → Cohere rerank (rerank-multilingual-v3.0) → top-3
   → DeepSeek (deepseek-chat) with a grounded prompt
   → answer + sources + contexts  (stored in cache)
```

| Part | Tech |
|---|---|
| API + UI | FastAPI, plain HTML/JS (`app/static`) |
| Vector DB | Postgres 17 + pgvector (`langchain-postgres` v2, async) |
| Embeddings | FastEmbed `BAAI/bge-small-en-v1.5` (runs on CPU, no API key) |
| Reranker | Cohere `rerank-multilingual-v3.0` |
| LLM | DeepSeek `deepseek-chat` |
| Cache | Redis Stack (`langchain-redis` `RedisSemanticCache`) |
| Evaluation | RAGAS (faithfulness, answer relevancy, context precision, context recall) |
| Tracing | LangSmith (optional) |
| Agent (optional) | MCP server + LangChain agent + Streamlit UI |

## Quick start

Requirements: Docker Desktop, a DeepSeek API key, a Cohere API key (trial is fine).

```bash
cp .env.example .env          # then fill in DEEPSEEK_API_KEY and CO_API_KEY
docker compose up -d --build
```

1. Open http://localhost:8000
2. Click **Ingest Data** (loads everything in `data/`; the folder name becomes the category)
3. Ask a question; optionally pick a category in **Search in**

| URL | What |
|---|---|
| http://localhost:8000 | Web UI |
| http://localhost:8000/docs | API docs (Swagger) |
| http://localhost:8001 | RedisInsight (look at the `qa_cache` entries) |
| `localhost:5433` | Postgres (user/password `postgres`) e.g. for pgAdmin |

### API

| Method | Path | Body / result |
|---|---|---|
| POST | `/ask` | `{"question": "...", "category": "policies" \| null}` → `{answer, sources, contexts}` |
| POST | `/ingest` | starts ingestion in the background |
| GET | `/ingest/status` | `idle / running / succeeded / failed` + stats |
| GET | `/categories` | categories present in the DB |
| GET | `/health` | Docker healthcheck |

## Evaluation (RAGAS)

`seed/qna_test.json` has 26 questions with reference answers, including a conflicting-documents question,
a partially answerable one and an unanswerable one. Run from the `app/` folder on the host (the app must be running):

```bash
cd app
../venv/Scripts/python eval_ragas.py      # Windows; use ../venv/bin/python on Linux/macOS
```

Results on the 26 questions (DeepSeek as judge, before the reranker was added):

| faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|
| 0.865 | 0.772 | 0.775 | 0.981 |

## Optional: agent mode (MCP)

`app/agent/` contains an MCP server exposing the tools `rag_ask`, `approve`, `reject`, and a Streamlit
"HR expense compliance" agent that checks claims (`seed/claim_data.json`) against the expense policy.

```bash
# 1) serve the MCP server instead of the plain API (it still serves the UI and /ask)
#    add to .env:  APP_MODULE=app.agent.mcp_server:app
docker compose up -d --force-recreate app

# 2) run the agent UI on the host
venv/Scripts/streamlit run app/agent/policy_agent.py
```

## Project structure

```
app/
  api.py          FastAPI app: UI, /ask, /ingest, /categories, /health
  rag.py          retrieval → rerank → LLM chain, question-level semantic cache
  ingest.py       load, clean, chunk, embed, upsert into pgvector
  utils.py        shared PGEngine + FastEmbed embeddings + vector store factory
  eval_ragas.py   RAGAS evaluation against seed/qna_test.json
  agent/          optional MCP server + Streamlit policy agent
  static/         web UI
data/             source documents, one folder per category
init-db/init.sql  pgvector table (vector(384) + category column)
seed/             evaluation questions + sample expense claims
```

See [IMPROVEMENTS.md](IMPROVEMENTS.md) for the changes made on top of the course version.
