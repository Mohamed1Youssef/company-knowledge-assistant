# Company Knowledge Assistant (RAG)

A Retrieval-Augmented Generation (RAG) application designed to help employees access company knowledge through natural language questions.

The assistant retrieves relevant information from internal documents — including policies, FAQs, employee handbooks, guides, and announcements — and generates grounded answers with supporting sources. When the available documents do not contain sufficient information, it explicitly responds with **"I don't know."** When they cover only part of a question, it answers that part and states what is not covered.

![Question answered from company documents, with sources](docs/images/demo-answer.png)

## Key Features

- **Document Ingestion** — Supports PDF, DOCX, Markdown, and plain text documents.
- **Semantic Search** — HNSW-based similarity search using PostgreSQL and pgvector.
- **Local Embeddings** — CPU-based embedding generation without external API costs.
- **Metadata Filtering** — Restricts document retrieval to specific categories.
- **Semantic Reranking** — Improves retrieval relevance using Cohere.
- **Semantic Caching** — Reuses answers for semantically similar questions to reduce latency and LLM costs.
- **Grounded Generation** — Generates context-aware answers with supporting sources.
- **RAG Evaluation** — Measures retrieval and generation quality using RAGAS.
- **MCP Integration** — Extends the RAG pipeline into an optional agent-based workflow.
- **Observability** — Optional tracing and debugging through LangSmith.
- **Dockerized Deployment** — Runs the application and its infrastructure using Docker Compose.

## Architecture

The system is divided into two main pipelines: document ingestion and question answering. An optional MCP-based agent extends the question-answering capabilities into a policy compliance workflow.

### 1. Document Ingestion Pipeline

Documents are loaded, processed, split into overlapping chunks, and converted into dense vector embeddings before being stored in PostgreSQL.

```mermaid
flowchart TD
    A["Company Documents<br/>PDF · DOCX · Markdown · TXT"]
    B["Document Loading<br/>LangChain Loaders"]
    C["Text Cleaning & Chunking<br/>900 characters · 120 overlap"]
    D["Embedding Generation<br/>FastEmbed · BGE Small EN v1.5"]
    E[("PostgreSQL + pgvector<br/>384-dimensional vectors<br/>HNSW · Cosine Distance")]

    A --> B --> C --> D --> E
```

Each document inherits its category from its parent directory. This category is stored as metadata alongside the document embeddings, enabling category-specific retrieval.

### 2. Question-Answering Pipeline

Incoming questions are first checked against the semantic cache. On a cache miss, the system retrieves relevant document chunks, reranks them, and passes the most relevant context to the language model.

```mermaid
flowchart TD
    A["Employee Question"]
    B["FastAPI"]
    C{"Semantic Cache<br/>Redis Stack"}
    D["Vector Similarity Search<br/>pgvector · Top 10"]
    E["Cohere Reranker<br/>Top 3"]
    F["Grounded Prompt"]
    G["DeepSeek LLM"]
    H["Answer + Sources + Contexts"]
    I["Return Response"]
    J[("PostgreSQL + pgvector")]

    A --> B --> C
    C -->|Cache Hit| I
    C -->|Cache Miss| D
    J --> D
    D --> E --> F --> G --> H
    H --> I
    H -.->|Cache Response| C
```

The retrieval and generation process consists of:

1. **Semantic Cache Lookup:** Checks for a previously answered, semantically similar question within the same category.
2. **Vector Retrieval:** Retrieves the 10 most relevant document chunks using cosine similarity, with optional category filtering.
3. **Reranking:** Uses Cohere to rerank the retrieved chunks and select the top 3.
4. **Prompt Construction:** Combines the selected context with the employee's question and grounding instructions.
5. **Answer Generation:** DeepSeek generates an answer based on the retrieved context.
6. **Response Caching:** Stores the generated answer, sources, and contexts for future requests.

#### Semantic cache in action

The same question asked twice: the first request runs the full pipeline (**1.14 s**), the repeat is served from Redis (**0.01 s**). Every request is traced in LangSmith, with a `cache_hit` flag.

![Repeated question answered from the FAQ category](docs/images/cache-example.png)

![LangSmith traces: 1.14 s on a cache miss vs 0.01 s on a cache hit](docs/images/cache-latency-langsmith.png)

### 3. Optional Agent Architecture

The application can also operate as an MCP server, allowing a LangChain agent to retrieve company knowledge and make policy-based expense compliance decisions.

```mermaid
flowchart TD
    A["Streamlit UI"]
    B["LangChain Policy Agent"]
    C["MCP Server"]
    D["rag_ask"]
    E["approve"]
    F["reject"]
    G["RAG Pipeline"]

    A <--> B
    B <--> C
    C --> D
    C --> E
    C --> F
    D <--> G
```

## Technology Stack

| Component | Technology |
|---|---|
| Backend | FastAPI |
| Frontend | HTML, JavaScript |
| RAG Framework | LangChain |
| Vector Database | PostgreSQL 17 + pgvector |
| Vector Index | HNSW |
| Similarity Metric | Cosine Similarity |
| Vector Store Integration | `langchain-postgres` v2 (Async) |
| Embedding Framework | FastEmbed |
| Embedding Model | `BAAI/bge-small-en-v1.5` |
| Embedding Dimensions | 384 |
| Reranking | Cohere `rerank-multilingual-v3.0` |
| Language Model | DeepSeek `deepseek-chat` |
| Semantic Cache | Redis Stack + `RedisSemanticCache` |
| Evaluation | RAGAS |
| Observability | LangSmith (Optional) |
| Agent Integration | MCP + LangChain |
| Agent Interface | Streamlit |
| Infrastructure | Docker Compose |

## Getting Started

### Prerequisites

- Docker Desktop
- DeepSeek API key
- Cohere API key (a trial key is sufficient)

### Installation

Create the environment configuration file:

```bash
cp .env.example .env
```

Configure the required API keys in `.env`:

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
CO_API_KEY=your_cohere_api_key
```

Build and start the services:

```bash
docker compose up -d --build
```

### Usage

1. Open the web interface at http://localhost:8000.
2. Click **Ingest Data** to process the documents in the `data/` directory.
3. Wait for document ingestion to complete.
4. Enter a question in the web interface.
5. Optionally select a category using the **Search in** dropdown to narrow the retrieval scope.

### Available Services

| Service | Address |
|---|---|
| Web Application | http://localhost:8000 |
| Swagger API Documentation | http://localhost:8000/docs |
| RedisInsight | http://localhost:8001 |
| PostgreSQL | `localhost:5433` |

RedisInsight can be used to inspect semantic cache entries under `qa_cache`.

The default local PostgreSQL username and password are both `postgres`.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | Submit a question to the RAG pipeline |
| `POST` | `/ingest` | Start background document ingestion |
| `GET` | `/ingest/status` | Retrieve ingestion status and statistics |
| `GET` | `/categories` | List available document categories |
| `GET` | `/health` | Application health check |

### Ask a Question

```http
POST /ask
Content-Type: application/json
```

Example request:

```json
{
  "question": "What is the company expense reimbursement policy?",
  "category": "policies"
}
```

Set `category` to `null` to search across all categories. The response contains `answer`, `sources` (document paths) and `contexts` (the retrieved chunks used for generation).

## RAG Evaluation

The RAG pipeline is evaluated using **RAGAS** to measure both retrieval effectiveness and answer quality.

The evaluation dataset (`seed/qna_test.json`) contains 26 questions with reference answers, covering scenarios such as:

- Standard answerable questions.
- Questions involving conflicting documents.
- Partially answerable questions.
- Questions that cannot be answered from the available knowledge base.

### Results

| Metric | What it measures | Baseline<br/>(vector top 5) | **Current**<br/>(vector top 10 → rerank top 3) |
|---|---|---:|---:|
| Faithfulness | Answer is supported by the retrieved context | 0.865 | **0.959** |
| Answer Relevancy | Answer addresses the question | 0.772 | **0.832** |
| Context Precision | Retrieved chunks are relevant | 0.775 | **0.808** |
| Context Recall | Retrieval found the information needed | 0.981 | **0.904** |

- Reranking mainly improved **faithfulness**: fewer, better chunks leave the model less irrelevant text to draw from.
- Recall dropped because only 3 chunks reach the LLM. Raising the reranker's `top_n` to 5 did **not** recover it (same failing questions), so the missing facts are lost earlier, in vector search.
- RAGAS gives **0 answer relevancy to correct "I don't know" answers** (unanswerable test questions), which lowers that average.
- Re-scoring identical answers moved the averages by up to ±0.03, so smaller differences are judge noise.

> DeepSeek is used as the judge. Clear the answer cache before an evaluation run, otherwise cached answers from earlier runs are scored.

### Running the Evaluation

Ensure the application is running before executing the evaluation script.

**Windows:**

```bash
cd app
../venv/Scripts/python eval_ragas.py
```

**Linux / macOS:**

```bash
cd app
../venv/bin/python eval_ragas.py
```

## Design Decisions

Problems found while building and testing, and how they were solved:

| Decision | Why |
|---|---|
| **Question-level cache** instead of LangChain's LLM-level cache | The LLM-level cache embeds the whole prompt (question + retrieved chunks). Questions that retrieve the same chunks look almost identical, so a PTO question received a cached *travel* answer. Now only the question is embedded, scoped per category. |
| **Cache cleared after every ingest** | Cached answers can become wrong when documents change (a stale "I don't know" survived a re-ingest). |
| **Idempotent ingestion** | Chunk IDs are deterministic (`uuid5(source, page, chunk#)`), so re-ingesting updates rows instead of duplicating them; chunks of deleted files are removed. |
| **PDF text cleanup** | One PDF font made the extractor read `₹` as `I` (`I1,500/day`); fixed during ingestion. |
| **Partial-answer prompt rule** | Without it the model answered the general part of a question and silently dropped conditions such as *"outside office hours"*. |
| **One chain per category, built once** | Avoids creating new retriever, reranker and LLM clients on every request. |
| **RAGAS with DeepSeek** | DeepSeek only accepts `n=1` completions, so the judge uses `bypass_n=True`; FastEmbed is wrapped so RAGAS can log its model name. Both previously made `answer_relevancy` return `nan`. |

## Optional: MCP Agent Mode

The project includes an optional **HR Expense Compliance Agent** that demonstrates how a RAG application can be integrated into an agentic workflow using the Model Context Protocol (MCP).

The agent evaluates sample expense claims from `seed/claim_data.json` against company expense policies retrieved through the RAG pipeline.

### Available MCP Tools

| Tool | Purpose |
|---|---|
| `rag_ask` | Retrieve company knowledge through the RAG pipeline |
| `approve` | Approve an expense claim |
| `reject` | Reject an expense claim |

### Running the Agent

Update the application entry point in `.env`:

```env
APP_MODULE=app.agent.mcp_server:app
```

Restart the application container:

```bash
docker compose up -d --force-recreate app
```

The MCP-enabled application continues to serve the existing web interface and `/ask` endpoint.

Launch the Streamlit agent interface on the host:

**Windows:**

```bash
venv/Scripts/streamlit run app/agent/policy_agent.py
```

**Linux / macOS:**

```bash
venv/bin/streamlit run app/agent/policy_agent.py
```

## Project Structure

```text
.
├── app/
│   ├── api.py              # FastAPI application and REST endpoints
│   ├── rag.py              # Retrieval, reranking, generation, and caching
│   ├── ingest.py           # Document loading and ingestion pipeline
│   ├── utils.py            # Shared database and embedding utilities
│   ├── eval_ragas.py       # RAGAS evaluation pipeline
│   ├── agent/
│   │   ├── mcp_server.py   # MCP server and exposed tools
│   │   └── policy_agent.py # Streamlit expense compliance agent
│   └── static/            # Web interface
├── data/                  # Source documents organized by category
├── init-db/
│   └── init.sql           # pgvector database schema
├── seed/
│   ├── qna_test.json       # RAG evaluation dataset
│   └── claim_data.json     # Sample employee expense claims
├── docs/images/           # README screenshots
├── .env.example           # Environment configuration template
├── docker-compose.yml     # Container orchestration
└── README.md
```

## Course Attribution & Project Extensions

This project was initially developed as part of the Udemy course:

**Hands-On RAG with LangChain: Build Real-World Projects**  
Instructor: **Bharath Thippireddy**

Building on the concepts and implementations covered in the course, the project was adapted and extended to explore alternative technologies, retrieval optimization, cost-efficient inference, evaluation, and agent integration.

The main adaptations and extensions include:

| Area | Implementation |
|---|---|
| LLM Integration | Replaced OpenAI with DeepSeek |
| Embedding Generation | Introduced local FastEmbed embeddings to eliminate external embedding API costs |
| Retrieval Optimization | Added Cohere semantic reranking |
| Caching | Implemented category-aware, question-level semantic caching using Redis, with cache hits traced in LangSmith |
| Metadata Filtering | Added category-specific document retrieval |
| Evaluation | Integrated RAGAS for systematic pipeline evaluation |
| Agent Integration | Added an optional MCP-based expense compliance workflow |

The project serves as a practical exploration of end-to-end RAG system design, covering document processing, vector indexing, retrieval optimization, grounded generation, semantic caching, evaluation, and agentic workflows.
