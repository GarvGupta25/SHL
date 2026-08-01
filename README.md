# Stateless Recommendation Agent

A production-minded SHL assessment recommendation API that combines stateless conversation handling, FAISS retrieval, catalog-grounded generation, and guarded LLM routing.

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/FAISS-vector%20search-0467DF?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![Sentence Transformers](https://img.shields.io/badge/SentenceTransformers-BGE-FFB000?style=for-the-badge)](https://www.sbert.net/)
[![Groq](https://img.shields.io/badge/Groq-LLM%20provider-F55036?style=for-the-badge)](https://groq.com/)
[![Gemini](https://img.shields.io/badge/Gemini-optional%20provider-4285F4?style=for-the-badge)](https://ai.google.dev/)

</div>

## Table of Contents

- [Project Overview](#project-overview)
- [Architecture Diagram](#architecture-diagram)
- [End-to-End Flow](#end-to-end-flow)
- [System Components](#system-components)
- [Repository Structure](#repository-structure)
- [Features](#features)
- [Retrieval Pipeline](#retrieval-pipeline)
- [Routing and Generation](#routing-and-generation)
- [Stateless Conversation Design](#stateless-conversation-design)
- [Installation](#installation)
- [Configuration](#configuration)
- [Environment Variables](#environment-variables)
- [Running Locally](#running-locally)
- [Running with Docker](#running-with-docker)
- [Deploying on Render](#deploying-on-render)
- [Example Usage](#example-usage)
- [API Endpoints](#api-endpoints)
- [Catalog and Index Rebuild](#catalog-and-index-rebuild)
- [Evaluation](#evaluation)
- [Cleanup Notes](#cleanup-notes)
- [Future Work](#future-work)

## Project Overview

Stateless Recommendation Agent is a FastAPI service for recommending SHL assessments from a fixed product catalog. It accepts the full chat history on every request, classifies the user's intent, retrieves relevant catalog entries from a local FAISS index, and asks an LLM to produce a JSON response grounded only in the retrieved candidates.

The application is designed around practical reliability constraints:

- no server-side session storage;
- schema-validated request and response objects;
- bounded LLM retries and timeouts;
- fallback routing when the LLM router fails;
- catalog-only recommendation validation;
- support for both Groq and Gemini JSON generation;
- prebuilt FAISS assets for fast startup;
- deployment files for Docker, Procfile hosts, and Render.

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Client["Client or evaluator"]
        CHAT["Chat UI / test harness"]
        CURL["HTTP client"]
    end

    subgraph API["FastAPI service"]
        MAIN["main.py<br/>/chat orchestration"]
        SCHEMA["Pydantic schemas"]
        SAFE["Safe response formatter"]
    end

    subgraph Router["Intent routing"]
        LLMROUTE["LLM JSON router"]
        HEURISTIC["Heuristic fallback"]
        POLICY["Off-topic and legal guardrails"]
    end

    subgraph Retrieval["Catalog retrieval"]
        EMBED["BGE-small query embedding"]
        FAISS[("catalog.index<br/>FAISS inner-product search")]
        META[("catalog_meta.json<br/>catalog metadata")]
        FILTER["Duration and exact-name helpers"]
    end

    subgraph Generation["Answer generation"]
        CAND["Candidate block builder"]
        GROQ["Groq JSON chat completion"]
        GEMINI["Gemini JSON generation"]
        VALIDATE["Catalog URL validation"]
    end

    CHAT --> MAIN
    CURL --> MAIN
    MAIN --> SCHEMA
    MAIN --> LLMROUTE
    LLMROUTE --> HEURISTIC
    LLMROUTE --> POLICY
    MAIN --> EMBED
    EMBED --> FAISS
    FAISS --> META
    META --> FILTER
    FILTER --> CAND
    CAND --> GROQ
    CAND --> GEMINI
    GROQ --> VALIDATE
    GEMINI --> VALIDATE
    VALIDATE --> SAFE
    SAFE --> CHAT
```

## End-to-End Flow

1. A client sends `POST /chat` with the full conversation in `messages`.
2. `main.py` converts Pydantic message objects into a plain history list.
3. `router.py` classifies the conversation into `clarify`, `recommend`, `refine`, `compare`, `off_topic`, or `legal_or_policy`.
4. If the request is unsafe, off-topic, or too vague, the API returns a guarded response or a clarifying question.
5. `generate.py` builds a retrieval query from the conversation and extracted constraints.
6. `retrieval.py` embeds the query with `BAAI/bge-small-en-v1.5` and searches `catalog.index`.
7. Priority rules force in important known assessments for common benchmark scenarios.
8. The LLM receives only retrieved candidates and must return strict JSON.
9. Returned recommendations are validated against the retrieved catalog URLs before being sent back.
10. If the conversation approaches the evaluator turn limit, the API forces a best-effort shortlist.

## System Components

| Component | Purpose | Key files |
|---|---|---|
| API service | Exposes health and chat endpoints, handles response safety | `main.py` |
| Intent router | Classifies user intent and extracts constraints | `router.py` |
| Retrieval layer | Loads BGE embeddings, FAISS index, and catalog metadata | `retrieval.py` |
| Generation layer | Builds grounded prompts, calls LLMs, validates recommendations | `generate.py` |
| LLM client | Provides Groq/Gemini JSON calls with retry and parsing helpers | `llm_client.py` |
| Index builder | Rebuilds FAISS index and metadata from the cleaned catalog | `build_index.py` |
| Evaluation helper | Runs sample conversations against a local API | `eval.py` |
| Deployment files | Container and hosted runtime configuration | `Dockerfile`, `Procfile`, `render.yaml` |

## Repository Structure

```text
stateless-recommendation-agent/
├── main.py                  # FastAPI app and /chat orchestration
├── router.py                # Intent classifier plus heuristic fallback
├── retrieval.py             # BGE embedding and FAISS retrieval
├── generate.py              # Candidate grounding and response generation
├── llm_client.py            # Groq/Gemini client helpers
├── build_index.py           # Rebuilds catalog.index and catalog_meta.json
├── eval.py                  # Local sample-conversation evaluator
├── catalog_clean.json       # Cleaned SHL catalog source
├── catalog_meta.json        # Runtime metadata loaded by retrieval.py
├── catalog.index            # Prebuilt FAISS vector index
├── shl_product_catalog.json # Original/source catalog artifact
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container runtime
├── Procfile                 # Procfile-compatible deployment start command
├── render.yaml              # Render service definition
├── .dockerignore            # Docker build exclusions
├── .gitignore               # Local/cache exclusions
└── README.md
```

## Features

- Stateless `/chat` API that receives complete history each turn.
- SHL-specific recommendation flow for assessment selection and comparison.
- Intent classification with LLM-first routing and local fallback heuristics.
- Guardrails for prompt injection, off-topic questions, and legal/policy requests.
- FAISS semantic retrieval over a cleaned SHL product catalog.
- BGE-small sentence-transformer embeddings for compact local retrieval.
- Catalog-grounded LLM prompt that prevents invented assessment names and URLs.
- Recommendation validation against known catalog entries.
- Priority rules for common roles such as sales, finance, healthcare admin, Java, contact center, safety, and graduate hiring.
- Forced exact-name matching for comparison requests such as OPQ vs GSA.
- Docker, Render, and Procfile deployment support.

## Retrieval Pipeline

The retrieval path is intentionally simple and fast:

1. The user's full conversation is condensed into a retrieval query.
2. Extracted role, seniority, skill, and named-assessment constraints are appended.
3. The query is embedded with `BAAI/bge-small-en-v1.5`.
4. FAISS searches the prebuilt `catalog.index` with normalized inner-product similarity.
5. Catalog metadata is loaded from `catalog_meta.json`.
6. Optional filters remove results that violate constraints such as maximum duration.
7. Domain-specific priority rules move high-signal catalog matches to the top.
8. Exact named assessments are force-included for comparison and refinement turns.

## Routing and Generation

`router.py` asks the configured LLM provider to return strict JSON describing the user's intent and constraints. If that call fails, the heuristic router still handles common cases such as:

- role or skill-based recommendations;
- assessment comparisons;
- off-topic prompt-injection attempts;
- legal, compliance, or HR-policy questions.

`generate.py` then builds a candidate-only prompt. The model may recommend only products from the candidate list, and the app validates every returned URL before it leaves the API.

## Stateless Conversation Design

The service does not store chat state between calls. Every request includes:

```json
{
  "messages": [
    {"role": "user", "content": "I need an assessment for a Java developer."},
    {"role": "assistant", "content": "Here are the closest matches..."},
    {"role": "user", "content": "Add something for Docker too."}
  ]
}
```

This makes the API easy to run behind horizontally scaled web services because any instance can answer the next turn.

## Installation

```bash
git clone https://github.com/GarvGupta25/stateless-recommendation-agent.git
cd stateless-recommendation-agent

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Create a local `.env` file in the project root:

```bash
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant
```

To use Gemini instead:

```bash
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.0-flash
```

## Environment Variables

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `LLM_PROVIDER` | No | `groq` if `GROQ_API_KEY` exists, otherwise `gemini` | Selects `groq` or `gemini`. |
| `GROQ_API_KEY` | Required for Groq | None | API key for Groq chat completions. |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Groq model used for routing/generation. |
| `GEMINI_API_KEY` | Required for Gemini | None | API key for Gemini generation. |
| `GEMINI_MODEL` | No | `gemini-2.0-flash` | Gemini model used for routing/generation. |
| `PORT` | No | `8000` in Docker command | Runtime port used by hosted services. |

## Running Locally

```bash
uvicorn main:app --reload
```

Open:

- API health: `http://127.0.0.1:8000/health`
- FastAPI docs: `http://127.0.0.1:8000/docs`

## Running with Docker

```bash
docker build -t stateless-recommendation-agent .
docker run --rm -p 8000:8000 --env-file .env stateless-recommendation-agent
```

The container starts:

```bash
uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
```

## Deploying on Render

This repository includes `render.yaml` for a Python web service:

```yaml
buildCommand: pip install -r requirements.txt
startCommand: uvicorn main:app --host 0.0.0.0 --port $PORT
```

Add the required API key as a private environment variable in Render before deploying.

## Example Usage

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status": "ok"}
```

### Ask for Recommendations

```bash
curl -X POST "http://127.0.0.1:8000/chat" ^
  -H "Content-Type: application/json" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"I need assessments for a senior Java developer who works with Spring, REST APIs, SQL, AWS, and Docker.\"}]}"
```

### Python Client

```python
import requests

history = [
    {
        "role": "user",
        "content": "I need an assessment for a graduate financial analyst role.",
    }
]

response = requests.post(
    "http://127.0.0.1:8000/chat",
    json={"messages": history},
    timeout=35,
)
response.raise_for_status()
print(response.json())
```

### Sample Response Shape

```json
{
  "reply": "Here are the assessments that best fit what you've described.\n\n- SHL Verify Interactive - Numerical Reasoning: https://www.shl.com/products/...",
  "recommendations": [
    {
      "name": "SHL Verify Interactive - Numerical Reasoning",
      "url": "https://www.shl.com/products/product-catalog/view/...",
      "test_type": "A"
    }
  ],
  "end_of_conversation": false
}
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Returns service health. |
| `POST` | `/chat` | Classifies intent, retrieves catalog matches, and returns grounded recommendations. |

## Catalog and Index Rebuild

The runtime uses `catalog.index` and `catalog_meta.json`. To rebuild them from `catalog_clean.json`:

```bash
python build_index.py
```

This regenerates:

- `catalog.index`;
- `catalog_meta.json`;
- `catalog_vectors.npy`.

`catalog_vectors.npy` is a local rebuild artifact and is ignored by default because the API reads the FAISS index directly.

## Evaluation

`eval.py` is a local helper for running sample conversation files against a running API and computing a rough Recall@10 score from expected SHL URLs.

Before using it, update `SAMPLE_DIR` to point at your local sample conversation folder, then run:

```bash
python eval.py
```

The script expects the API to be running at:

```text
http://127.0.0.1:8000
```

## Cleanup Notes

This repository should keep source code, deployment files, catalog metadata, and the FAISS index under version control. Local editor scratch files, Python caches, virtual environments, coverage output, logs, temporary files, and regenerated vector dumps should stay out of version control.

The cleanup pass removed:

- `tempCodeRunnerFile.python`, an editor scratch file;
- `catalog_vectors.npy`, an unused rebuild artifact;
- a stale duplicate router implementation that referenced removed helper names.

## Future Work

- Add automated tests for routing, fallback behavior, and response validation.
- Replace hardcoded evaluation paths with CLI arguments.
- Add a small public fixture set for repeatable Recall@10 checks.
- Add formatting and linting configuration.
- Add CI for import checks, API smoke tests, and index-file presence.
- Add request-level observability for latency and provider failures.
- Consider a hybrid keyword plus vector retrieval path for exact skill names.
