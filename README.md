# Customer Service RAG MVP

This repository contains a runnable framework for an automated customer service product with:

- FastAPI backend
- React/Vite web chat and admin console
- OpenAI-compatible model gateway
- Local RAG ingestion, chunking, embeddings, retrieval, and citations
- Low-confidence handoff policy
- Docker Compose for API, frontend, Postgres with pgvector, and Redis

The default backend implementation uses an in-process vector store and local hashing embeddings so the MVP can run without external services. The Docker stack includes Postgres/pgvector and Redis as the intended production storage layer.

## Quick Start

```bash
cp .env.example .env
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- Web app: `http://localhost:5173`
- Postgres: `localhost:5432`
- Redis: `localhost:6379`

For local backend tests:

```bash
python3 -m pytest backend/tests
```

## Backend Layout

- `backend/app/main.py` wires FastAPI routes and shared services.
- `backend/app/chat` manages sessions, messages, RAG answer generation, and handoff.
- `backend/app/rag` handles parsing, chunking, embedding, vector search, and knowledge indexing.
- `backend/app/llm_gateway` exposes a provider-neutral model client.
- `backend/app/api` exposes chat, admin, and health APIs.
- `backend/app/evaluation` stores feedback used for later tuning.

## API Surface

Chat:

- `POST /api/chat/sessions`
- `POST /api/chat/sessions/{session_id}/messages`
- `GET /api/chat/sessions/{session_id}/messages`
- `POST /api/chat/sessions/{session_id}/feedback`

Knowledge:

- `POST /api/admin/knowledge/documents`
- `GET /api/admin/knowledge/documents`
- `POST /api/admin/knowledge/documents/{document_id}/reindex`
- `DELETE /api/admin/knowledge/documents/{document_id}`

Handoff:

- `GET /api/admin/conversations`
- `POST /api/admin/conversations/{session_id}/handoff`
- `POST /api/admin/conversations/{session_id}/agent-reply`

## Model Configuration

The gateway expects OpenAI-compatible `/chat/completions` responses. Configure:

- `MODEL_BASE_URL`
- `MODEL_API_KEY`
- `MODEL_NAME`

If `MODEL_API_KEY` is unset or left as `replace-me`, the API uses a deterministic local heuristic model. This is useful for demos and tests, but production deployments should configure a real model provider.

## RAG Notes

The MVP supports `txt`, `md`, `pdf`, and `docx` uploads. Text and Markdown work without optional dependencies. PDF and DOCX parsing use optional libraries when installed and return a clear error otherwise.

The retrieval contract is intentionally independent from storage so pgvector, Qdrant, Milvus, or a managed vector store can be swapped in later without changing chat orchestration.
