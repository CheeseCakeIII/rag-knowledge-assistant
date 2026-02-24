# RAG Knowledge Assistant (OpenAI optional + local fallback)

A portfolio-grade **RAG** project that works in two modes:

- **Real AI mode**: OpenAI embeddings + OpenAI chat model (when `OPENAI_API_KEY` is set)
- **No-key mode**: local embeddings (**FastEmbed**) + local **LLM stub** that still uses retrieval and citations  
  (so anyone can run the demo without paying for keys)

**Highlights**
- Upload docs → chunk → index in **Qdrant**
- Ask questions → **hybrid retrieval** (Vector + BM25) → answer with **citations**
- Provider auto-switching (`LLM_PROVIDER=auto`, `EMBEDDINGS_PROVIDER=auto`)
- Dockerized stack: Qdrant + API + UI

---

## Quickstart (Docker)

1) Create `.env` from template:

```bash
cp .env.example .env
```

2) Run:

```bash
docker compose up --build
```

3) Open UI: `http://localhost:8501`  
API docs: `http://localhost:8000/docs`

> If you add `OPENAI_API_KEY` in `.env`, the system will automatically switch to OpenAI for LLM/embeddings.

---

## Quickstart (Local, without Docker)

```bash
pip install -e ".[dev,ui,openai]"
cp .env.example .env
# (optional) put OPENAI_API_KEY in .env
uvicorn app.main:app --reload
streamlit run ui/streamlit_app.py
```

---

## How it works

**Ingestion**
1) Extract text
2) Chunk with overlap
3) Compute embeddings (OpenAI or FastEmbed)
4) Store in Qdrant + store raw chunks in payload
5) Build BM25 index in-memory per collection (fast + simple)

**Query**
1) Hybrid retrieve:
   - Vector search (Qdrant)
   - BM25 search (rank-bm25)
2) Fuse scores (weighted by `HYBRID_ALPHA`)
3) Build context window and generate answer
4) Return answer + citations (document name, chunk id, score)

---

## Key configuration

- `LLM_PROVIDER`: `auto | openai | mock`
- `EMBEDDINGS_PROVIDER`: `auto | openai | fastembed`
- `TOP_K`: number of chunks used
- `HYBRID_ALPHA`: 0..1 (higher = more vector-heavy)
- `CHUNK_SIZE`, `CHUNK_OVERLAP`

---

## API

- `POST /ingest` (multipart file)
- `POST /query` JSON:
  ```json
  {
    "question": "…",
    "mode": "hybrid",
    "top_k": 6
  }
  ```
- `GET /docs`
- `GET /health`

---

## Evaluation

A tiny, practical eval runner:

```bash
make eval
```

Outputs:
- latency stats
- “citation coverage” (did answer include sources?)
- rough “context hit” (does retrieved context contain expected keywords)

---

## Why this is good for hiring

This repo demonstrates:
- end-to-end RAG pipeline
- production-ish API + UI demo
- provider abstraction and graceful fallback
- reproducibility via Docker
- basic evaluation + tests + CI-ready structure

---

## License
MIT
