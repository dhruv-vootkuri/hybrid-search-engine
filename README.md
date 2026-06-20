# Hybrid Search Engine

A search API combining Pinecone vector search with an in-memory BM25 keyword
index, fused via either weighted scoring or Reciprocal Rank Fusion (RRF). Built
as the Day 4 lab for the Chiron AI Engineering onboarding program.

## Project Layout

- `chunking.py` — overlapping, sentence-boundary-aware document chunking
- `embeddings.py` — local embeddings via `sentence-transformers` (no API key needed)
- `vector_store.py` — Pinecone index setup (`hybrid-search-lab`, 384-dim, cosine, serverless)
- `bm25.py` — `BM25Index` (k1=1.5, b=0.75) with porter-style stopword tokenization
- `indexing.py` — chunk → embed → upsert to Pinecone + BM25 in one pipeline
- `search.py` — `vector_search`, `keyword_search`, `hybrid_search` (weighted fusion),
  `rrf_search` (rank fusion)
- `contextual.py` — optional Gemini-based contextual chunk enrichment
- `main.py` — FastAPI app: `/index`, `/search`, `/health`

## Setup

```bash
uv sync
cp .env.example .env   # fill in PINECONE_API_KEY (and GOOGLE_API_KEY for contextual retrieval)
```

`PINECONE_API_KEY` — free tier at https://www.pinecone.io. The BM25 index,
chunking, and embeddings all work locally with no API key.

## Run Locally

```bash
uv run uvicorn main:app --reload --port 8000
```

```bash
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "doc1", "title": "Hybrid Search", "text": "Hybrid search combines vector and keyword search..."}'

curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how does semantic search work with keywords", "limit": 5}'

curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "vector and keyword combination", "limit": 5, "method": "rrf"}'
```

Without `PINECONE_API_KEY`, `/index` and `/search` return a clean `500`; `/health`
always works and reports the in-memory BM25 document count.

## Deploy

```bash
railway login
railway init
railway variables set PINECONE_API_KEY=your-key
railway up
```

Note: the BM25 index is in-memory and per-process, so it resets on restart and
isn't shared across replicas -- fine for this lab, but worth flagging for a
real production deployment.
