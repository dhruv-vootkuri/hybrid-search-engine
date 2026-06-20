from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from bm25 import bm25_index
from indexing import index_document
from search import hybrid_search, rrf_search

app = FastAPI(title="Hybrid Search Engine")


class IndexRequest(BaseModel):
    doc_id: str
    title: str
    text: str


class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    vector_weight: float = 0.7
    bm25_weight: float = 0.3
    method: Literal["weighted", "rrf"] = "weighted"


@app.post("/index")
async def index_endpoint(req: IndexRequest) -> dict:
    try:
        return index_document(req.doc_id, req.title, req.text)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/search")
async def search_endpoint(req: SearchRequest) -> dict:
    try:
        if req.method == "rrf":
            results = rrf_search(req.query, limit=req.limit)
        else:
            results = hybrid_search(
                req.query, limit=req.limit, vector_weight=req.vector_weight, bm25_weight=req.bm25_weight
            )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"results": results, "count": len(results)}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "bm25_docs": bm25_index.total_docs}
