from bm25 import bm25_index
from embeddings import get_embedding
from vector_store import get_index


def embed_query(query: str) -> list[float]:
    return get_embedding(query)


def vector_search(query_embedding: list[float], limit: int = 20) -> list[dict]:
    index = get_index()
    response = index.query(vector=query_embedding, top_k=limit, include_metadata=True)
    return [
        {
            "id": match.id,
            "text": (match.metadata or {}).get("text", ""),
            "metadata": match.metadata or {},
            "vector_score": match.score,
        }
        for match in response.matches
    ]


def keyword_search(query: str, limit: int = 20) -> list[dict]:
    results = bm25_index.search(query, limit=limit)
    return [
        {"id": r["id"], "text": r["text"], "metadata": r["metadata"], "bm25_score": r["score"]}
        for r in results
    ]


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    range_ = (hi - lo) or 1.0
    return {k: (v - lo) / range_ for k, v in scores.items()}


def hybrid_search(
    query: str,
    limit: int = 10,
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[dict]:
    query_embedding = embed_query(query)
    vec_results = vector_search(query_embedding, limit=limit * 3)
    kw_results = keyword_search(query, limit=limit * 3)

    by_id: dict[str, dict] = {}
    vector_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}

    for r in vec_results:
        by_id[r["id"]] = r
        vector_scores[r["id"]] = r["vector_score"]
    for r in kw_results:
        by_id.setdefault(r["id"], r)
        bm25_scores[r["id"]] = r["bm25_score"]

    norm_vector = _min_max_normalize(vector_scores)
    norm_bm25 = _min_max_normalize(bm25_scores)

    merged = []
    for doc_id, base in by_id.items():
        v = norm_vector.get(doc_id, 0.0)
        b = norm_bm25.get(doc_id, 0.0)
        merged.append({
            "id": doc_id,
            "text": base["text"],
            "metadata": base["metadata"],
            "vector_score": vector_scores.get(doc_id, 0.0),
            "bm25_score": bm25_scores.get(doc_id, 0.0),
            "hybrid_score": vector_weight * v + bm25_weight * b,
        })

    merged.sort(key=lambda r: r["hybrid_score"], reverse=True)
    return merged[:limit]


def rrf_search(query: str, limit: int = 10, k: int = 60) -> list[dict]:
    query_embedding = embed_query(query)
    vec_results = vector_search(query_embedding, limit=limit * 3)
    kw_results = keyword_search(query, limit=limit * 3)

    by_id: dict[str, dict] = {}
    rrf_scores: dict[str, float] = {}

    for rank, r in enumerate(vec_results):
        by_id[r["id"]] = r
        rrf_scores[r["id"]] = rrf_scores.get(r["id"], 0.0) + 1.0 / (k + rank + 1)
    for rank, r in enumerate(kw_results):
        by_id.setdefault(r["id"], r)
        rrf_scores[r["id"]] = rrf_scores.get(r["id"], 0.0) + 1.0 / (k + rank + 1)

    merged = [
        {"id": doc_id, "text": by_id[doc_id]["text"], "metadata": by_id[doc_id]["metadata"], "rrf_score": score}
        for doc_id, score in rrf_scores.items()
    ]
    merged.sort(key=lambda r: r["rrf_score"], reverse=True)
    return merged[:limit]
