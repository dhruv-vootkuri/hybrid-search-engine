import os

from google import genai

from bm25 import bm25_index
from chunking import chunk_document
from embeddings import get_embeddings_batch
from vector_store import get_index

MODEL_NAME = "gemini-2.0-flash"
UPSERT_BATCH_SIZE = 100


def _get_client() -> genai.Client:
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set -- cannot use contextual retrieval.")
    return genai.Client(api_key=api_key)


def enrich_chunk_with_context(document_title: str, full_document: str, chunk: str) -> str:
    client = _get_client()
    prompt = f"""Document title: {document_title}

Document excerpt (first ~3000 chars):
{full_document[:3000]}

Chunk to contextualize:
{chunk}

Write a 1-2 sentence prefix explaining what this chunk is about in the context of
the whole document. Respond with ONLY the prefix, no preamble."""
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    prefix = (response.text or "").strip()
    return f"{prefix}\n\n{chunk}"


def index_with_contextual_retrieval(doc_id: str, title: str, text: str) -> dict:
    chunks = chunk_document(text)
    enriched_texts = [enrich_chunk_with_context(title, text, c["text"]) for c in chunks]
    vectors_values = get_embeddings_batch(enriched_texts, batch_size=64)

    index = get_index()
    pinecone_vectors = []
    for chunk, enriched, values in zip(chunks, enriched_texts, vectors_values):
        vector_id = f"{doc_id}_{chunk['id']}"
        metadata = {
            "doc_id": doc_id,
            "title": title,
            "text": enriched,
            "chunk_index": chunk["chunk_index"],
        }
        pinecone_vectors.append({"id": vector_id, "values": values, "metadata": metadata})
        bm25_index.add_document(vector_id, enriched, metadata)

    for i in range(0, len(pinecone_vectors), UPSERT_BATCH_SIZE):
        index.upsert(vectors=pinecone_vectors[i:i + UPSERT_BATCH_SIZE])

    return {"doc_id": doc_id, "chunks_indexed": len(chunks), "total_chars": len(text)}
