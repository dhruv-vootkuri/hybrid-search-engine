from bm25 import bm25_index
from chunking import chunk_document
from embeddings import get_embeddings_batch
from vector_store import get_index

UPSERT_BATCH_SIZE = 100


def index_document(doc_id: str, title: str, text: str) -> dict:
    chunks = chunk_document(text)
    texts = [c["text"] for c in chunks]
    vectors_values = get_embeddings_batch(texts, batch_size=64)

    index = get_index()
    pinecone_vectors = []
    for chunk, values in zip(chunks, vectors_values):
        vector_id = f"{doc_id}_{chunk['id']}"
        metadata = {
            "doc_id": doc_id,
            "title": title,
            "text": chunk["text"],
            "chunk_index": chunk["chunk_index"],
        }
        pinecone_vectors.append({"id": vector_id, "values": values, "metadata": metadata})
        bm25_index.add_document(vector_id, chunk["text"], metadata)

    for i in range(0, len(pinecone_vectors), UPSERT_BATCH_SIZE):
        batch = pinecone_vectors[i:i + UPSERT_BATCH_SIZE]
        index.upsert(vectors=batch)

    return {
        "doc_id": doc_id,
        "chunks_indexed": len(chunks),
        "total_chars": len(text),
    }
