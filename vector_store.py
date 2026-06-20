import os

from pinecone import Pinecone, ServerlessSpec

INDEX_NAME = "hybrid-search-lab"
DIMENSION = 384

_pc: Pinecone | None = None
_index = None


def _client() -> Pinecone:
    global _pc
    if _pc is None:
        api_key = os.environ.get("PINECONE_API_KEY", "")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY is not set -- cannot use Pinecone.")
        _pc = Pinecone(api_key=api_key)
    return _pc


def setup_pinecone():
    global _index
    pc = _client()
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    _index = pc.Index(INDEX_NAME)
    return _index


def get_index():
    global _index
    if _index is None:
        return setup_pinecone()
    return _index
