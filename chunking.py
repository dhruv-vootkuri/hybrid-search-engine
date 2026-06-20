import hashlib


def chunk_document(text: str, chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    chunks = []
    n = len(text)
    start = 0
    chunk_index = 0

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            last_period = window.rfind(".")
            if last_period > chunk_size * 0.5:
                end = start + last_period + 1

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunk_id = hashlib.md5(chunk_text.encode("utf-8")).hexdigest()
            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "chunk_index": chunk_index,
                "start": start,
                "end": end,
            })
            chunk_index += 1

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks
