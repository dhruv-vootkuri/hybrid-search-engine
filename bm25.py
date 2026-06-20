import math
import re

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "not", "with", "this", "that", "it",
}


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: dict[str, dict] = {}
        self.doc_lengths: dict[str, int] = {}
        self.avg_doc_length: float = 0.0
        self.df: dict[str, int] = {}
        self.total_docs: int = 0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if t not in STOP_WORDS]

    def add_document(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        tokens = self.tokenize(text)
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1

        self.documents[doc_id] = {"text": text, "tokens": tokens, "tf": tf, "metadata": metadata or {}}
        self.doc_lengths[doc_id] = len(tokens)
        for term in tf:
            self.df[term] = self.df.get(term, 0) + 1
        self.total_docs += 1
        self.avg_doc_length = sum(self.doc_lengths.values()) / self.total_docs

    def search(self, query: str, limit: int = 10) -> list[dict]:
        if self.total_docs == 0:
            return []

        query_tokens = self.tokenize(query)
        scores: dict[str, float] = {}
        n = self.total_docs

        for term in query_tokens:
            df = self.df.get(term)
            if not df:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            for doc_id, doc in self.documents.items():
                tf = doc["tf"].get(term)
                if not tf:
                    continue
                doc_len = self.doc_lengths[doc_id]
                tf_score = (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
                )
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf_score

        results = [
            {
                "id": doc_id,
                "text": self.documents[doc_id]["text"],
                "metadata": self.documents[doc_id]["metadata"],
                "score": score,
            }
            for doc_id, score in scores.items()
        ]
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:limit]


bm25_index = BM25Index()
