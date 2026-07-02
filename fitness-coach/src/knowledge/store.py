"""Vector store backed by sklearn TfidfVectorizer + cosine_similarity.

Zero external dependencies beyond scikit-learn (already installed).
For a domain-specific knowledge base with ~50 curated chunks, TF-IDF
keyword matching is a pragmatic choice — no embedding model download,
instant startup, good precision on Chinese fitness terminology.
"""

import json
import logging
import os
import pickle
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import KNOWLEDGE_CHUNKS

INDEX_DIR = "data/knowledge"
INDEX_PATH = os.path.join(INDEX_DIR, "tfidf.pkl")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.json")


class KnowledgeStore:
    def __init__(self, index_dir: str = INDEX_DIR):
        self.index_dir = index_dir
        self.chunks: list[dict] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None

        os.makedirs(index_dir, exist_ok=True)

        if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
            self._load()
        else:
            self._build()

    def search(self, query: str, category: str = "all",
               top_k: int = 3, score_threshold: float = 0.05) -> list[dict]:
        """Return top-k knowledge chunks sorted by cosine similarity."""
        if self.vectorizer is None or self.matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()

        # Collect (index, score) pairs, optionally filter by category
        indexed = []
        for i, score in enumerate(scores):
            if score < score_threshold:
                continue
            if category != "all" and self.chunks[i].get("category") != category:
                continue
            indexed.append((i, score))

        indexed.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in indexed[:top_k]:
            c = dict(self.chunks[idx])
            c["score"] = round(float(score), 4)
            del c["_combined"]  # internal field, not for LLM
            results.append(c)

        return results

    def _build(self):
        """Build TF-IDF index from knowledge chunks and persist."""
        self.chunks = list(KNOWLEDGE_CHUNKS)

        # Combine title + content + tags into a single searchable text field
        for c in self.chunks:
            c["_combined"] = f"{c['title']} {c['content']} {' '.join(c.get('tags', []))}"

        texts = [c["_combined"] for c in self.chunks]

        self.vectorizer = TfidfVectorizer(
            analyzer="char",           # character-level for Chinese text
            ngram_range=(1, 3),        # 1-3 char grams capture words & short phrases
            max_features=3000,
        )
        self.matrix = self.vectorizer.fit_transform(texts)

        self._save()
        logging.info("KnowledgeStore built: %d chunks indexed.", len(self.chunks))

    def _save(self):
        with open(INDEX_PATH, "wb") as f:
            pickle.dump((self.vectorizer, self.matrix), f)
        with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    def _load(self):
        with open(INDEX_PATH, "rb") as f:
            self.vectorizer, self.matrix = pickle.load(f)
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        logging.info("KnowledgeStore loaded: %d chunks from disk.", len(self.chunks))

    def rebuild(self):
        """Force rebuild (call after updating data.py)."""
        for path in [INDEX_PATH, CHUNKS_PATH]:
            if os.path.exists(path):
                os.remove(path)
        self._build()
