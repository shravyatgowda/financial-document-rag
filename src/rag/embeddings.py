"""Local TF-IDF embeddings (no network or API key needed).

Swap `TfidfEmbedder` for a neural encoder (e.g. sentence-transformers) by
implementing the same `fit` / `encode` interface.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbedder:
    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def fit(self, texts):
        self.vec.fit(texts)
        return self

    def encode(self, texts):
        return self.vec.transform(texts).toarray().astype(np.float32)
