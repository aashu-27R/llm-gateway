"""Two-level response cache.

1. Exact cache  : SHA-256 of (model tier, normalized messages) → O(1) hit.
2. Semantic cache: hashed char-n-gram embeddings, cosine similarity ≥ threshold → hit.
   Catches paraphrases like "whats the capital of france" vs "What is the capital of France?".

Entries expire after `ttl_s` and the cache is LRU-bounded. Only deterministic requests
(temperature == 0) are cached by default — caching sampled output changes semantics.
Swap `embed()` for a real embedding model (and a vector index such as pgvector/FAISS)
in production; the interface stays the same.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")
_CONTRACTIONS = {"whats": "what is", "what's": "what is", "hows": "how is", "can't": "cannot",
                 "don't": "do not", "isn't": "is not", "it's": "it is"}
_vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**14, alternate_sign=False, norm="l2")


def normalize(text: str) -> str:
    """Lowercase, expand common contractions, drop punctuation, collapse whitespace."""
    words = [_CONTRACTIONS.get(w, w) for w in text.lower().split()]
    return _WS.sub(" ", _PUNCT.sub(" ", " ".join(words))).strip()


FILLER = {"please", "pls", "kindly", "can", "could", "would", "you", "me", "i", "want", "need", "to", "the", "a",
          "an", "just", "quickly", "hey", "hi", "hello", "thanks", "thank", "tell", "give", "help", "so", "um"}


def meaning_guard(a: str, b: str) -> bool:
    """Character-n-gram similarity can't tell "not damaged" from "damaged", "top 3" from "top 5",
    or "architecture for invoices" from "architecture for signups". So a semantic hit is only
    allowed when every differing token is filler ("please", "can you", "the"...). Anything else
    must be an exact (normalized) match."""
    diff = set(normalize(a).split()) ^ set(normalize(b).split())
    return diff <= FILLER


def content(text: str) -> str:
    """Normalized text with filler words removed — what the embedding sees."""
    return " ".join(w for w in normalize(text).split() if w not in FILLER)


def embed(text: str) -> np.ndarray:
    return _vec.transform([content(text)]).toarray()[0].astype(np.float32)


@dataclass
class Entry:
    key: str
    tier: str
    vector: np.ndarray
    text: str
    value: dict
    created: float


class _TierIndex:
    """Append-only matrix of vectors for one tier; deleted rows are masked, compacted when sparse."""

    def __init__(self, dim: int):
        self.mat = np.zeros((64, dim), dtype=np.float32)
        self.keys: list[str | None] = []
        self.row: dict[str, int] = {}

    def add(self, key: str, v: np.ndarray) -> None:
        if key in self.row:
            self.mat[self.row[key]] = v
            return
        if len(self.keys) == len(self.mat):
            self.mat = np.vstack([self.mat, np.zeros_like(self.mat)])
        self.row[key] = len(self.keys)
        self.mat[len(self.keys)] = v
        self.keys.append(key)

    def remove(self, key: str) -> None:
        i = self.row.pop(key, None)
        if i is not None:
            self.keys[i] = None
            self.mat[i] = 0.0
        if len(self.keys) > 256 and len(self.row) < len(self.keys) // 2:  # compact
            live = [(k, self.mat[i]) for i, k in enumerate(self.keys) if k is not None]
            self.__init__(self.mat.shape[1])
            for k, v in live:
                self.add(k, v)

    def best(self, q: np.ndarray) -> tuple[str | None, float]:
        n = len(self.keys)
        if not self.row:
            return None, 0.0
        sims = self.mat[:n] @ q
        i = int(np.argmax(sims))
        return self.keys[i], float(sims[i])


class SemanticCache:
    def __init__(self, threshold: float = 0.92, ttl_s: float = 3600, max_entries: int = 10_000):
        self.threshold, self.ttl_s, self.max_entries = threshold, ttl_s, max_entries
        self._exact: OrderedDict[str, Entry] = OrderedDict()
        self._index: dict[str, _TierIndex] = {}
        self.hits_exact = self.hits_semantic = self.misses = self.guard_rejections = 0

    @staticmethod
    def key(tier: str, text: str) -> str:
        return hashlib.sha256(f"{tier}\x00{normalize(text)}".encode()).hexdigest()

    def _expired(self, e: Entry, now: float) -> bool:
        return now - e.created > self.ttl_s

    def _drop(self, k: str) -> None:
        e = self._exact.pop(k, None)
        if e:
            self._index[e.tier].remove(k)

    def get(self, tier: str, text: str, now: float | None = None) -> tuple[dict | None, str]:
        now = now or time.time()
        k = self.key(tier, text)
        e = self._exact.get(k)
        if e and self._expired(e, now):
            self._drop(k)
            e = None
        if e:
            self._exact.move_to_end(k)
            self.hits_exact += 1
            return e.value | {"_cached_prompt": e.text}, "exact"
        idx = self._index.get(tier)
        if idx:
            bk, sim = idx.best(embed(text))
            cand = self._exact.get(bk) if bk else None
            if cand and self._expired(cand, now):
                self._drop(bk)
            elif cand and sim >= self.threshold:
                if meaning_guard(text, cand.text):
                    self._exact.move_to_end(bk)
                    self.hits_semantic += 1
                    return cand.value | {"_cached_prompt": cand.text}, f"semantic:{sim:.3f}"
                self.guard_rejections += 1
        self.misses += 1
        return None, "miss"

    def put(self, tier: str, text: str, value: dict, now: float | None = None) -> None:
        k = self.key(tier, text)
        v = embed(text)
        self._exact[k] = Entry(k, tier, v, text, value, now or time.time())
        self._exact.move_to_end(k)
        self._index.setdefault(tier, _TierIndex(v.shape[0])).add(k, v)
        while len(self._exact) > self.max_entries:
            self._drop(next(iter(self._exact)))

    def stats(self) -> dict:
        total = self.hits_exact + self.hits_semantic + self.misses
        return {"entries": len(self._exact), "hits_exact": self.hits_exact, "hits_semantic": self.hits_semantic,
                "misses": self.misses, "guard_rejections": self.guard_rejections,
                "hit_rate": round((self.hits_exact + self.hits_semantic) / total, 4) if total else 0}
