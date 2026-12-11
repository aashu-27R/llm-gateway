"""Complexity router: decides per request whether the small or frontier tier should answer.

A TF-IDF (word + char n-gram) + structural-feature logistic regression predicts
P(needs frontier). Requests above `threshold` go to the frontier tier. The threshold
is the cost/quality dial — `bench/run_bench.py --sweep` plots the trade-off.

Clients can override per request with the `x-route-tier: small|frontier` header.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

REASONING = re.compile(r"\b(why|prove|derive|design|architect|trade-?offs?|debug|root cause|step by step|"
                       r"analy[sz]e|compare|plan|justify|hypothes[ie]s|migration|threat model)\b", re.I)
CODE = re.compile(r"(traceback|def |class |```|\bO\(|sql|stack trace|function)", re.I)


def _structural(texts: list[str]) -> csr_matrix:
    rows = []
    for t in texts:
        words = len(t.split())
        rows.append([
            min(words, 400) / 400,
            len(REASONING.findall(t)) / 5,
            1.0 if CODE.search(t) else 0.0,
            t.count("\n") / 10,
            t.count(",") / 10,
        ])
    return csr_matrix(np.array(rows))


@dataclass
class RouteDecision:
    tier: str
    p_frontier: float
    reason: str


class ComplexityRouter:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.text = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        self.clf = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced")
        self.fitted = False

    def _features(self, texts: list[str], fit: bool = False):
        x = self.text.fit_transform(texts) if fit else self.text.transform(texts)
        return hstack([x, _structural(texts) * 3.0]).tocsr()

    def fit(self, texts: list[str], hard: list[bool]) -> "ComplexityRouter":
        self.clf.fit(self._features(texts, fit=True), np.array(hard, dtype=int))
        self.fitted = True
        return self

    def p_frontier(self, text: str) -> float:
        return float(self.clf.predict_proba(self._features([text]))[0, 1])

    def route(self, text: str, override: str | None = None) -> RouteDecision:
        if override in ("small", "frontier"):
            return RouteDecision(override, 1.0 if override == "frontier" else 0.0, "client override")
        if not self.fitted:
            return RouteDecision("frontier", 1.0, "router not trained; defaulting to frontier")
        p = self.p_frontier(text)
        return RouteDecision("frontier" if p >= self.threshold else "small", round(p, 4),
                             f"p_frontier={p:.2f} vs threshold {self.threshold}")

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> "ComplexityRouter":
        return pickle.loads(Path(path).read_bytes())
