"""Synthetic prompt corpus with difficulty labels.

Templates are split into TRAIN and HELD-OUT families so router accuracy is reported
on prompt *styles the router never saw*, not just new fills of familiar templates.
Replace this with a sample of your real traffic labeled by which model tier was
actually needed (e.g. via LLM-as-judge on both outputs) for a production router.
"""

from __future__ import annotations

import random

TOPICS = ["invoices", "user signups", "checkout latency", "a kubernetes deployment", "a SQL query",
          "customer churn", "an email thread", "a REST API", "a Python script", "inventory levels",
          "a product launch", "support tickets", "a React component", "a data pipeline", "an outage"]
LANGS = ["Spanish", "French", "German", "Hindi", "Japanese"]

EASY_TRAIN = [
    "Classify the sentiment of this review as positive or negative: '{s}'",
    "Translate to {lang}: '{s}'",
    "Extract the email address from: 'Contact jane.doe@example.com about {t}.'",
    "Summarize in one sentence: {s}",
    "What is the capital of France?",
    "Fix the spelling in: 'teh quick borwn fox'",
    "Give me a title for a blog post about {t}.",
    "Is this message spam? '{s}'",
    "Convert '{s}' to title case.",
    "List three synonyms for 'fast'.",
]
HARD_TRAIN = [
    "Design a fault-tolerant architecture for {t} that handles 50k requests/s across two regions. "
    "Explain trade-offs between consistency and availability, and give a failure-mode analysis.",
    "Here is a stack trace from {t}. Find the root cause, explain why it happens, and write a fix with tests:\n"
    "Traceback: KeyError 'id' in handlers.py line 88 after a deploy that changed the serializer.",
    "Write a Python function that merges overlapping intervals in O(n log n), prove its correctness, "
    "and analyze edge cases.",
    "Step by step, derive the expected number of coin flips to see two heads in a row, then generalize to k heads.",
    "Compare three approaches to rate limiting {t} (token bucket, sliding window, leaky bucket). "
    "Recommend one with a justification and pseudocode.",
    "Refactor this legacy module for {t} into a clean architecture with dependency injection, "
    "and describe a migration plan that avoids downtime.",
    "Given these quarterly numbers for {t}, build a forecasting approach, justify the model choice, "
    "and list the assumptions that could break it.",
    "Debug why this distributed job over {t} produces duplicate rows under retries, and propose an "
    "idempotency design.",
]
EASY_HELDOUT = [
    "Reply with just yes or no: is {t} a noun phrase?",
    "Rewrite this more politely: '{s}'",
    "What day comes after Tuesday?",
    "Turn this into a bullet list: {s}",
]
HARD_HELDOUT = [
    "Our {t} has p99 latency regressions after scaling from 3 to 12 pods. Form hypotheses, rank them, "
    "and outline experiments to confirm each one.",
    "Prove that any comparison sort needs Omega(n log n) comparisons in the worst case, then explain "
    "how radix sort avoids the bound.",
    "Plan a zero-downtime Postgres major-version upgrade for {t} with logical replication; cover rollback.",
    "Review this threat model for {t} and identify the three highest-risk gaps with mitigations.",
]
SENTENCES = ["The delivery was late and the box was damaged.", "Great service, will buy again!",
             "Meeting moved to 3pm, please update the invite.", "Your account has been credited.",
             "Click here to claim your free prize now", "The new dashboard loads much faster."]


def _fill(tpl: str, rng: random.Random) -> str:
    return tpl.format(s=rng.choice(SENTENCES), t=rng.choice(TOPICS), lang=rng.choice(LANGS))


def make(n: int, split: str, seed: int, hard_frac: float = 0.35) -> list[dict]:
    """Return [{"prompt", "hard": bool, "difficulty": float}]. split = 'train' | 'heldout'."""
    rng = random.Random(seed)
    easy, hard = (EASY_TRAIN, HARD_TRAIN) if split == "train" else (EASY_HELDOUT, HARD_HELDOUT)
    out = []
    for _ in range(n):
        is_hard = rng.random() < hard_frac
        tpl = rng.choice(hard if is_hard else easy)
        diff = rng.uniform(0.6, 1.0) if is_hard else rng.uniform(0.0, 0.3)
        out.append({"prompt": _fill(tpl, rng), "hard": is_hard, "difficulty": round(diff, 3)})
    return out
