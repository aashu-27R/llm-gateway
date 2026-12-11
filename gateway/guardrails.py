"""PII redaction before prompts leave your network, and per-key spend budgets."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(?:\+?1[ -.]?)?\(?\d{3}\)?[ -.]?\d{3}[ -.]?\d{4}(?!\d)")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn(num: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", num)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return len(digits) >= 13 and total % 10 == 0


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts = {"email": 0, "phone": 0, "ssn": 0, "card": 0}

    def sub(kind: str, rx: re.Pattern, s: str, check=None) -> str:
        def repl(m: re.Match) -> str:
            if check and not check(m.group(0)):
                return m.group(0)
            counts[kind] += 1
            return f"[{kind.upper()}]"
        return rx.sub(repl, s)

    text = sub("card", CARD, text, _luhn)  # cards first so phone regex can't eat them
    text = sub("ssn", SSN, text)
    text = sub("email", EMAIL, text)
    text = sub("phone", PHONE, text)
    return text, {k: v for k, v in counts.items() if v}


@dataclass
class BudgetTracker:
    """Daily USD budget per API key. Returns False from `allow` once spent >= limit."""

    limits: dict[str, float] = field(default_factory=dict)
    default_limit: float = float("inf")
    spent: dict[tuple[str, str], float] = field(default_factory=dict)

    @staticmethod
    def _day() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def allow(self, key: str) -> bool:
        return self.spent.get((key, self._day()), 0.0) < self.limits.get(key, self.default_limit)

    def charge(self, key: str, usd: float) -> None:
        k = (key, self._day())
        self.spent[k] = self.spent.get(k, 0.0) + usd

    def remaining(self, key: str) -> float:
        return self.limits.get(key, self.default_limit) - self.spent.get((key, self._day()), 0.0)
