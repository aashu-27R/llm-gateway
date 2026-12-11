"""Circuit breakers + retry with backoff + ordered fallback chains."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field

from .providers import Completion, ProviderError


@dataclass
class CircuitBreaker:
    """closed → (N consecutive failures) → open → (cooldown) → half-open → 1 success → closed."""

    failure_threshold: int = 5
    cooldown_s: float = 30.0
    state: str = "closed"
    failures: int = 0
    opened_at: float = 0.0
    clock: callable = field(default=time.monotonic, repr=False)

    def allow(self) -> bool:
        if self.state == "open" and self.clock() - self.opened_at >= self.cooldown_s:
            self.state = "half_open"
        return self.state != "open"

    def success(self) -> None:
        self.state, self.failures = "closed", 0

    def failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            self.state, self.opened_at = "open", self.clock()


@dataclass
class Target:
    provider: object  # anything with async complete(...)
    model: str
    price_in: float = 0.0   # USD per 1M input tokens
    price_out: float = 0.0  # USD per 1M output tokens

    @property
    def id(self) -> str:
        return f"{self.provider.name}/{self.model}"

    def cost(self, c: Completion) -> float:
        return c.input_tokens / 1e6 * self.price_in + c.output_tokens / 1e6 * self.price_out


@dataclass
class Attempt:
    target: str
    ok: bool
    error: str | None = None


class FallbackChain:
    def __init__(self, targets: list[Target], retries: int = 1, base_backoff_s: float = 0.2,
                 breaker_kwargs: dict | None = None, sleep: bool = True):
        self.targets = targets
        self.retries, self.base_backoff_s, self.sleep = retries, base_backoff_s, sleep
        self.breakers = {t.id: CircuitBreaker(**(breaker_kwargs or {})) for t in targets}

    async def complete(self, **req) -> tuple[Completion, Target, list[Attempt]]:
        attempts: list[Attempt] = []
        for t in self.targets:
            br = self.breakers[t.id]
            if not br.allow():
                attempts.append(Attempt(t.id, False, "circuit open"))
                continue
            for i in range(self.retries + 1):
                try:
                    c = await t.provider.complete(model=t.model, **req)
                    br.success()
                    attempts.append(Attempt(t.id, True))
                    return c, t, attempts
                except ProviderError as e:
                    br.failure()
                    attempts.append(Attempt(t.id, False, str(e)))
                    if not e.retryable or not br.allow():
                        break
                    if self.sleep and i < self.retries:
                        await asyncio.sleep(self.base_backoff_s * 2**i * (0.5 + random.random()))
        raise ProviderError(f"all targets failed: {[a.error for a in attempts]}", retryable=False)
