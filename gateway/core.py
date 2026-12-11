"""The request pipeline:

  budget check → PII redaction → route (small | frontier) → cache lookup
    → fallback chain for the tier (retries + circuit breakers)
    → if the whole small tier is down, escalate to the frontier tier
    → cost accounting → cache store → telemetry
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .cache import SemanticCache
from .guardrails import BudgetTracker, redact_pii
from .providers import ProviderError
from .resilience import FallbackChain
from .router import ComplexityRouter
from .telemetry import RequestRecord, Telemetry


class BudgetExceeded(Exception):
    pass


@dataclass
class GatewayRequest:
    messages: list[dict]
    api_key: str = "anonymous"
    system: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.0
    tier_override: str | None = None
    extra: dict = field(default_factory=dict)  # passed to providers (e.g. mock difficulty in benches)


@dataclass
class GatewayResponse:
    text: str
    model: str
    provider: str
    tier: str
    cache: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    attempts: list[dict]
    route_reason: str
    cached_prompt: str | None = None


def _text_of(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts += [b.get("text", "") for b in c if isinstance(b, dict)]
    return "\n".join(parts)


class Gateway:
    def __init__(self, chains: dict[str, FallbackChain], router: ComplexityRouter,
                 cache: SemanticCache | None = None, budgets: BudgetTracker | None = None,
                 telemetry: Telemetry | None = None, redact: bool = True, escalate_on_tier_failure: bool = True):
        self.chains, self.router, self.cache = chains, router, cache
        self.budgets = budgets or BudgetTracker()
        self.telemetry = telemetry or Telemetry()
        self.redact, self.escalate = redact, escalate_on_tier_failure

    async def handle(self, req: GatewayRequest) -> GatewayResponse:
        t0 = time.perf_counter()
        if not self.budgets.allow(req.api_key):
            raise BudgetExceeded(f"daily budget exhausted for key {req.api_key}")

        pii: dict[str, int] = {}
        messages = req.messages
        if self.redact:
            messages = []
            for m in req.messages:
                if isinstance(m.get("content"), str):
                    clean, counts = redact_pii(m["content"])
                    for k, v in counts.items():
                        pii[k] = pii.get(k, 0) + v
                    messages.append({**m, "content": clean})
                else:
                    messages.append(m)
        text = _text_of(messages)
        decision = self.router.route(text, req.tier_override)
        tier = decision.tier

        use_cache = self.cache is not None and req.temperature == 0
        if use_cache:
            hit, how = self.cache.get(tier, text)
            if hit:
                lat = (time.perf_counter() - t0) * 1000
                self._record(req, tier, hit["target"], how, lat, 0, 0, 0.0, False, None, decision.p_frontier, pii)
                return GatewayResponse(hit["text"], hit["model"], hit["provider"], tier, how, 0, 0, 0.0, lat,
                                       [], decision.reason, cached_prompt=hit.get("_cached_prompt"))

        attempts_all: list[dict] = []
        tiers = [tier] + (["frontier"] if self.escalate and tier == "small" else [])
        for i, tr in enumerate(tiers):
            try:
                c, target, attempts = await self.chains[tr].complete(
                    messages=messages, system=req.system, max_tokens=req.max_tokens, **req.extra)
                attempts_all += [a.__dict__ for a in attempts]
                break
            except ProviderError as e:
                attempts_all.append({"target": f"tier:{tr}", "ok": False, "error": str(e)})
                if i == len(tiers) - 1:
                    lat = (time.perf_counter() - t0) * 1000
                    self._record(req, tier, None, "miss", lat, 0, 0, 0.0, True, str(e), decision.p_frontier, pii)
                    raise
        served_tier = tr
        cost = target.cost(c)
        self.budgets.charge(req.api_key, cost)
        lat = c.simulated_latency_ms if c.simulated_latency_ms is not None else (time.perf_counter() - t0) * 1000
        fallback = len([a for a in attempts_all if not a["ok"]]) > 0
        if use_cache:
            self.cache.put(tier, text, {"text": c.text, "model": c.model, "provider": c.provider, "target": target.id})
        self._record(req, served_tier, target.id, "miss", lat, c.input_tokens, c.output_tokens, cost, fallback,
                     None, decision.p_frontier, pii)
        return GatewayResponse(c.text, c.model, c.provider, served_tier, "miss", c.input_tokens, c.output_tokens,
                               round(cost, 8), round(lat, 2), attempts_all, decision.reason)

    def _record(self, req, tier, target, cache, lat, tin, tout, cost, fb, err, p, pii) -> None:
        self.telemetry.add(RequestRecord(time.time(), req.api_key, tier, target, cache, round(lat, 2), tin, tout,
                                         round(cost, 8), fb, err, p, pii))
