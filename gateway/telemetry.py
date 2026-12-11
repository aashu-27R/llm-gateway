"""Per-request telemetry: cost, tokens, latency, cache, routing and fallback outcomes."""

from __future__ import annotations

import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field


@dataclass
class RequestRecord:
    ts: float
    api_key: str
    tier: str
    target: str | None
    cache: str          # miss | exact | semantic:0.97
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    fallback_used: bool
    error: str | None = None
    p_frontier: float | None = None
    pii_redacted: dict = field(default_factory=dict)


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 2)


class Telemetry:
    def __init__(self, keep: int = 50_000):
        self.records: list[RequestRecord] = []
        self.keep = keep

    def add(self, r: RequestRecord) -> None:
        self.records.append(r)
        if len(self.records) > self.keep:
            del self.records[: len(self.records) - self.keep]

    def summary(self, since: float = 0.0) -> dict:
        rs = [r for r in self.records if r.ts >= since]
        if not rs:
            return {"requests": 0}
        ok = [r for r in rs if r.error is None]
        lat = [r.latency_ms for r in ok]
        return {
            "requests": len(rs),
            "errors": len(rs) - len(ok),
            "availability": round(len(ok) / len(rs), 4),
            "total_cost_usd": round(sum(r.cost_usd for r in rs), 4),
            "avg_cost_per_request_usd": round(sum(r.cost_usd for r in rs) / len(rs), 6),
            "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99),
                           "mean": round(statistics.mean(lat), 2) if lat else 0},
            "tier_mix": dict(Counter(r.tier for r in rs)),
            "targets": dict(Counter(r.target for r in ok)),
            "cache_hit_rate": round(sum(r.cache != "miss" for r in rs) / len(rs), 4),
            "fallback_rate": round(sum(r.fallback_used for r in rs) / len(rs), 4),
            "pii_redactions": sum(sum(r.pii_redacted.values()) for r in rs),
        }

    def prometheus(self) -> str:
        s = self.summary()
        if not s["requests"]:
            return "# no requests yet\n"
        lines = [
            f"llm_gateway_requests_total {s['requests']}",
            f"llm_gateway_errors_total {s['errors']}",
            f"llm_gateway_cost_usd_total {s['total_cost_usd']}",
            f"llm_gateway_cache_hit_ratio {s['cache_hit_rate']}",
            f"llm_gateway_fallback_ratio {s['fallback_rate']}",
        ]
        lines += [f'llm_gateway_latency_ms{{quantile="{q}"}} {v}' for q, v in
                  [("0.5", s["latency_ms"]["p50"]), ("0.95", s["latency_ms"]["p95"]), ("0.99", s["latency_ms"]["p99"])]]
        lines += [f'llm_gateway_tier_requests_total{{tier="{k}"}} {v}' for k, v in s["tier_mix"].items()]
        return "\n".join(lines) + "\n"

    def recent(self, n: int = 50) -> list[dict]:
        return [asdict(r) for r in self.records[-n:]][::-1]


def now() -> float:
    return time.time()
