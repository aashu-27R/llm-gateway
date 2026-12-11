"""Benchmark the gateway on a simulated workload.

    python -m bench.run_bench            # all experiments → bench/report.md + bench/results.json
    python -m bench.run_bench --n 5000

Everything here runs against MockProvider, whose quality/latency/price profiles are
ASSUMPTIONS (see bench config below and the README). The point is to measure the
gateway's *mechanics* — routing, caching, failover — reproducibly. To get numbers you
can put on a resume about real models, run `bench/live_eval.py` with real keys.

Method (avoids tuning on test data):
  1. Train the router on TRAIN-family prompts.
  2. Pick the threshold on a CALIBRATION split drawn from HELD-OUT prompt families:
     the highest threshold whose hard→small misroute rate is ≤ 2%.
  3. Report everything on a separate TEST workload.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

from bench.prompts import make
from gateway.cache import SemanticCache
from gateway.config import DEMO_PRICES
from gateway.core import Gateway, GatewayRequest
from gateway.providers import MockProvider, ProviderError
from gateway.resilience import FallbackChain, Target
from gateway.router import ComplexityRouter
from gateway.telemetry import pct

HERE = Path(__file__).parent

# ---- simulation assumptions (edit to match your providers) ----
PROFILES = {
    # Small models: near-frontier on easy prompts, collapse on hard ones (cubic drop-off).
    "small-local":  dict(latency_ms=(120, 30),  fail_rate=0.01, base_quality=0.95, quality_slope=0.80, quality_exp=3),
    "small-api":    dict(latency_ms=(250, 60),  fail_rate=0.01, base_quality=0.95, quality_slope=0.75, quality_exp=3),
    "frontier-a":   dict(latency_ms=(900, 250), fail_rate=0.01, base_quality=0.97, quality_slope=0.15),
    "frontier-b":   dict(latency_ms=(1100, 300), fail_rate=0.01, base_quality=0.96, quality_slope=0.18),
}


class VirtualClock:
    """Simulated time: advances by the inter-arrival gap per request, so breaker cooldowns
    behave as they would in production instead of in fast-forward."""

    def __init__(self, rps: float = 10.0):
        self.t, self.gap = 0.0, 1.0 / rps

    def __call__(self) -> float:
        return self.t

    def tick(self) -> None:
        self.t += self.gap


def chains(seed: int, fallback: bool = True, overrides: dict | None = None, clock: VirtualClock | None = None):
    o = overrides or {}
    clock = clock or VirtualClock()
    prov = {k: MockProvider(k, seed=seed + i, **(PROFILES[k] | o.get(k, {}))) for i, k in enumerate(PROFILES)}
    s, f = DEMO_PRICES["small"], DEMO_PRICES["frontier"]
    # Self-hosted isn't free (GPU time); price it like the small API for a fair comparison.
    small = [Target(prov["small-local"], "small-local", *s)] + ([Target(prov["small-api"], "small-api", *s)] if fallback else [])
    front = [Target(prov["frontier-a"], "frontier-a", *f)] + ([Target(prov["frontier-b"], "frontier-b", *f)] if fallback else [])
    kw = dict(retries=1 if fallback else 0, sleep=False, breaker_kwargs={"failure_threshold": 5, "cooldown_s": 5, "clock": clock})
    prov["_clock"] = clock
    return {"small": FallbackChain(small, **kw), "frontier": FallbackChain(front, **kw)}, prov


def paraphrase(p: str, rng: random.Random) -> str:
    ops = [str.lower, str.upper, lambda s: s.rstrip("?.!") + "?", lambda s: s.replace("'", ""),
           lambda s: "  " + s + " ", lambda s: s.replace("What is", "whats")]
    return rng.choice(ops)(p)


def near_miss(p: str, rng: random.Random) -> str | None:
    """Same words, different meaning: must NOT be served from cache."""
    for a, b in [(" was damaged", " was not damaged"), ("three", "3"), ("one sentence", "2 sentences"),
                 ("positive or negative", "positive or not negative")]:
        if a in p:
            return p.replace(a, b)
    return None


CUSTOMERS = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark", "Wayne", "Wonka", "Tyrell", "Cyberdyne",
             "Soylent", "Vandelay", "Pied Piper", "Massive Dynamic", "Gringotts", "Monarch", "Oscorp", "Aperture",
             "Black Mesa", "Nakatomi", "Dunder Mifflin", "Prestige", "Virtucon", "Gekko", "Wernham Hogg"]
REGIONS = ["us-east", "us-west", "eu-central", "ap-south", "sa-east", "ca-central", "me-west", "af-south"]


def workload(n: int, seed: int) -> list[dict]:
    """~30% exact/paraphrased repeats, ~3% adversarial near-duplicates, the rest unique."""
    from gateway.cache import normalize

    rng = random.Random(seed)
    pool = make(n, "heldout", seed) + make(n, "train", seed + 1)
    rng.shuffle(pool)
    out, seen, by_text = [], [], {}

    def add_fresh(item: dict) -> None:
        # Per-customer context makes most traffic unique, as in real multi-tenant workloads.
        prompt = f"{item['prompt']} (account: {rng.choice(CUSTOMERS)}, region {rng.choice(REGIONS)})"
        key = normalize(prompt)
        if key in by_text:                       # identical question already asked → same label
            out.append({**by_text[key], "kind": "repeat"})
            return
        out.append({**item, "prompt": prompt, "kind": "fresh", "qid": f"q{len(out)}"})
        seen.append(out[-1])
        by_text[key] = out[-1]

    for item in pool:
        if len(out) >= n:
            break
        r = rng.random()
        if seen and r < 0.30:      # repeat / paraphrase of earlier traffic
            base = rng.choice(seen)
            out.append({**base, "prompt": paraphrase(base["prompt"], rng), "kind": "repeat"})
            continue
        if seen and r < 0.33:      # adversarial near-duplicate: same words, different question
            base = rng.choice(seen)
            nm = near_miss(base["prompt"], rng)
            if nm:
                out.append({**base, "prompt": nm, "kind": "near_miss", "qid": f"{base['qid']}-nm"})
                continue
        add_fresh(item)
    return out


async def run(gw: Gateway, reqs: list[dict], mode: str, outage: tuple[int, int] | None = None,
              providers: dict | None = None) -> dict:
    from gateway.cache import normalize
    answers: dict[str, bool] = {}   # qid -> correctness of the answer the user got
    qid_of_text: dict[str, str] = {}
    ok = errors = false_hits = 0
    lats, costs = [], 0.0
    tiers = {"small": 0, "frontier": 0}
    cache_hits = 0
    for i, r in enumerate(reqs):
        if providers and "_clock" in providers:
            providers["_clock"].tick()
        if outage and providers:
            providers["frontier-a"].down = outage[0] <= i < outage[1]
            providers["small-local"].down = outage[0] <= i < outage[1]
        override = {"frontier": "frontier", "small": "small"}.get(mode)
        t0 = time.perf_counter()
        try:
            resp = await gw.handle(GatewayRequest(messages=[{"role": "user", "content": r["prompt"]}],
                                                  tier_override=override, extra={"_difficulty": r["difficulty"]}))
        except ProviderError:
            errors += 1
            continue
        lat = resp.latency_ms if resp.cache == "miss" else (time.perf_counter() - t0) * 1000
        lats.append(lat)
        costs += resp.cost_usd
        tiers[resp.tier] += 1
        if resp.cache != "miss":
            cache_hits += 1
            src_qid = qid_of_text.get(normalize(resp.cached_prompt or ""))
            if src_qid != r["qid"]:
                false_hits += 1          # served the answer to a *different* question
                correct = False
            else:
                correct = answers.get(r["qid"], "OK" in resp.text)
        else:
            correct = "OK" in resp.text
            qid_of_text.setdefault(normalize(r["prompt"]), r["qid"])
        answers.setdefault(r["qid"], correct)
        ok += correct
    n = len(reqs)
    served = n - errors
    return {
        "requests": n, "availability": round(served / n, 4), "quality": round(ok / n, 4),
        "cost_usd": round(costs, 4), "cost_per_1k_usd": round(costs / n * 1000, 4),
        "p50_ms": pct(lats, 50), "p95_ms": pct(lats, 95),
        "frontier_share": round(tiers["frontier"] / max(1, served), 4),
        "cache_hit_rate": round(cache_hits / n, 4), "false_cache_hits": false_hits,
    }


def router_report(router: ComplexityRouter, data: list[dict]) -> dict:
    y = [d["hard"] for d in data]
    pred = [router.route(d["prompt"]).tier == "frontier" for d in data]
    hard, easy = sum(y), len(y) - sum(y)
    return {"accuracy": round(sum(p == t for p, t in zip(pred, y)) / len(y), 4),
            "hard_to_small_rate": round(sum(t and not p for p, t in zip(pred, y)) / max(1, hard), 4),
            "easy_to_frontier_rate": round(sum(p and not t for p, t in zip(pred, y)) / max(1, easy), 4)}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    train = make(1500, "train", seed=1)
    calib = make(400, "heldout", seed=10)
    router = ComplexityRouter().fit([d["prompt"] for d in train], [d["hard"] for d in train])
    ps = [router.p_frontier(d["prompt"]) for d in calib]
    chosen = 0.05
    for th in [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]:
        miss = sum(d["hard"] and p < th for d, p in zip(calib, ps)) / max(1, sum(d["hard"] for d in calib))
        if miss <= 0.02:
            chosen = th
            break
    router.threshold = chosen

    reqs = workload(args.n, seed=99)
    test_router = router_report(router, [r for r in reqs if r["kind"] == "fresh"])
    results: dict = {"router_threshold": chosen, "router_on_test": test_router, "n": len(reqs),
                     "workload_mix": {k: sum(r["kind"] == k for r in reqs) for k in ("fresh", "repeat", "near_miss")}}

    exps = {}
    for name, mode, use_cache in [("frontier_only", "frontier", False), ("small_only", "small", False),
                                  ("routed", "routed", False), ("routed_cache", "routed", True)]:
        ch, prov = chains(seed=5)
        gw = Gateway(ch, router, cache=SemanticCache() if use_cache else None, redact=False)
        exps[name] = await run(gw, reqs, mode, providers=prov)
    results["experiments"] = exps

    # Threshold sweep: the cost/quality dial.
    sweep = []
    for th in [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05]:
        router.threshold = th
        ch, prov = chains(seed=5)
        m = await run(Gateway(ch, router, redact=False), reqs, "routed", providers=prov)
        sweep.append({"threshold": th, **{k: m[k] for k in ("quality", "cost_per_1k_usd", "frontier_share")}})
    router.threshold = chosen
    results["threshold_sweep"] = sweep

    # Chaos: primary small + primary frontier providers fully down for 25% of the run.
    outage = (len(reqs) // 4, len(reqs) // 2)
    chaos = {}
    for name, fb in [("no_failover", False), ("with_failover", True)]:
        ch, prov = chains(seed=5, fallback=fb)
        gw = Gateway(ch, router, cache=SemanticCache(), redact=False, escalate_on_tier_failure=fb)
        chaos[name] = await run(gw, reqs, "routed", outage=outage, providers=prov)
    results["chaos"] = {"outage_requests": list(outage), **chaos}

    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    (HERE / "report.md").write_text(render(results))
    print(render(results))


def render(r: dict) -> str:
    e = r["experiments"]
    fo = e["frontier_only"]
    lines = ["# Benchmark report (simulated providers)", "",
             f"Workload: {r['n']} requests — {r['workload_mix']}. Router threshold chosen on calibration split: "
             f"**{r['router_threshold']}**.", "",
             f"Router on test (fresh prompts): accuracy {r['router_on_test']['accuracy']}, hard→small "
             f"{r['router_on_test']['hard_to_small_rate']}, easy→frontier {r['router_on_test']['easy_to_frontier_rate']}.",
             "", "| config | quality | cost / 1k req | vs frontier-only | p50 ms | p95 ms | frontier share | cache hit | false cache hits |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, m in e.items():
        saving = 1 - m["cost_per_1k_usd"] / fo["cost_per_1k_usd"] if fo["cost_per_1k_usd"] else 0
        lines.append(f"| {name} | {m['quality']:.3f} | ${m['cost_per_1k_usd']:.4f} | {saving:+.1%} | {m['p50_ms']} | "
                     f"{m['p95_ms']} | {m['frontier_share']:.2f} | {m['cache_hit_rate']:.2f} | {m['false_cache_hits']} |")
    lines += ["", "## Threshold sweep", "", "| threshold | quality | cost / 1k | frontier share |", "|---|---|---|---|"]
    lines += [f"| {s['threshold']} | {s['quality']:.3f} | ${s['cost_per_1k_usd']:.4f} | {s['frontier_share']:.2f} |"
              for s in r["threshold_sweep"]]
    c = r["chaos"]
    lines += ["", f"## Chaos test — primary providers down for requests {c['outage_requests'][0]}–{c['outage_requests'][1]}",
              "", "| config | availability | quality | p95 ms |", "|---|---|---|---|"]
    lines += [f"| {k} | {c[k]['availability']:.4f} | {c[k]['quality']:.3f} | {c[k]['p95_ms']} |"
              for k in ("no_failover", "with_failover")]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    asyncio.run(main())
