"""Measure routing on REAL models (needs ANTHROPIC_API_KEY, optionally LOCAL_BASE_URL).

For each prompt: get the small-tier answer and the frontier answer, then ask the frontier
model (as judge) whether the small answer is acceptable. This tells you, per prompt, whether
the frontier was actually needed — the ground truth the router should predict. It also
gives you real token counts and latencies.

    python -m bench.live_eval --n 60 --out bench/live_results.jsonl

Use the output to (1) report real quality/cost numbers and (2) retrain the router on
labels from your own traffic: `python -m bench.live_eval --retrain bench/live_results.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from bench.prompts import make
from gateway.cache import normalize
from gateway.config import build_from_env
from gateway.router import ComplexityRouter

JUDGE = ("You are grading an answer. Given a QUESTION, a REFERENCE answer from a strong model and a "
         "CANDIDATE answer, reply with ONLY JSON {\"acceptable\": true|false, \"reason\": str}. "
         "The candidate is acceptable if a user would be as well served by it as by the reference.")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="bench/live_results.jsonl")
    ap.add_argument("--retrain", default=None)
    a = ap.parse_args()

    if a.retrain:
        rows = [json.loads(l) for l in open(a.retrain)]
        r = ComplexityRouter(0.5).fit([x["prompt"] for x in rows], [not x["small_acceptable"] for x in rows])
        r.save("router.pkl")
        print(f"router retrained on {len(rows)} live-labeled prompts → router.pkl")
        return

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("set ANTHROPIC_API_KEY (and optionally LOCAL_BASE_URL for a self-hosted small model)")
    gw, mode = build_from_env()
    assert mode == "live"
    prompts = make(a.n // 2, "heldout", 123) + make(a.n - a.n // 2, "train", 321)
    with open(a.out, "w") as f:
        for p in prompts:
            msgs = [{"role": "user", "content": p["prompt"]}]
            out = {"prompt": p["prompt"], "template_hard": p["hard"]}
            for tier in ("small", "frontier"):
                t0 = time.perf_counter()
                c, target, _ = await gw.chains[tier].complete(messages=msgs, system=None, max_tokens=800)
                out[tier] = {"text": c.text, "target": target.id, "in": c.input_tokens, "out": c.output_tokens,
                             "cost": target.cost(c), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
            judge_prompt = (f"QUESTION:\n{p['prompt']}\n\nREFERENCE:\n{out['frontier']['text']}\n\n"
                            f"CANDIDATE:\n{out['small']['text']}")
            j, _, _ = await gw.chains["frontier"].complete(messages=[{"role": "user", "content": judge_prompt}],
                                                           system=JUDGE, max_tokens=200)
            try:
                verdict = json.loads(j.text[j.text.index("{"): j.text.rindex("}") + 1])
            except ValueError:
                verdict = {"acceptable": False, "reason": "unparseable judge output"}
            out["small_acceptable"] = bool(verdict.get("acceptable"))
            out["router_p_frontier"] = gw.router.p_frontier(p["prompt"])
            out["key"] = normalize(p["prompt"])
            f.write(json.dumps(out) + "\n")
            print(f"{'OK ' if out['small_acceptable'] else 'NEED'} p={out['router_p_frontier']:.2f} {p['prompt'][:70]}")

    rows = [json.loads(l) for l in open(a.out)]
    need = [not r["small_acceptable"] for r in rows]
    routed_front = [r["router_p_frontier"] >= gw.router.threshold for r in rows]
    quality_routed = sum((r["small_acceptable"] or rf) for r, rf in zip(rows, routed_front)) / len(rows)
    cost_front = sum(r["frontier"]["cost"] for r in rows)
    cost_routed = sum(r["frontier"]["cost"] if rf else r["small"]["cost"] for r, rf in zip(rows, routed_front))
    print(json.dumps({
        "n": len(rows), "frontier_needed_rate": round(sum(need) / len(rows), 3),
        "small_only_acceptable_rate": round(1 - sum(need) / len(rows), 3),
        "routed_acceptable_rate": round(quality_routed, 3),
        "cost_frontier_only": round(cost_front, 4), "cost_routed": round(cost_routed, 4),
        "note": "costs are 0 unless models.json has prices",
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
