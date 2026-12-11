"""Builds a Gateway from environment variables.

Real providers are used when configured; otherwise the gateway starts in DEMO mode
with simulated providers so the dashboard and API work with no keys.

  ANTHROPIC_API_KEY         enables Anthropic targets
  FRONTIER_MODEL            default claude-sonnet-5-5
  SMALL_MODEL               default claude-haiku-5-5   (Anthropic small tier)
  LOCAL_BASE_URL            e.g. http://localhost:8001/v1 (vLLM / Ollama) — becomes the FIRST small-tier target
  LOCAL_MODEL               model name served there, e.g. Qwen/Qwen3-4B-Instruct
  OPENAI_API_KEY            adds OpenAI as a frontier fallback (OPENAI_FALLBACK_MODEL)
  ROUTER_THRESHOLD          default 0.3 (see bench --sweep)
  CACHE_THRESHOLD           default 0.92
  BUDGETS                   e.g. "team-a:5,team-b:20" (USD/day)
  MODELS_FILE               pricing per model (default models.json)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .cache import SemanticCache
from .core import Gateway
from .guardrails import BudgetTracker
from .providers import AnthropicProvider, MockProvider, OpenAICompatProvider
from .resilience import FallbackChain, Target
from .router import ComplexityRouter

ROOT = Path(__file__).resolve().parent.parent

# Clearly illustrative prices for DEMO/benchmark mode only (USD per 1M tokens). The ratio
# (~12x) mirrors a typical small-vs-frontier gap; check real prices before quoting numbers.
DEMO_PRICES = {"small": (0.25, 1.25), "frontier": (3.0, 15.0)}


def _prices(model: str) -> tuple[float, float]:
    path = Path(os.getenv("MODELS_FILE", ROOT / "models.json"))
    if path.exists():
        p = json.loads(path.read_text()).get(model)
        if p:
            return p["input_per_mtok"], p["output_per_mtok"]
    return 0.0, 0.0


def train_default_router(threshold: float) -> ComplexityRouter:
    path = ROOT / "router.pkl"
    if path.exists():
        r = ComplexityRouter.load(path)
        r.threshold = threshold
        return r
    from bench.prompts import make

    data = make(1500, "train", seed=1)
    r = ComplexityRouter(threshold).fit([d["prompt"] for d in data], [d["hard"] for d in data])
    r.save(path)
    return r


def demo_chains() -> dict[str, FallbackChain]:
    small_a = MockProvider("mock-local", latency_ms=(120, 30), fail_rate=0.02, base_quality=0.96, quality_slope=0.75, seed=1)
    small_b = MockProvider("mock-small-api", latency_ms=(250, 60), fail_rate=0.01, base_quality=0.96, quality_slope=0.70, seed=2)
    front_a = MockProvider("mock-frontier", latency_ms=(900, 250), fail_rate=0.02, base_quality=0.97, quality_slope=0.15, seed=3)
    front_b = MockProvider("mock-frontier-b", latency_ms=(1100, 300), fail_rate=0.02, base_quality=0.96, quality_slope=0.18, seed=4)
    s, f = DEMO_PRICES["small"], DEMO_PRICES["frontier"]
    return {
        "small": FallbackChain([Target(small_a, "small-local", 0.0, 0.0), Target(small_b, "small-api", *s)], sleep=False),
        "frontier": FallbackChain([Target(front_a, "frontier-a", *f), Target(front_b, "frontier-b", *f)], sleep=False),
    }


def build_from_env() -> tuple[Gateway, str]:
    small: list[Target] = []
    frontier: list[Target] = []
    if os.getenv("LOCAL_BASE_URL"):
        m = os.getenv("LOCAL_MODEL", "local-model")
        small.append(Target(OpenAICompatProvider("local", os.environ["LOCAL_BASE_URL"]), m, *_prices(m)))
    if os.getenv("ANTHROPIC_API_KEY"):
        a = AnthropicProvider()
        sm, fm = os.getenv("SMALL_MODEL", "claude-haiku-5-5"), os.getenv("FRONTIER_MODEL", "claude-sonnet-5-5")
        small.append(Target(a, sm, *_prices(sm)))
        frontier.append(Target(a, fm, *_prices(fm)))
    if os.getenv("OPENAI_API_KEY"):
        om = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-5")
        frontier.append(Target(OpenAICompatProvider("openai", "https://api.openai.com/v1"), om, *_prices(om)))

    if small and frontier:
        chains, mode = {"small": FallbackChain(small), "frontier": FallbackChain(frontier)}, "live"
    else:
        chains, mode = demo_chains(), "demo"

    budgets = BudgetTracker()
    for pair in filter(None, os.getenv("BUDGETS", "").split(",")):
        k, v = pair.split(":")
        budgets.limits[k.strip()] = float(v)
    gw = Gateway(chains, train_default_router(float(os.getenv("ROUTER_THRESHOLD", "0.3"))),
                 cache=SemanticCache(threshold=float(os.getenv("CACHE_THRESHOLD", "0.92"))), budgets=budgets)
    return gw, mode
