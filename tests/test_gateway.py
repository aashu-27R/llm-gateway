import asyncio
import os

import pytest

for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LOCAL_BASE_URL"):
    os.environ.pop(k, None)

from bench.prompts import make
from gateway.cache import SemanticCache
from gateway.core import BudgetExceeded, Gateway, GatewayRequest
from gateway.guardrails import BudgetTracker, redact_pii
from gateway.providers import MockProvider, ProviderError
from gateway.resilience import CircuitBreaker, FallbackChain, Target
from gateway.router import ComplexityRouter

run = asyncio.run


@pytest.fixture(scope="module")
def router():
    d = make(800, "train", seed=1)
    return ComplexityRouter(0.35).fit([x["prompt"] for x in d], [x["hard"] for x in d])


def mk(name, **kw):
    return MockProvider(name, latency_ms=(10, 1), **kw)


def gateway(router, small=None, frontier=None, **kw):
    small = small or [Target(mk("s1"), "s1", 0.25, 1.25)]
    frontier = frontier or [Target(mk("f1"), "f1", 3.0, 15.0)]
    return Gateway({"small": FallbackChain(small, sleep=False), "frontier": FallbackChain(frontier, sleep=False)},
                   router, **kw)


def ask(gw, text, **kw):
    return run(gw.handle(GatewayRequest(messages=[{"role": "user", "content": text}], **kw)))


# ---------------------------------------------------------------- routing
def test_routes_easy_to_small_and_hard_to_frontier(router):
    gw = gateway(router)
    assert ask(gw, "Translate to Spanish: 'Your account has been credited.'").tier == "small"
    hard = ("Design a fault-tolerant architecture for a data pipeline that handles 50k requests/s across two "
            "regions. Explain trade-offs and give a failure-mode analysis.")
    assert ask(gw, hard).tier == "frontier"


def test_client_can_force_a_tier(router):
    assert ask(gateway(router), "What day comes after Tuesday?", tier_override="frontier").tier == "frontier"


def test_router_generalizes_to_heldout_prompt_families(router):
    data = make(300, "heldout", seed=77)
    misroute_hard = sum(d["hard"] and router.route(d["prompt"]).tier == "small" for d in data)
    assert misroute_hard / sum(d["hard"] for d in data) <= 0.05


# ---------------------------------------------------------------- cache
def test_exact_and_paraphrase_hits_cost_nothing(router):
    gw = gateway(router, cache=SemanticCache())
    first = ask(gw, "What is the capital of France?")
    again = ask(gw, "whats the capital of france")
    assert first.cache == "miss" and first.cost_usd > 0
    assert again.cache == "exact" and again.cost_usd == 0


def test_filler_words_hit_semantic_cache():
    c = SemanticCache()
    c.put("small", "List three synonyms for fast", {"text": "quick"})
    hit, how = c.get("small", "please list three synonyms for fast")
    assert hit and how.startswith("semantic")


@pytest.mark.parametrize("a,b", [
    ("Summarize: the box was damaged", "Summarize: the box was not damaged"),
    ("List the top 3 risks for invoices", "List the top 5 risks for invoices"),
    ("Design an architecture for invoices with failover", "Design an architecture for signups with failover"),
])
def test_cache_never_serves_a_different_question(a, b):
    c = SemanticCache()
    c.put("small", a, {"text": "x"})
    assert c.get("small", b)[0] is None


def test_cache_ttl_and_lru_bounds():
    c = SemanticCache(ttl_s=10, max_entries=2)
    c.put("small", "alpha question one", {"t": 1}, now=100)
    assert c.get("small", "alpha question one", now=105)[0]
    assert c.get("small", "alpha question one", now=200)[0] is None   # expired
    for i in range(3):
        c.put("small", f"question number {'abc'[i]} here", {"t": i})
    assert c.stats()["entries"] == 2


def test_sampled_requests_are_not_cached(router):
    gw = gateway(router, cache=SemanticCache())
    ask(gw, "What is the capital of France?", temperature=0.7)
    assert ask(gw, "What is the capital of France?", temperature=0.7).cache == "miss"


# ---------------------------------------------------------------- resilience
def test_circuit_breaker_transitions():
    t = [0.0]
    b = CircuitBreaker(failure_threshold=2, cooldown_s=10, clock=lambda: t[0])
    b.failure(); assert b.state == "closed"
    b.failure(); assert b.state == "open" and not b.allow()
    t[0] = 11; assert b.allow() and b.state == "half_open"
    b.failure(); assert b.state == "open"            # half-open failure re-opens immediately
    t[0] = 30; b.allow(); b.success(); assert b.state == "closed"


def test_fallback_to_secondary_provider(router):
    down = mk("primary"); down.down = True
    gw = gateway(router, small=[Target(down, "p", 0.25, 1.25), Target(mk("backup"), "b", 0.25, 1.25)])
    r = ask(gw, "What day comes after Tuesday?")
    assert r.provider == "backup" and any(not a["ok"] for a in r.attempts)


def test_small_tier_outage_escalates_to_frontier(router):
    down = mk("s"); down.down = True
    r = ask(gateway(router, small=[Target(down, "s", 0.25, 1.25)]), "What day comes after Tuesday?")
    assert r.tier == "frontier"


def test_total_outage_raises_and_is_recorded(router):
    s, f = mk("s"), mk("f"); s.down = f.down = True
    gw = gateway(router, small=[Target(s, "s")], frontier=[Target(f, "f")])
    with pytest.raises(ProviderError):
        ask(gw, "What day comes after Tuesday?")
    assert gw.telemetry.summary()["errors"] == 1


# ---------------------------------------------------------------- guardrails
def test_pii_redaction_with_luhn_check():
    text = "Mail jane@x.io, call 415-555-0134, card 4111 1111 1111 1111, ssn 123-45-6789, order 1234 5678 9012 3456"
    out, counts = redact_pii(text)
    assert counts == {"email": 1, "phone": 1, "ssn": 1, "card": 1}
    assert "1234 5678 9012 3456" in out  # fails Luhn → not a card, left alone


def test_pii_is_redacted_before_reaching_provider(router):
    seen = {}

    class Spy(MockProvider):
        async def complete(self, model, messages, max_tokens, system=None, **kw):
            seen["text"] = messages[0]["content"]
            return await super().complete(model, messages, max_tokens, system, **kw)

    gw = gateway(router, small=[Target(Spy("spy", latency_ms=(1, 0)), "s")])
    ask(gw, "Is this spam? reply to bob@corp.com")
    assert "bob@corp.com" not in seen["text"] and "[EMAIL]" in seen["text"]


def test_budget_enforced_per_key(router):
    gw = gateway(router, budgets=BudgetTracker(limits={"team-a": 1e-9}))
    ask(gw, "What day comes after Tuesday?", api_key="team-a")
    with pytest.raises(BudgetExceeded):
        ask(gw, "What day comes after Tuesday?", api_key="team-a")
    assert ask(gw, "What day comes after Tuesday?", api_key="team-b").text


# ---------------------------------------------------------------- HTTP API
def test_openai_and_anthropic_compatible_endpoints():
    from fastapi.testclient import TestClient
    from gateway.app import app

    c = TestClient(app)
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "What is 2+2?"}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"]
    assert "tier" in r.json()["x_gateway"]
    m = c.post("/v1/messages", json={"model": "any", "max_tokens": 50,
                                     "messages": [{"role": "user", "content": "Rewrite politely: send it"}]})
    assert m.status_code == 200 and m.json()["content"][0]["type"] == "text"
    assert c.post("/v1/messages", json={"messages": [], "tools": [{"name": "x"}]}).status_code == 400
    assert "llm_gateway_requests_total" in c.get("/metrics").text
    assert c.get("/dashboard").status_code == 200
