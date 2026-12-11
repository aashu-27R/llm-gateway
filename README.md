# LLM Gateway — cost-aware routing, semantic cache, failover

An OpenAI- and Anthropic-compatible gateway that sits between your apps and LLM providers.
Per request it decides whether a **small model** can answer or the **frontier model** is
needed, serves repeats from a **cache**, fails over across providers with **circuit
breakers**, redacts **PII**, enforces **per-team budgets**, and records cost, latency
and routing for every call.

Point any existing client at it by changing the base URL. The companion
**incident-copilot** project uses it via `LLM_BASE_URL=http://localhost:8080`.

```mermaid
flowchart LR
    C[Client / agent] --> B{Budget}
    B --> P[PII redaction] --> R{Router<br/>p(needs frontier)}
    R --> K[(Cache<br/>exact + fuzzy)]
    K -- hit --> C
    K -- miss --> S[Small tier<br/>self-hosted vLLM → small API]
    K -- miss --> F[Frontier tier<br/>primary → secondary]
    S -- whole tier down --> F
    S & F --> T[Telemetry: cost · tokens · p95 · fallbacks] --> C
```

## Components

| File | What it does |
|---|---|
| `gateway/router.py` | Logistic regression over word + char TF-IDF and structural features (length, reasoning verbs, code markers) → P(needs frontier). The threshold is the cost/quality dial. Header `x-route-tier` overrides. |
| `gateway/cache.py` | Exact match on normalized text, then a fuzzy match that only tolerates filler-word differences ("please", "can you"). A guard refuses hits when prompts differ by negations, numbers or entities, because "box was damaged" vs "box was **not** damaged" look 98% similar to an embedding. TTL + LRU; only `temperature=0` requests are cached. |
| `gateway/resilience.py` | Per-target circuit breaker (closed → open → half-open), retry with exponential backoff + jitter, ordered fallback chains. If the whole small tier is down, requests escalate to frontier. |
| `gateway/guardrails.py` | Email / phone / SSN / card redaction (Luhn-checked, so order numbers aren't mangled) before prompts leave your network; per-API-key daily USD budgets → HTTP 429. |
| `gateway/providers.py` | Anthropic Messages, any OpenAI-compatible server (vLLM, Ollama, OpenAI), and a seeded simulator for benchmarks. |
| `gateway/telemetry.py` | Per-request records; p50/p95/p99, cost, tier mix, cache and fallback rates; Prometheus `/metrics`. |
| `gateway/app.py` | `POST /v1/chat/completions`, `POST /v1/messages`, `GET /stats`, `/recent`, `/metrics`, `/dashboard`. |
| `bench/` | Reproducible benchmark (`run_bench.py`) and a real-model evaluation with LLM-as-judge (`live_eval.py`). |

## Quickstart

```bash
pip install -r requirements.txt
pytest -q                                   # 18 tests
python -m bench.run_bench                   # → bench/report.md
uvicorn gateway.app:app --port 8080         # demo mode (simulated providers) if no keys are set
open http://localhost:8080/dashboard

curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Translate to French: good morning"}]}'

# Real providers:
export ANTHROPIC_API_KEY=...                # both tiers on Anthropic
export LOCAL_BASE_URL=http://localhost:8001/v1 LOCAL_MODEL=<model>   # optional self-hosted small tier
cp models.example.json models.json          # fill in real prices for cost accounting
docker compose up                           # gateway + vLLM (GPU)
```

## Benchmark results (simulated providers, 2,000 requests)

Workload: 65% unique prompts, 35% repeats/paraphrases, plus adversarial near-duplicates
that must **not** hit the cache. Router trained on one set of prompt families; threshold
chosen on a calibration split; results reported on a separate test workload.

| Config | Quality | Cost vs frontier-only | p50 | p95 | False cache hits |
|---|---|---|---|---|---|
| Frontier only | 0.915 | — | 904 ms | 1,312 ms | — |
| Small only | 0.798 | −91% | 121 ms | 169 ms | — |
| **Routed** | **0.912** | **−40%** | 143 ms | 1,165 ms | — |
| **Routed + cache** | **0.904** | **−59%** | 110 ms | 1,096 ms | **0** |

**Failover chaos test** (primary small *and* primary frontier providers fully down for 25% of the run):
availability **80.1% → 100%** with fallback chains + tier escalation.

**Threshold sweep** (the cost/quality dial): 0.9 → quality 0.859 at $0.91/1k requests;
0.5 → 0.912 at $1.41/1k. Below 0.5 the router already sends every hard prompt to frontier.

### What these numbers do and don't mean

- Provider quality, latency and prices are **simulation assumptions** (see `PROFILES` and
  `DEMO_PRICES`): small models near-frontier on easy prompts and collapsing on hard ones;
  ~12× price gap. They measure the gateway's mechanics (routing, caching, failover)
  reproducibly. **They are not claims about specific models.**
- Router accuracy is perfect on the test workload because test prompts come from the same
  held-out families used for calibration. On truly unseen families the default 0.5 threshold
  misrouted ~half of hard prompts until recalibrated — the reason the calibration step exists.
  Real traffic will be messier: label it with `bench/live_eval.py` and retrain.
- To get numbers you can quote about real models, run `python -m bench.live_eval --n 100`
  with real keys. It records each prompt's small vs frontier answers, has the frontier model
  judge whether the small answer was acceptable, and reports real cost and acceptability.

## Design decisions worth discussing in interviews

- **Why a classifier router instead of "ask the small model if it's confident"?** Routing has
  to cost far less than the call it saves. The linear model scores a prompt in ~1.8 ms on CPU
  (measured); a self-assessment call adds a full model round trip (hundreds of ms).
- **Why so strict a cache?** A wrong cached answer is worse than a miss. The first version
  used plain cosine similarity at 0.92 and the benchmark caught it serving answers to
  different questions; the guard brought false hits to 0 while keeping the hit rate equal
  to the real repeat rate.
- **Why price the self-hosted model?** GPU time isn't free. Pricing it at $0 inflated the
  measured savings by 2–4 points (routed: 43.6% → 40.1%; routed + cache: 61.1% → 58.8%).
- **Known limitations:** tool-use requests are rejected by `/v1/messages` (not proxied yet);
  no streaming; budgets and cache are in-process (use Redis for multiple replicas).
