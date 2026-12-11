"""HTTP API. Drop-in for existing clients:

  POST /v1/chat/completions   OpenAI-compatible
  POST /v1/messages           Anthropic Messages-compatible (text only; no tool use)
  GET  /stats  /metrics  /recent  /dashboard

Extra request headers:  x-route-tier: small|frontier   (force a tier)
Extra response fields:  "x_gateway": {tier, cache, cost_usd, latency_ms, attempts, route_reason}
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse

from .config import build_from_env
from .core import BudgetExceeded, GatewayRequest
from .providers import ProviderError

app = FastAPI(title="LLM Gateway")
gateway, MODE = build_from_env()


def _key(auth: str | None, xkey: str | None) -> str:
    if xkey:
        return xkey
    if auth and auth.lower().startswith("bearer "):
        return auth[7:]
    return "anonymous"


async def _run(req: GatewayRequest):
    try:
        return await gateway.handle(req)
    except BudgetExceeded as e:
        raise HTTPException(429, str(e))
    except ProviderError as e:
        raise HTTPException(503, str(e))


def _meta(r) -> dict:
    return {"tier": r.tier, "cache": r.cache, "cost_usd": r.cost_usd, "latency_ms": r.latency_ms,
            "attempts": r.attempts, "route_reason": r.route_reason, "mode": MODE}


@app.post("/v1/chat/completions")
async def chat(request: Request, authorization: str | None = Header(None),
               x_route_tier: str | None = Header(None)) -> dict:
    body = await request.json()
    msgs = body.get("messages", [])
    system = "\n".join(m["content"] for m in msgs if m.get("role") == "system") or None
    r = await _run(GatewayRequest(
        messages=[m for m in msgs if m.get("role") != "system"], api_key=_key(authorization, None), system=system,
        max_tokens=body.get("max_tokens", 1024), temperature=body.get("temperature", 0.0), tier_override=x_route_tier))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
        "model": r.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": r.text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": r.input_tokens, "completion_tokens": r.output_tokens,
                  "total_tokens": r.input_tokens + r.output_tokens},
        "x_gateway": _meta(r),
    }


@app.post("/v1/messages")
async def messages(request: Request, x_api_key: str | None = Header(None),
                   x_route_tier: str | None = Header(None)) -> dict:
    body = await request.json()
    if body.get("tools"):
        raise HTTPException(400, "tool use is not proxied by this gateway yet; call the provider directly")
    system = body.get("system")
    if isinstance(system, list):
        system = "\n".join(b.get("text", "") for b in system)
    r = await _run(GatewayRequest(
        messages=body.get("messages", []), api_key=_key(None, x_api_key), system=system,
        max_tokens=body.get("max_tokens", 1024), temperature=body.get("temperature", 0.0), tier_override=x_route_tier))
    return {
        "id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant", "model": r.model,
        "content": [{"type": "text", "text": r.text}], "stop_reason": "end_turn",
        "usage": {"input_tokens": r.input_tokens, "output_tokens": r.output_tokens}, "x_gateway": _meta(r),
    }


@app.get("/stats")
def stats() -> dict:
    return {"mode": MODE, "summary": gateway.telemetry.summary(),
            "cache": gateway.cache.stats() if gateway.cache else None,
            "breakers": {tier: {tid: b.state for tid, b in ch.breakers.items()} for tier, ch in gateway.chains.items()}}


@app.get("/recent")
def recent(n: int = 50) -> list[dict]:
    return gateway.telemetry.recent(n)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return gateway.telemetry.prometheus()


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    return (Path(__file__).parent / "static" / "dashboard.html").read_text()
