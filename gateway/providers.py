"""Upstream providers behind one interface.

- AnthropicProvider : Anthropic Messages API
- OpenAICompatProvider : anything speaking OpenAI chat completions — OpenAI, vLLM, Ollama,
                         llama.cpp server, Together, Groq (use this for your self-hosted small model)
- MockProvider      : deterministic simulator with configurable latency, failure rate and a
                      difficulty-dependent quality model. Used for benchmarks/tests without keys.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str
    simulated_latency_ms: float | None = None  # set only by MockProvider


class ProviderError(Exception):
    def __init__(self, msg: str, retryable: bool = True):
        super().__init__(msg)
        self.retryable = retryable


def _post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:  # 429/5xx are retryable, other 4xx are not
        raise ProviderError(f"HTTP {e.code}: {e.read()[:200]!r}", retryable=e.code == 429 or e.code >= 500)
    except (urllib.error.URLError, TimeoutError) as e:
        raise ProviderError(f"network: {e}")


class AnthropicProvider:
    def __init__(self, name: str = "anthropic", api_key: str | None = None, timeout: float = 60):
        self.name, self.timeout = name, timeout
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")

    async def complete(self, model: str, messages: list[dict], max_tokens: int, system: str | None = None,
                       **_: object) -> Completion:
        body = {"model": model, "max_tokens": max_tokens, "messages": messages}
        if system:
            body["system"] = system
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        r = await asyncio.to_thread(_post, "https://api.anthropic.com/v1/messages", headers, body, self.timeout)
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        u = r.get("usage", {})
        return Completion(text, u.get("input_tokens", 0), u.get("output_tokens", 0), model, self.name)


class OpenAICompatProvider:
    def __init__(self, name: str, base_url: str, api_key: str | None = None, timeout: float = 60):
        self.name, self.base_url, self.timeout = name, base_url.rstrip("/"), timeout
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "none")

    async def complete(self, model: str, messages: list[dict], max_tokens: int, system: str | None = None,
                       **_: object) -> Completion:
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        headers = {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        r = await asyncio.to_thread(_post, f"{self.base_url}/chat/completions", headers,
                                    {"model": model, "messages": msgs, "max_tokens": max_tokens}, self.timeout)
        u = r.get("usage", {})
        return Completion(r["choices"][0]["message"]["content"] or "", u.get("prompt_tokens", 0),
                          u.get("completion_tokens", 0), model, self.name)


class MockProvider:
    """Simulated provider. `quality_slope` controls how fast accuracy drops with prompt difficulty:
    P(correct) = base_quality - quality_slope * difficulty ** quality_exp. Difficulty is read from the request's
    hidden `_difficulty` field (benchmarks only); real traffic never carries it."""

    def __init__(self, name: str, latency_ms: tuple[float, float] = (300, 80), fail_rate: float = 0.0,
                 base_quality: float = 0.97, quality_slope: float = 0.15, seed: int = 0, ms_per_out_token: float = 0.0,
                 quality_exp: float = 1.0):
        self.name = name
        self.lat_mu, self.lat_sd = latency_ms
        self.fail_rate = fail_rate
        self.base_quality, self.quality_slope, self.quality_exp = base_quality, quality_slope, quality_exp
        self.ms_per_out_token = ms_per_out_token
        self.rng = random.Random(seed)
        self.down = False  # flip to simulate an outage
        self.calls = 0

    def p_correct(self, difficulty: float) -> float:
        return max(0.0, min(1.0, self.base_quality - self.quality_slope * difficulty ** self.quality_exp))

    async def complete(self, model: str, messages: list[dict], max_tokens: int, system: str | None = None,
                       _difficulty: float = 0.3, _sleep: bool = False, **_: object) -> Completion:
        self.calls += 1
        if self.down or self.rng.random() < self.fail_rate:
            raise ProviderError(f"{self.name}: simulated 503")
        prompt = " ".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in messages)
        out_tokens = min(max_tokens, int(60 + 500 * _difficulty * self.rng.random()))
        latency = max(20.0, self.rng.gauss(self.lat_mu, self.lat_sd)) + self.ms_per_out_token * out_tokens
        if _sleep:
            await asyncio.sleep(latency / 1000)
        correct = self.rng.random() < self.p_correct(_difficulty)
        return Completion(text=f"[{model}] {'OK' if correct else 'WRONG'}", input_tokens=math.ceil(len(prompt) / 4),
                          output_tokens=out_tokens, model=model, provider=self.name, simulated_latency_ms=latency)
