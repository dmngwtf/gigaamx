"""Облачная LLM через OpenRouter — только для быстрых экспериментов эталона на открытых данных.

Продукт облако не использует. Здесь облако ускоряет перебор: те же функции gigaamx.llm (имена, правка
меток) получают объект с методом chat(), как у LocalLLM. Ограничения:
- модели openai/* и anthropic/* запрещены;
- модель дороже MAX_OUT_PRICE за 1M выходных токенов не вызывается;
- приватные записи ($GIGAAMX_BENCH_PRIVATE) сюда не передаются (проверяет вызывающий код эталона);
- ключ берётся из OPENROUTER_API_KEY и никуда не пишется.
Токены и стоимость копятся в .usage и попадают в результаты эталона.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

API = "https://openrouter.ai/api/v1"
BLOCKED = ("openai/", "anthropic/")
MAX_OUT_PRICE = 2.0  # $ за 1M выходных токенов


def _get(path: str) -> dict:
    key = os.environ["OPENROUTER_API_KEY"]
    req = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def balance() -> float:
    d = _get("/credits")["data"]
    return round(float(d["total_credits"]) - float(d["total_usage"]), 4)


def prices(model: str) -> tuple[float, float]:
    """($ за 1M входных, $ за 1M выходных) по каталогу OpenRouter."""
    for m in _get("/models")["data"]:
        if m["id"] == model:
            p = m["pricing"]
            return float(p["prompt"]) * 1e6, float(p["completion"]) * 1e6
    raise ValueError(f"Нет модели {model} в каталоге OpenRouter")


class CloudLLM:
    def __init__(self, model: str):
        if model.startswith(BLOCKED):
            raise ValueError(f"{model}: модели OpenAI и Anthropic через OpenRouter не вызываются")
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("Нет OPENROUTER_API_KEY")
        self.model = model
        self.price_in, self.price_out = prices(model)
        if self.price_out > MAX_OUT_PRICE:
            raise ValueError(f"{model}: ${self.price_out:.2f} за 1M выходных — дороже предела ${MAX_OUT_PRICE}")
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        self._lock = threading.Lock()

    def chat(self, system: str, user: str, max_tokens: int = 1024) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "reasoning": {"enabled": False},  # без рассуждений: ответ сразу, лимит токенов не уходит на них
            "usage": {"include": True},
        }
        data = json.dumps(body).encode()
        for attempt in range(6):
            req = urllib.request.Request(
                f"{API}/chat/completions",
                data=data,
                headers={
                    "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                    "Content-Type": "application/json",
                    "X-Title": "gigaamx-bench",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    out = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(2**attempt)
                    continue
                raise RuntimeError(f"OpenRouter {e.code}: {e.read()[:300]!r}") from e
            except (urllib.error.URLError, TimeoutError):
                if attempt < 5:
                    time.sleep(2**attempt)
                    continue
                raise
        u = out.get("usage") or {}
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            self.usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
            self.usage["cost"] += float(u.get("cost") or 0.0)
        text = (out["choices"][0]["message"].get("content") or "").strip()
        return re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).strip()
