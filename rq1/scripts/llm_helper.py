"""Send model requests with retries and bounded concurrency."""
from __future__ import annotations

import json
import os
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.getenv("LLM_API_KEY", "")

MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-v3.2")
FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "minimax/minimax-m3:free")
FREE_MODEL_CANDIDATES = [
    MODEL,
    FALLBACK_MODEL,
    "z-ai/glm-5.2:free",
]


def chat(prompt: str, system: str | None = None, max_tokens: int = 512,
         temperature: float = 0.0, retries: int = 4, timeout: int = 90,
         model: str | None = None) -> str:
    """Single chat completion with retries. Returns the assistant text."""
    if not API_KEY:
        raise RuntimeError("LLM_API_KEY not set")
    use_model = model or MODEL
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({
        "model": use_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()

    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                f"{BASE_URL}/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
            return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            last_err = e
            err_body = e.read().decode("utf-8", "replace") if hasattr(e, "read") else ""
            retry_after = e.headers.get("Retry-After") if e.headers else None
            wait = None
            if retry_after:
                try:
                    wait = float(retry_after)
                except ValueError:
                    wait = None
            if e.code in (429, 500, 502, 503, 504):
                sleep_s = wait if wait is not None else (2 ** attempt)
                sleep_s = min(max(sleep_s, 1.0), 5.0)
                print(f"LLM HTTP {e.code} on {use_model} (attempt {attempt+1}/{retries}); sleep {sleep_s:.0f}s")
                if e.code == 429 and attempt >= 1:
                    raise RuntimeError(f"LLM HTTP 429 on {use_model}: {err_body[:200]}") from e
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"LLM HTTP {e.code}: {err_body[:400]}") from e
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"LLM call failed after {retries} retries: {last_err}")


def pick_working_free_model() -> str:
    """Probe preferred, fallback, then other :free models. One retry each."""
    seen = []
    for m in FREE_MODEL_CANDIDATES:
        if not m or m in seen:
            continue
        seen.append(m)
        try:
            chat("Reply with the single word OK", max_tokens=8, retries=1, timeout=30, model=m)
            print(f"Using model: {m}")
            return m
        except Exception as e:
            print(f"Skip {m}: {e}")
    raise RuntimeError(f"No free LLM available. Tried: {seen}")


def pick_available_model(preferred: str | None = None, fallback: str | None = None) -> str:
    """Probe preferred model; if it stays 429, use fallback."""
    preferred = preferred or MODEL
    fallback = fallback or FALLBACK_MODEL
    try:
        chat("Reply with the single word OK", max_tokens=8, retries=1, timeout=20, model=preferred)
        print(f"Using preferred model: {preferred}")
        return preferred
    except Exception as e:
        print(f"Preferred model {preferred} unavailable ({e}). Trying fallback {fallback}")
        chat("Reply with the single word OK", max_tokens=8, retries=1, timeout=20, model=fallback)
        print(f"Using fallback model: {fallback}")
        return fallback


def map_concurrent(fn, items, workers: int = 12, desc: str = ""):
    """Map fn over items concurrently, preserving order of completion.
    Yields (index, result). Exceptions are returned as (index, exception)."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                yield i, fut.result()
            except Exception as e:  # noqa: BLE001
                yield i, e
