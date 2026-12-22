"""Send model requests with retries and bounded concurrency."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.utils import REPO_ROOT, global_config

_ENV_LOADED = False


def load_paper_env() -> None:
    """Load the Cu-Au .env without overriding an already-set LLM_API_KEY."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    env_path = REPO_ROOT / "global-cu-au-deposits" / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:
        _load_env_manual(env_path)
    if not os.getenv("LLM_API_KEY") and os.getenv("OPENROUTER_API_KEY"):
        os.environ["LLM_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    if not os.getenv("LLM_BASE_URL"):
        os.environ["LLM_BASE_URL"] = os.getenv("LLM_API_BASE", "https://openrouter.ai/api/v1")
    if not os.getenv("LLM_MODEL"):
        os.environ["LLM_MODEL"] = global_config()["llm"]["backbone"]
    _ENV_LOADED = True


def _load_env_manual(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def _settings() -> tuple[str, str, str]:
    load_paper_env()
    base = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL") or global_config()["llm"]["backbone"]
    return base, key, model


def chat(
    prompt: str,
    system: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    retries: int = 4,
    timeout: int = 180,
) -> str:
    """Single chat completion with retries. Returns the assistant text."""
    base, api_key, model = _settings()
    if not api_key:
        raise RuntimeError("LLM_API_KEY / OPENROUTER_API_KEY is not set")
    cfg = global_config()["llm"]
    if max_tokens is None:
        max_tokens = int(cfg.get("max_output_tokens", 600))
    if temperature is None:
        temperature = float(cfg.get("temperature", 0.0))

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    ).encode()

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
            return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            last_err = e
            err_body = e.read().decode("utf-8", "replace") if hasattr(e, "read") else ""
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"LLM HTTP {e.code}: {err_body[:400]}") from e
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"LLM call failed after {retries} retries: {last_err}")


def map_concurrent(fn, items, workers: int = 4):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                yield i, fut.result()
            except Exception as e:  # noqa: BLE001
                yield i, e
