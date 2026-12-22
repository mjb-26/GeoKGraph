"""Phase 2 gate: --domain runners resolve D1–D3; no Cu-Au-only prompts."""
from __future__ import annotations

import subprocess
import sys

from scripts.domain_paths import DOMAIN_IDS, chunks_path, prompt_name, schema_relations_path
from scripts.llm_extract_core import system_prompt
from scripts.utils import REPO_ROOT

EXPECTED = {"D1": "petroleum", "D2": "Cu-Au", "D3": "tectonics"}


def run(cmd: list[str]) -> str:
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        env={**{k: v for k, v in __import__("os").environ.items()}, "PYTHONPATH": "."},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def main() -> int:
    errors: list[str] = []
    for domain in DOMAIN_IDS:
        if not chunks_path(domain).exists():
            errors.append(f"missing {chunks_path(domain)}")
        if not schema_relations_path(domain).exists():
            errors.append(f"missing {schema_relations_path(domain)}")
        name = prompt_name(domain)
        if EXPECTED[domain].lower() not in name.lower() and EXPECTED[domain] not in name:
            errors.append(f"{domain} prompt {name!r} missing {EXPECTED[domain]!r}")
        sys_p = system_prompt(domain)
        if EXPECTED[domain].lower() not in sys_p.lower() and EXPECTED[domain] not in sys_p:
            errors.append(f"{domain} system prompt missing {EXPECTED[domain]!r}")
        if domain != "D2" and "Cu-Au" in sys_p:
            errors.append(f"{domain} system prompt still mentions Cu-Au: {sys_p}")

    out = run([
        sys.executable, "scripts/run_ablations.py",
        "--domain", "D1", "--pilot", "10", "--dry-run", "--top-m", "20",
    ])
    if "chunks_D1.jsonl" not in out and "D1 chunks" not in out:
        errors.append(f"D1 dry-run did not resolve D1 chunks: {out}")
    if "schema_relations_D1" not in out and "patterns" not in out:
        errors.append(f"D1 dry-run missing schema info: {out}")
    if "Cu-Au" in out:
        errors.append(f"D1 dry-run still mentions Cu-Au: {out}")
    if "prompt='petroleum" not in out and "petroleum" not in out.lower():
        errors.append(f"D1 dry-run missing petroleum prompt: {out}")

    print(out)
    if errors:
        print("PHASE 2 FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("PHASE 2 PASS: domain-aware runners, no Cu-Au leak on D1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
