"""Phase 2 gate: domain-aware runners resolve D1–D3 paths; no Cu-Au-only prompts."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts.domain_paths import (
    DOMAIN_IDS,
    abc_path,
    chunks_path,
    concept_embeddings_path,
    documents_path,
    embeddings_path,
    prompt_name,
    seed_json,
)
from scripts.utils import REPO_ROOT

EXPECTED_PROMPTS = {
    "D1": "petroleum",
    "D2": "Cu-Au",
    "D3": "tectonics",
}


def run(cmd: list[str]) -> str:
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": "."},
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def main() -> int:
    errors: list[str] = []
    for domain in DOMAIN_IDS:
        for path in (
            chunks_path(domain),
            documents_path(domain),
            embeddings_path(domain),
            concept_embeddings_path(domain),
            abc_path(domain),
            seed_json(domain),
        ):
            if not path.exists():
                errors.append(f"missing {path}")
        name = prompt_name(domain)
        if EXPECTED_PROMPTS[domain].lower() not in name.lower() and EXPECTED_PROMPTS[domain] not in name:
            errors.append(f"{domain} prompt {name!r} missing {EXPECTED_PROMPTS[domain]!r}")

        llm_out = run(
            [sys.executable, "scripts/ontology_expand_llm_real.py", "--domain", domain, "--dry-run"]
        )
        if f"prompt='{prompt_name(domain)}'" not in llm_out.replace('"', "'") and prompt_name(domain) not in llm_out:
            errors.append(f"LLM-only dry-run missing prompt for {domain}: {llm_out}")
        if domain == "D1" and "Cu-Au" in llm_out:
            errors.append("LLM-only D1 dry-run still mentions Cu-Au")

        g_out = run(
            [
                sys.executable,
                "scripts/ontology_expand_grounded_real.py",
                "--domain",
                domain,
                "--dry-run",
            ]
        )
        if "chunks=" not in g_out or "exists=True" not in g_out:
            errors.append(f"grounded dry-run failed for {domain}: {g_out}")
        if domain == "D1" and "Cu-Au" in g_out:
            errors.append("grounded D1 dry-run still mentions Cu-Au")

        askg = run(
            [sys.executable, "scripts/run_autoschemakg.py", "--domain", domain, "--dry-run"]
        )
        if "metadata" not in askg and "Wrote" not in askg:
            errors.append(f"AutoSchemaKG dry-run failed for {domain}: {askg}")

        ont = run(
            [sys.executable, "scripts/run_ontogen.py", "--domain", domain, "--dry-run"]
        )
        if "EN docs" not in ont:
            errors.append(f"OntoGen dry-run failed for {domain}: {ont}")

        print(f"{domain} LLM-only:\n{llm_out}")
        print(f"{domain} grounded:\n{g_out}")
        print(f"{domain} AutoSchemaKG:\n{askg}")
        print(f"{domain} OntoGen:\n{ont}")

    leftover = []
    for rel in (
        "scripts/ontology_expand_llm_real.py",
        "scripts/ontology_expand_grounded_real.py",
        "scripts/llm_annotate_acceptance.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if 'default="D2"' in text or "default='D2'" in text:
            leftover.append(f"{rel} still defaults --domain to D2")
        if "specializing in Cu-Au mineral deposits" in text:
            leftover.append(f"{rel} still has a hardcoded Cu-Au system prompt")
    errors.extend(leftover)

    if errors:
        print("PHASE 2 FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("PHASE 2 PASS: --domain runners resolve D1–D3; prompts are domain-specific")
    return 0


if __name__ == "__main__":
    sys.exit(main())
