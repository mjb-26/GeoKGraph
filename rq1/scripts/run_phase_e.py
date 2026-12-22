#!/usr/bin/env python3
"""Evaluate ABC variants and ontology-guided retrieval."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.activate_domain import activate
from scripts.utils import REPO_ROOT


def _run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=REPO_ROOT)


def run_phase_e(domain: str, skip_zeroshot: bool) -> None:
    domain = domain.upper()
    activate(domain)

    out = REPO_ROOT / "results" / "runs" / domain
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    a = str(out / "abc_channel_a.jsonl")
    b = str(out / "abc_channel_b.jsonl")
    full = out / "abc_full.jsonl"

    print(f"\n===== Phase E  {domain}  → {out} =====", flush=True)

    _run([
        py, "scripts/abc_lexical_only.py",
        "--channel_a", a,
        "--output", str(out / "abc_lexical_only.jsonl"),
    ])
    _run([
        py, "scripts/abc_no_abc.py",
        "--channel_a", a,
        "--channel_b", b,
        "--output", str(out / "abc_no_abc.jsonl"),
    ])
    _run([
        py, "scripts/abc_channel_c.py",
        "--channel_a", a,
        "--channel_b", b,
        "--backend", "rule",
        "--output", str(full),
    ])

    generic_full = REPO_ROOT / "results" / "runs" / "abc_full.jsonl"
    shutil.copy2(full, generic_full)

    _run([
        py, "scripts/retrieval_geokgraph.py",
        "--queries", "data/gold/queries.jsonl",
        "--ontology", "data/processed/ontology.json",
        "--chunks", "data/processed/chunks.jsonl",
        "--embeddings", "data/processed/embeddings.parquet",
        "--output", str(out / "run_geokgraph.jsonl"),
        "--k", "50",
        "--require-reranker",
        "--abc-full", str(full),
    ])

    if not skip_zeroshot:
        try:
            _run([
                py, "scripts/abc_zeroshot_llm.py",
                "--chunks", "data/processed/chunks.jsonl",
                "--ontology", "data/processed/ontology.json",
                "--output", str(out / "abc_zeroshot_llm.jsonl"),
                "--max-chunks", "40",
            ])
        except subprocess.CalledProcessError as e:
            print(f"ZeroShot_LLM failed for {domain} (pilot only): {e}", flush=True)

    print(f"\nPhase E {domain} complete → {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["D1", "D2", "D3", "d1", "d2", "d3"])
    parser.add_argument(
        "--skip-zeroshot",
        action="store_true",
        help="Skip the GLM ZeroShot sample (rate-limited free model).",
    )
    args = parser.parse_args()
    run_phase_e(args.domain, skip_zeroshot=args.skip_zeroshot)


if __name__ == "__main__":
    main()
