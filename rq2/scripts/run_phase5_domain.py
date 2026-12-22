"""Run ontology expansion for one domain."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS, artifact_path
from scripts.utils import REPO_ROOT


def _load_key() -> None:
    if not os.environ.get("LLM_API_KEY"):
        env_path = REPO_ROOT.parent / "rq1" / ".env"
        if not env_path.is_file():
            raise SystemExit("LLM_API_KEY is not set and rq1/.env was not found")
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("LLM_API_KEY="):
                os.environ["LLM_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if os.environ.get("LLM_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["LLM_API_KEY"]


def run(cmd: list[str], venv: Path | None = None) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    python = str(venv / "bin" / "python") if venv else sys.executable
    print("+", python, *cmd[1:])
    subprocess.run([python, *cmd[1:]], cwd=REPO_ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=DOMAIN_IDS)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["llm", "grounded", "full", "autoschemakg", "ontogen"],
    )
    args = parser.parse_args()
    _load_key()
    domain = args.domain
    venv = REPO_ROOT / ".venv-baselines"
    if not venv.exists():
        venv = None

    if "llm" in args.methods:
        run([sys.executable, "scripts/ontology_expand_llm_real.py", "--domain", domain])
    if "grounded" in args.methods:
        run(
            [
                sys.executable,
                "scripts/ontology_expand_grounded_real.py",
                "--domain",
                domain,
                "--constraints",
                "false",
            ]
        )
    if "full" in args.methods:
        run([sys.executable, "scripts/ontology_expand_geokgraph.py", "--domain", domain])
    if "autoschemakg" in args.methods:
        run([sys.executable, "scripts/run_autoschemakg.py", "--domain", domain], venv=venv)
        run(
            [
                sys.executable,
                "scripts/convert_baselines.py",
                "--domain",
                domain,
                "--method",
                "autoschemakg",
            ],
            venv=venv,
        )
    if "ontogen" in args.methods:
        run([sys.executable, "scripts/run_ontogen.py", "--domain", domain], venv=venv)
        run(
            [
                sys.executable,
                "scripts/convert_baselines.py",
                "--domain",
                domain,
                "--method",
                "ontogen",
            ],
            venv=venv,
        )

    wanted = {
        "llm": "ontology_llm_only.jsonl",
        "grounded": "ontology_corpus_grounded_no_constraints.jsonl",
        "full": "ontology_geokgraph_full.jsonl",
        "autoschemakg": "ontology_autoschemakg.jsonl",
        "ontogen": "ontology_ontogen.jsonl",
    }
    missing = [
        wanted[name]
        for name in args.methods
        if name in wanted and not artifact_path(domain, wanted[name]).exists()
    ]
    if missing:
        raise SystemExit(f"{domain} still missing {missing}")
    print(f"PHASE 5 {domain} wrote requested methods: {args.methods}")


if __name__ == "__main__":
    main()
