"""Resume domain runs and evaluate LLM-assessed acceptance."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS, artifact_path
from scripts.run_phase5_domain import _load_key
from scripts.utils import REPO_ROOT

LOG = REPO_ROOT / "results" / "manifest" / "campaign_log.md"
METHODS = {
    "llm": "ontology_llm_only.jsonl",
    "grounded": "ontology_corpus_grounded_no_constraints.jsonl",
    "full": "ontology_geokgraph_full.jsonl",
    "autoschemakg": "ontology_autoschemakg.jsonl",
    "ontogen": "ontology_ontogen.jsonl",
}
MAX_TRIES = 3


def log(msg: str) -> None:
    line = f"- {datetime.now().strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def domain_missing(domain: str) -> list[str]:
    return [key for key, name in METHODS.items() if not artifact_path(domain, name).exists()]


def live_phase5(domain: str) -> bool:
    try:
        out = subprocess.check_output(["ps", "-ef"], text=True)
    except Exception:
        return False
    needle = f"run_phase5_domain.py --domain {domain}"
    return any(needle in row and "python" in row for row in out.splitlines())


def run_methods(domain: str, methods: list[str]) -> bool:
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    cmd = [
        sys.executable,
        "scripts/run_phase5_domain.py",
        "--domain",
        domain,
        "--methods",
        *methods,
    ]
    log(f"launch {domain} methods={methods}")
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    return proc.returncode == 0


def ensure_domain(domain: str) -> bool:
    missing = domain_missing(domain)
    if not missing:
        log(f"{domain} already complete")
        return True
    if live_phase5(domain):
        log(f"{domain} live runner present; waiting for files {missing}")
        deadline = time.time() + 6 * 3600
        while time.time() < deadline:
            if not domain_missing(domain):
                log(f"{domain} completed by live runner")
                return True
            if not live_phase5(domain):
                log(f"{domain} live runner exited; missing {domain_missing(domain)}")
                break
            time.sleep(60)
    for attempt in range(1, MAX_TRIES + 1):
        missing = domain_missing(domain)
        if not missing:
            return True
        log(f"{domain} retry {attempt}/{MAX_TRIES} for {missing}")
        if run_methods(domain, missing) and not domain_missing(domain):
            log(f"{domain} complete after retry {attempt}")
            return True
    log(f"{domain} SKIP after {MAX_TRIES} retries; still missing {domain_missing(domain)}")
    return False


def run_eval() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    steps = [
        [sys.executable, "scripts/merge_domain_artifacts.py"],
        [sys.executable, "scripts/build_expert_sample.py", "--domain", "all", "--n", "100", "--per-method", "20"],
        [
            sys.executable,
            "scripts/llm_annotate_acceptance.py",
            "--sample",
            str(REPO_ROOT / "data" / "gold" / "ontology" / "D1_D2_D3_sample.jsonl"),
            "--merge",
        ],
        [
            sys.executable,
            "scripts/eval_ontology.py",
            "--artifacts",
            str(REPO_ROOT / "results" / "runs"),
            "--output",
            "results/runs/ontology_metrics.csv",
            "--per-domain-output",
            "results/runs/per_domain_ontology.csv",
        ],
        [sys.executable, "scripts/describe_contrasts.py", "--run"],
        [sys.executable, "scripts/render_tables.py"],
        [sys.executable, "scripts/freeze_snapshot.py"],
    ]
    for cmd in steps:
        log("eval step: " + " ".join(cmd[1:]))
        ok = False
        for attempt in range(1, MAX_TRIES + 1):
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
            if proc.returncode == 0:
                ok = True
                break
            log(f"  failed attempt {attempt}/{MAX_TRIES}")
        if not ok:
            log(f"SKIP eval step after {MAX_TRIES} tries: {cmd[1]}")


def write_status_json() -> None:
    status = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "domains": {
            domain: {
                "missing": domain_missing(domain),
                "complete": not domain_missing(domain),
                "live": live_phase5(domain),
            }
            for domain in DOMAIN_IDS
        },
    }
    path = REPO_ROOT / "results" / "manifest" / "campaign_status.json"
    path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    _load_key()
    log("Starting ontology evaluation")
    write_status_json()
    d3_ok = ensure_domain("D3")
    write_status_json()
    d2_ok = ensure_domain("D2")
    write_status_json()
    if d3_ok and d2_ok and not domain_missing("D1"):
        log("all three domains have five files; starting Phase 6–7")
        run_eval()
        log("campaign script finished Phase 6–7 attempts")
    else:
        log(f"not scoring yet; missing D1={domain_missing('D1')} D2={domain_missing('D2')} D3={domain_missing('D3')}")
    write_status_json()


if __name__ == "__main__":
    main()
