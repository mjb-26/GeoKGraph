"""Run QA on condition-specific inputs without modifying RQ4 results."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.cascade_paths import condition_asset_root, prediction_path, rq4_gold
from scripts.utils import REPO_ROOT, ablation_config

RQ4 = (REPO_ROOT.parent / "rq4").resolve()
if not (RQ4 / "scripts" / "run_rq4.py").exists():
    RQ4 = (REPO_ROOT / ".." / "rq4").resolve()


def _run_rq4(domain: str, gold: Path, tag: str, asset_root: Path, output: Path, limit: int = 0) -> None:
    cmd = [
        sys.executable,
        "scripts/run_rq4.py",
        "--domain", domain,
        "--methods", "geokgraph",
        "--gold", str(gold),
        "--tag", tag,
        "--asset-root", str(asset_root),
        "--output", str(output),
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    print(" ", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(RQ4), check=True, env={**dict(**__import__("os").environ), "PYTHONPATH": str(RQ4)})


def _count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.open(encoding="utf-8") if line.strip())


def run_condition(condition: dict, smoke: bool, tag: str) -> None:
    cid = condition["id"]
    if not condition.get("generate"):
        print(f"[{cid}] reuse RQ4 — skip generation")
        return
    gold_dir = rq4_gold()
    asset_root = condition_asset_root(cid)
    domains = condition.get("domains") or ["D1"]
    for domain in domains:
        gold = gold_dir / f"{domain}.jsonl"
        out = prediction_path(domain, cid, tag)
        n_done = _count(out)
        expect = 4 if smoke else 40
        if n_done >= expect:
            print(f"[{cid}/{domain}] already have {n_done} -> {out}")
            continue
        print(f"[{cid}/{domain}] generating ({n_done} done) asset_root={asset_root}")
        _run_rq4(
            domain=domain,
            gold=gold,
            tag=tag,
            asset_root=asset_root,
            output=out,
            limit=4 if smoke else 0,
        )


def real(smoke: bool = False) -> None:
    cfg = ablation_config("cascade")
    tag = "smoke" if smoke else cfg.get("tag", "cascade")
    conditions = cfg["conditions"]
    if smoke:
        conditions = [c for c in conditions if c["id"] == "l2_off"]
    for cond in conditions:
        run_condition(cond, smoke=smoke, tag=tag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["simulate", "real"], default="real")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.mode == "simulate":
        raise SystemExit("Simulation is retired. Use --mode real.")
    real(smoke=args.smoke)


if __name__ == "__main__":
    main()
