"""Run instance extraction variants for one domain."""
from __future__ import annotations

import argparse
import hashlib
import json

from scripts import llm_helper
from scripts.domain_paths import (
    chunks_path,
    domain_result_dir,
    extract_path,
    raw_path,
    require_domain,
)
from scripts.llm_extract_core import MODES, extract_chunk
from scripts.ontology_shard import ShardAssigner
from scripts.schema_validate import SchemaValidator


def load_chunks(path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def stratified_pilot(chunks: list[dict], n: int, seed: int = 42) -> list[dict]:
    import random
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = {}
    for ch in chunks:
        key = (ch.get("language", "?"), bool(ch.get("figure_derived")))
        strata.setdefault(key, []).append(ch)
    total = len(chunks)
    pilot = []
    for _, group in sorted(strata.items()):
        rng.shuffle(group)
        k = max(1, round(n * len(group) / total))
        pilot.extend(group[:k])
    rng.shuffle(pilot)
    return pilot[:n]


def knob_hash(domain: str, mode: str, top_m: int) -> str:
    payload = json.dumps(
        {"domain": domain, "mode": mode, "top_m": top_m}, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def run_mode(domain: str, mode: str, chunks: list[dict], validator: SchemaValidator,
             shards: dict[str, dict], workers: int, top_m: int) -> None:
    kh = knob_hash(domain, mode, top_m)
    cache = raw_path(domain, mode)
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("knob_hash") and rec["knob_hash"] != kh:
                continue
            done[rec["chunk_id"]] = rec
    todo = [c for c in chunks if c["chunk_id"] not in done]
    print(f"[{domain}/{mode}] {len(done)} cached, {len(todo)} to run")

    def work(chunk):
        chunk = dict(chunk)
        chunk["domain"] = domain
        rec = extract_chunk(chunk, mode, validator, shard=shards.get(chunk["chunk_id"]))
        rec["knob_hash"] = kh
        rec["top_m"] = top_m
        return rec

    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "a", encoding="utf-8") as f:
            n_err = 0
            for i, res in llm_helper.map_concurrent(work, todo, workers=workers,
                                                    desc=f"{domain}/{mode}"):
                if isinstance(res, Exception):
                    n_err += 1
                    print(f"[{domain}/{mode}] ERROR {todo[i]['chunk_id']}: {res}")
                    continue
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                done[res["chunk_id"]] = res
            if n_err:
                print(f"[{domain}/{mode}] {n_err} errors (re-run to retry)")

    out_path = extract_path(domain, mode)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            rec = done.get(c["chunk_id"])
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{domain}/{mode}] wrote {sum(1 for _ in open(out_path, encoding='utf-8'))} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run RQ3 extraction ablations (real).")
    ap.add_argument("--domain", required=True, help="D1|D2|D3")
    ap.add_argument("--pilot", type=int, default=None,
                    help="Stratified pilot size (default: all chunks)")
    ap.add_argument("--modes", default="all", help="Comma list or 'all'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-m", type=int, default=20, help="Shard size (types per chunk)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Resolve paths and print shard occupancy; no LLM calls")
    args = ap.parse_args()

    domain = require_domain(args.domain)
    modes = list(MODES) if args.modes == "all" else args.modes.split(",")
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"unknown mode {m}; choose from {list(MODES)}")

    chunks = load_chunks(chunks_path(domain))
    if args.pilot:
        chunks = stratified_pilot(chunks, args.pilot, args.seed)
    print(f"{domain} chunks this run: {len(chunks)} from {chunks_path(domain)}")
    print(f"results -> {domain_result_dir(domain)}")

    validator = SchemaValidator(domain=domain)
    print(f"schema: {len(validator.type_vocab)} types, {len(validator.patterns)} patterns")

    shards = {}
    needs_shards = any(MODES[m]["use_sharding"] for m in modes)
    if needs_shards or args.dry_run:
        print(f"Assigning shards (top-m={args.top_m}) ...")
        assigner = ShardAssigner(domain, top_m=args.top_m)
        shards = {c["chunk_id"]: assigner.shard_for(c["chunk_id"]) for c in chunks}
        mean_p = sum(len(s["relation_patterns"]) for s in shards.values()) / max(1, len(shards))
        occupancy = mean_p / max(1, len(validator.patterns))
        print(f"Shard stats: mean {mean_p:.1f} patterns/chunk "
              f"({occupancy:.0%} of {len(validator.patterns)})")

    if args.dry_run:
        from scripts.domain_paths import prompt_name
        print(f"dry-run domain={domain} prompt='{prompt_name(domain)}' "
              f"chunks={len(chunks)} exists=True")
        return

    for mode in modes:
        run_mode(domain, mode, chunks, validator, shards, args.workers, args.top_m)


if __name__ == "__main__":
    main()
