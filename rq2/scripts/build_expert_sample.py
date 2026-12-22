"""Build an equal-cap expert/LLM-evaluation sample for one or all domains."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS, artifact_path, chunks_path
from scripts.utils import data_path, ontology_methods, read_jsonl


def sample_domain(domain: str, n: int, per_method: int, rng: random.Random) -> list[dict]:
    methods = ontology_methods(main_table_only=True)
    by_method: dict[str, list[dict]] = defaultdict(list)
    for key, spec in methods.items():
        path = artifact_path(domain, spec["artifact_file"])
        if not path.exists():
            print(f"  {domain} missing {path.name}")
            continue
        for rec in read_jsonl(path):
            if rec.get("domain") == domain:
                by_method[key].append(rec)

    cap = per_method if per_method else max(1, n // max(1, len(by_method)))
    sample = []
    for method, arts in sorted(by_method.items()):
        take = min(cap, len(arts))
        chosen = rng.sample(arts, take)
        sample.extend(chosen)
        print(f"  {domain} {method}: pool={len(arts)} sampled={take}")
    rng.shuffle(sample)
    return sample[:n] if n else sample


def attach_evidence(sample: list[dict]) -> list[dict]:
    need_by_domain: dict[str, set[str]] = defaultdict(set)
    for rec in sample:
        for cid in rec.get("support_chunks") or []:
            need_by_domain[rec["domain"]].add(cid)
    text = {}
    for domain, needed in need_by_domain.items():
        if not needed:
            continue
        for rec in read_jsonl(chunks_path(domain)):
            if rec["chunk_id"] in needed:
                text[rec["chunk_id"]] = rec["text"]
    out = []
    for rec in sample:
        item = dict(rec)
        item["evidence_text"] = [
            {"chunk_id": cid, "text": text.get(cid, "")[:600]}
            for cid in (rec.get("support_chunks") or [])
        ]
        out.append(item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=[*DOMAIN_IDS, "all"], default="all")
    parser.add_argument("--n", type=int, default=100, help="Max artifacts per domain")
    parser.add_argument("--per-method", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    domains = DOMAIN_IDS if args.domain == "all" else (args.domain,)
    sample = []
    for domain in domains:
        print(domain)
        sample.extend(sample_domain(domain, args.n, args.per_method, rng))
    sample = attach_evidence(sample)

    out_path = Path(args.out) if args.out else data_path(
        "gold", "ontology", f"{'_'.join(domains)}_sample.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for rec in sample:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(sample)} records to {out_path}")


if __name__ == "__main__":
    main()
