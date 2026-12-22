"""Calibrated L3 graph noise from the RQ3 unconstrained error profile."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scripts.cascade_paths import condition_dir, link_clean_files, rq4_processed
from scripts.utils import global_config, read_jsonl, write_jsonl

ILLEGAL_RELATIONS = (
    "locatedIn", "affects", "is a", "relatedTo", "associated_with", "controls",
)


def _profile_note() -> str:
    return (
        "Calibrated intervention. RQ3 unconstrained artifacts cover 400 chunks/"
        "domain, not the full QA graph. Illegal triples are hard-rejected before "
        "insertion in GeoKGraph (SVR_post=0); this bundle undoes that filter."
    )


def corrupt_triples(domain: str, triples: list[dict], rng: random.Random) -> tuple[list[dict], dict]:
    cfg = global_config().get("l3", {})
    type_p = float(cfg.get("type_misassign_rate", 0.35))
    rev_p = float(cfg.get("reverse_rate", 0.10))
    ill_p = float(cfg.get("illegal_relation_rate", 0.20))
    prov_p = float(cfg.get("provenance_drop_rate", 0.40))
    surface_frac = 1.0 if domain == "D1" else float(cfg.get("d2_surface_corrupt_frac", 0.15))

    labels = [t.get("head") or t.get("tail") or "" for t in triples]
    labels = [x for x in labels if x]
    n_type = n_rev = n_ill = n_prov = n_surface = 0
    out = []
    for i, rec in enumerate(triples):
        t = dict(rec)
        surface_change = rng.random() < surface_frac
        if surface_change:
            n_surface += 1
            if labels and rng.random() < type_p:
                t["head"] = rng.choice(labels)
                n_type += 1
            if rng.random() < rev_p:
                t["head"], t["tail"] = t.get("tail"), t.get("head")
                t["head_id"], t["tail_id"] = t.get("tail_id"), t.get("head_id")
                n_rev += 1
            if rng.random() < ill_p:
                t["relation"] = rng.choice(ILLEGAL_RELATIONS)
                n_ill += 1
        if rng.random() < prov_p:
            t["provenance_chunks"] = []
            n_prov += 1
        t["surface"] = f"{t.get('head')} --{t.get('relation')}--> {t.get('tail')}"
        t["l3_surface_changed"] = surface_change
        t["schema_legal"] = False if (surface_change and (n_ill or n_rev)) else t.get("schema_legal", True)
        out.append(t)
    stats = {
        "n": len(out),
        "n_surface_changed": n_surface,
        "n_type_misassign": n_type,
        "n_reversed": n_rev,
        "n_illegal_relation": n_ill,
        "n_provenance_dropped": n_prov,
        "note": _profile_note(),
    }
    return out, stats


def build_domain(domain: str, condition: str = "l3_off") -> Path:
    src = rq4_processed() / domain / f"universal_triples_{domain}.jsonl"
    triples = read_jsonl(src)
    rng = random.Random(int(global_config()["project"]["seed"]) + hash(domain) % 997)
    degraded, stats = corrupt_triples(domain, triples, rng)
    dest = condition_dir(condition, domain)
    dest.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest / f"universal_triples_{domain}.jsonl", degraded)
    (dest / "l3_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    link_clean_files(
        dest,
        domain,
        skip={f"universal_triples_{domain}.jsonl", f"triple_embeddings_{domain}.parquet"},
    )
    print(f"L3 {domain}: {stats}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="D1,D2")
    ap.add_argument("--condition", default="l3_off")
    args = ap.parse_args()
    for domain in [d.strip() for d in args.domains.split(",") if d.strip()]:
        build_domain(domain, args.condition)


if __name__ == "__main__":
    main()
