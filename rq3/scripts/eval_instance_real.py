"""Score normalized mentions and types. Measure schema violations before filtering."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from scripts.domain_paths import (
    DOMAIN_IDS,
    domain_result_dir,
    expert_gold_path,
    metrics_path,
    require_domain,
)
from scripts.schema_validate import SchemaValidator
from scripts.utils import result_path

MODES = ["edc", "unconstrained", "full_ontology", "sharded", "gen_constraints",
         "posthoc", "geokgraph_full"]
METHOD_NAMES = {
    "edc": "EDC",
    "unconstrained": "Unconstrained",
    "full_ontology": "Full_ontology_single_prompt",
    "sharded": "Ontology_sharding_only",
    "gen_constraints": "Sharding_plus_generation_constraints",
    "posthoc": "Sharding_plus_posthoc_validation",
    "geokgraph_full": "GeoKGraph_full",
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold()
    s = re.sub(r"[\s\-_/()（）,.;:]+", " ", s).strip()
    return s


# Normalize relation aliases before scoring.
REL_SYNONYMS = {
    "associated": "associated with", "associated_with": "associated with",
    "associated to": "associated with",
    "contains": "contain", "comprises": "contain", "comprise": "contain",
    "hosted in": "located_in", "hosted_in": "located_in",
    "occurs in": "located_in", "occurs_in": "located_in",
    "located in": "located_in",
    "has": "具有", "have": "具有", "with": "具有",
}


def norm_rel(s: str) -> str:
    n = norm(s)
    return REL_SYNONYMS.get(n, n)


def f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def evaluate_mode(recs: list[dict], gold: dict[str, dict], validator: SchemaValidator) -> dict:
    tp = fp = fn = type_ok = 0
    prop = kept = viol_pre = viol_post = 0
    rel_tp = rel_pred = rel_gold = 0

    for rec in recs:
        g = gold.get(rec["chunk_id"])
        if g is None:
            continue  # only score chunks that have gold
        pred_ents = {norm(e["mention"]): e for e in rec.get("entities", [])}
        gold_ents = {norm(e["mention"]): e for e in g.get("gold_entities", [])}
        matched = set(pred_ents) & set(gold_ents)
        tp += len(matched)
        fp += len(pred_ents) - len(matched)
        fn += len(gold_ents) - len(matched)
        type_ok += sum(1 for m in matched
                       if pred_ents[m].get("type") == gold_ents[m].get("type"))

        for x in rec.get("proposed_relations", []):
            prop += 1
            viol_pre += 0 if x.get("valid") else 1
        for x in rec.get("relations", []):
            kept += 1
            viol_post += 0 if x.get("valid") else 1

        pred_rel = {(norm(x["head"]), norm_rel(x["relation"]), norm(x["tail"]))
                    for x in rec.get("relations", [])}
        gold_rel = {(norm(x["head"]), norm_rel(x["relation"]), norm(x["tail"]))
                    for x in g.get("gold_relations", [])}
        rel_tp += len(pred_rel & gold_rel)
        rel_pred += len(pred_rel)
        rel_gold += len(gold_rel)

    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    rp = rel_tp / rel_pred if rel_pred else 0.0
    rr = rel_tp / rel_gold if rel_gold else 0.0
    return {
        "Entity_F1": f1(p, r),
        "Type_Acc": type_ok / tp if tp else 0.0,
        "SVR": viol_pre / prop if prop else 0.0,
        "SVR_post": viol_post / kept if kept else 0.0,
        "Retention": kept / prop if prop else 0.0,
        "Relation_F1": f1(rp, rr),
        "n_matched_entities": tp,
        "n_proposed_triples": prop,
    }


def eval_domain(domain: str, gold_path: Path | None = None,
                pred_dir: Path | None = None, output: Path | None = None) -> pd.DataFrame:
    gold_path = gold_path or expert_gold_path(domain)
    pred_dir = pred_dir or domain_result_dir(domain)
    output = output or metrics_path(domain)
    gold = {json.loads(l)["chunk_id"]: json.loads(l)
            for l in open(gold_path, encoding="utf-8") if l.strip()}
    print(f"{domain} gold chunks: {len(gold)}")
    validator = SchemaValidator(domain=domain)

    rows = []
    for mode in MODES:
        path = pred_dir / f"extract_{mode}.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        scored = [r for r in recs if r["chunk_id"] in gold]
        if not gold or len(scored) != len(gold) or {r["chunk_id"] for r in scored} != set(gold):
            raise ValueError(f"Incomplete or duplicate predictions for {domain}/{mode}")
        m = evaluate_mode(scored, gold, validator)
        m["Method"] = METHOD_NAMES[mode]
        m["Domain"] = domain
        m["n_chunks_scored"] = len(scored)
        rows.append(m)

    df = pd.DataFrame(rows)
    cols = ["Domain", "Method", "Entity_F1", "Type_Acc", "SVR", "SVR_post", "Retention",
            "Relation_F1", "n_matched_entities", "n_proposed_triples", "n_chunks_scored"]
    df = df[cols].round(3)
    print(df.to_string(index=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"-> {output}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="all", help="D1|D2|D3|all")
    ap.add_argument("--gold", default=None)
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    if args.domain != "all":
        domain = require_domain(args.domain)
        eval_domain(
            domain,
            gold_path=Path(args.gold) if args.gold else None,
            pred_dir=Path(args.predictions) if args.predictions else None,
            output=Path(args.output) if args.output else None,
        )
        return

    frames = []
    for domain in DOMAIN_IDS:
        gold = expert_gold_path(domain)
        pred = domain_result_dir(domain)
        if not gold.exists():
            raise FileNotFoundError(gold)
        for mode in MODES:
            prediction = pred / f"extract_{mode}.jsonl"
            if not prediction.exists():
                raise FileNotFoundError(prediction)
        frames.append(eval_domain(domain))
    if not frames:
        raise SystemExit("no domain metrics to average")
    mean = pd.concat(frames).groupby("Method", sort=False).mean(numeric_only=True).reset_index()
    mean = mean.round(3)
    out = result_path("runs", "instance_metrics_mean.csv")
    mean.to_csv(out, index=False)
    per = result_path("runs", "per_domain_instance.csv")
    pd.concat(frames).to_csv(per, index=False)
    print("D1–D3 unweighted mean:")
    print(mean.to_string(index=False))
    print(f"-> {out}")
    print(f"-> {per}")


if __name__ == "__main__":
    main()
