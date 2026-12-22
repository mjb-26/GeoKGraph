"""Compute micro, macro and hierarchical F1 for concept annotations."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from scripts.utils import global_config, result_path


def load_abc(path: Path) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_ontology_distances(path: Path) -> Dict[Tuple[str, str], int]:
    """Load ontology and return shortest-path distances between concept pairs."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        onto = json.load(f)

    graph: Dict[str, Set[str]] = defaultdict(set)
    for rel in onto.get("relations", []):
        # "hasSubClass" is the hierarchy relation in the exported D2 Neo4j ontology.
        if rel.get("type") in {"is-a", "subclass-of", "hasSubClass", "part-of", "related-to", "broader", "narrower"}:
            s, o = rel["source"], rel["target"]
            graph[s].add(o)
            graph[o].add(s)

    distances: Dict[Tuple[str, str], int] = {}
    concepts = list(graph.keys())

    def bfs(start: str) -> Dict[str, int]:
        from collections import deque

        dist = {start: 0}
        q = deque([start])
        while q:
            node = q.popleft()
            for neighbor in graph.get(node, []):
                if neighbor not in dist:
                    dist[neighbor] = dist[node] + 1
                    q.append(neighbor)
        return dist

    for c in concepts:
        dists = bfs(c)
        for other, d in dists.items():
            distances[(c, other)] = d
            distances[(other, c)] = d
    return distances


def hierarchical_similarity(p: str, g: str, distances: Dict[Tuple[str, str], int], lambda_: float) -> float:
    if p == g:
        return 1.0
    d = distances.get((p, g), None)
    if d is None:
        return 0.0
    return float(np.exp(-lambda_ * d))


def compute_micro(pr_sets: List[Tuple[Set[str], Set[str]]]) -> Tuple[float, float, float]:
    tp = sum(len(p & g) for p, g in pr_sets)
    pred_total = sum(len(p) for p, _ in pr_sets)
    gold_total = sum(len(g) for _, g in pr_sets)
    p = tp / pred_total if pred_total else 0.0
    r = tp / gold_total if gold_total else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def compute_macro_f1(pr_sets: List[Tuple[Set[str], Set[str]]]) -> float:
    """Macro-F1 over concepts (rare-concept sensitive)."""
    concept_tp: Dict[str, int] = defaultdict(int)
    concept_fp: Dict[str, int] = defaultdict(int)
    concept_fn: Dict[str, int] = defaultdict(int)
    all_concepts: Set[str] = set()

    for pred, gold in pr_sets:
        all_concepts |= pred | gold
        for c in pred & gold:
            concept_tp[c] += 1
        for c in pred - gold:
            concept_fp[c] += 1
        for c in gold - pred:
            concept_fn[c] += 1

    f1s = []
    for c in all_concepts:
        tp, fp, fn = concept_tp[c], concept_fp[c], concept_fn[c]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def compute_hierarchical_f1(
    pr_sets: List[Tuple[Set[str], Set[str]]],
    distances: Dict[Tuple[str, str], int],
    lambda_: float,
) -> float:
    """Best-match hierarchical F1 (H-F1)."""
    total_hp = 0.0
    total_hr = 0.0
    for pred, gold in pr_sets:
        hp = 0.0
        for p in pred:
            best = max([hierarchical_similarity(p, g, distances, lambda_) for g in gold] or [0.0])
            hp += best
        total_hp += hp / len(pred) if pred else 0.0

        hr = 0.0
        for g in gold:
            best = max([hierarchical_similarity(p, g, distances, lambda_) for p in pred] or [0.0])
            hr += best
        total_hr += hr / len(gold) if gold else 0.0

    n = len(pr_sets)
    hp = total_hp / n if n else 0.0
    hr = total_hr / n if n else 0.0
    return 2 * hp * hr / (hp + hr) if (hp + hr) else 0.0


def evaluate(
    pred_path: Path,
    gold_path: Path,
    ontology_path: Path,
    lambda_: float,
) -> Dict[str, float]:
    preds = {r["chunk_id"]: set(r.get("concepts", [])) for r in load_abc(pred_path)}
    golds = {
        r["chunk_id"]: set(r.get("adjudicated", r.get("gold_concepts", [])))
        for r in load_abc(gold_path)
    }

    pr_sets = []
    tags_per_chunk = []
    for chunk_id in golds:
        pr_sets.append((preds.get(chunk_id, set()), golds[chunk_id]))
        tags_per_chunk.append(len(preds.get(chunk_id, set())))

    distances = load_ontology_distances(ontology_path)
    micro_p, micro_r, micro_f1 = compute_micro(pr_sets)
    macro_f1 = compute_macro_f1(pr_sets)
    h_f1 = compute_hierarchical_f1(pr_sets, distances, lambda_)

    return {
        "Micro-P": micro_p,
        "Micro-R": micro_r,
        "Micro-F1": micro_f1,
        "Macro-F1": macro_f1,
        "H-F1": h_f1,
        "Tags_per_chunk": float(np.mean(tags_per_chunk)) if tags_per_chunk else 0.0,
    }


def aggregate_paper_variants() -> None:
    """Evaluate all paper variants and write abc_metrics.csv.

    Paper rows: Lexical_Only, Semantic_Pooling, ZeroShot_LLM, Full_ABC.
    """
    cfg = global_config()
    gold_path = Path("data/gold/abc.jsonl")
    ontology_path = Path("data/processed/ontology.json")
    if not gold_path.exists():
        raise FileNotFoundError(
            f"Missing {gold_path}. Prepare adjudicated ABC gold labels first "
            "(see README § Data preparation)."
        )

    variant_files = {
        "Lexical_Only": result_path("runs", "abc_lexical_only.jsonl"),
        "Semantic_Pooling": result_path("runs", "abc_no_abc.jsonl"),
        "ZeroShot_LLM": result_path("runs", "abc_zeroshot_llm.jsonl"),
        "Full_ABC": result_path("runs", "abc_full.jsonl"),
    }
    if not variant_files["Semantic_Pooling"].exists() and result_path("runs", "abc_channel_ab.jsonl").exists():
        variant_files["Semantic_Pooling"] = result_path("runs", "abc_channel_ab.jsonl")
    if not variant_files["Full_ABC"].exists() and result_path("runs", "abc_channel_c.jsonl").exists():
        variant_files["Full_ABC"] = result_path("runs", "abc_channel_c.jsonl")

    lambda_ = cfg["abc"].get("lambda_hierarchical", 0.5)
    gold_records = load_abc(gold_path)
    domain_by_chunk = {r["chunk_id"]: r.get("domain", "UNK") for r in gold_records}

    summary_rows = []
    per_domain_rows = []
    for variant in cfg["abc"]["variants"]:
        path = variant_files[variant]
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction file for {variant}: {path}")
        metrics = evaluate(path, gold_path, ontology_path, lambda_)
        summary_rows.append(
            {
                "variant": variant,
                "Micro-F1": round(metrics["Micro-F1"], 4),
                "Macro-F1": round(metrics["Macro-F1"], 4),
                "H-F1": round(metrics["H-F1"], 4),
            }
        )

        preds = {r["chunk_id"]: set(r.get("concepts", [])) for r in load_abc(path)}
        by_domain: Dict[str, List[str]] = defaultdict(list)
        for cid, domain in domain_by_chunk.items():
            by_domain[domain].append(cid)
        for domain, cids in sorted(by_domain.items()):
            cid_set = set(cids)
            gold_map = {
                r["chunk_id"]: set(r.get("adjudicated", r.get("gold_concepts", [])))
                for r in gold_records
                if r["chunk_id"] in cid_set
            }
            pr_sets = [(preds.get(cid, set()), gold_map[cid]) for cid in cids]
            distances = load_ontology_distances(ontology_path)
            _, _, micro_f1 = compute_micro(pr_sets)
            macro_f1 = compute_macro_f1(pr_sets)
            h_f1 = compute_hierarchical_f1(pr_sets, distances, lambda_)
            for metric, value in [("Micro-F1", micro_f1), ("Macro-F1", macro_f1), ("H-F1", h_f1)]:
                per_domain_rows.append(
                    {
                        "variant": variant,
                        "metric": metric,
                        "domain": domain,
                        "value": round(float(value), 4),
                    }
                )

    pd.DataFrame(summary_rows).to_csv(result_path("runs", "abc_metrics.csv"), index=False)
    pd.DataFrame(per_domain_rows).to_csv(result_path("runs", "per_domain_abc.csv"), index=False)
    print("Wrote results/runs/abc_metrics.csv and per_domain_abc.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ABC annotation metrics.")
    parser.add_argument("--pred", help="Predicted annotations JSONL")
    parser.add_argument("--gold", help="Gold annotations JSONL")
    parser.add_argument("--ontology", help="Ontology JSON file (optional)")
    parser.add_argument("--lambda", type=float, dest="lambda_", default=None, help="Hierarchical decay")
    parser.add_argument("--output", help="Optional JSON output path")
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Evaluate all paper variants and write abc_metrics.csv",
    )
    args = parser.parse_args()

    if args.aggregate:
        aggregate_paper_variants()
        return

    if not args.pred or not args.gold:
        parser.error("--pred and --gold are required unless --aggregate is set")

    cfg = global_config()
    ontology_path = Path(args.ontology) if args.ontology else Path("data/processed/ontology.json")
    lambda_ = args.lambda_ if args.lambda_ is not None else cfg["abc"].get("lambda_hierarchical", 0.5)
    metrics = evaluate(Path(args.pred), Path(args.gold), ontology_path, lambda_)
    print(json.dumps(metrics, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
