"""Compare retrieval using concept evidence and ontology-supported labels."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from scripts.build_silver_retrieval import chunk_mentions, is_dump_section
from scripts.eval_retrieval import evaluate, load_qrels, load_run
from scripts.filter_queries import BLOCKLIST, load_concept_aliases, normalize_label, surface_forms
from scripts.utils import domain_gold_dir, domain_processed_dir, global_config

METHODS = {
    "BM25": "run_bm25.jsonl",
    "Dense": "run_dense.jsonl",
    "HybridRerank": "run_hybrid_rerank.jsonl",
    "OGRAG": "run_ograg.jsonl",
    "GeoKGraph": "run_geokgraph.jsonl",
}

MIN_NEIGHBOR_LEN = 4


def neighbor_ids(onto: dict, concept_id: str) -> list[str]:
    out = []
    for rel in onto.get("relations", []):
        if rel.get("source") == concept_id:
            out.append(rel.get("target"))
        if rel.get("target") == concept_id:
            out.append(rel.get("source"))
    return [x for x in out if x]


def concept_forms(cid: str, onto_by_id: dict, aliases: dict[str, list[str]]) -> list[str]:
    forms: list[str] = []
    rec = onto_by_id.get(cid) or {}
    forms += normalize_label(rec.get("label") or "")
    forms += rec.get("aliases") or []
    forms += aliases.get(cid) or []
    seen, out = set(), []
    for f in forms:
        f = (f or "").strip()
        if not f or f in seen:
            continue
        seen.add(f)
        out.append(f)
    return out


def usable_form(form: str) -> bool:
    f = form.strip()
    if not f or f.lower() in BLOCKLIST:
        return False
    if len(f) <= 2:
        return False
    if f.isalpha() and f.isupper() and len(f) <= 3:
        return False
    if not re.search(r"[一-鿿]", f) and len(f) < MIN_NEIGHBOR_LEN:
        return False
    return True


def remap_cer_qrels(qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """Grade 1 (dump mention) → 0 so nDCG/P/R are CER-only."""
    out: dict[str, dict[str, int]] = {}
    for qid, rels in qrels.items():
        mapped = {cid: (g if g >= 2 else 0) for cid, g in rels.items()}
        out[qid] = {cid: g for cid, g in mapped.items() if g > 0}
        if not out[qid]:
            out[qid] = {}  # query with no CER positives still scored as zeros
    return out


def score_all(qrels, k: int, rel_th: int, cer_th: int) -> list[dict]:
    rows = []
    for d in ["D1", "D2", "D3"]:
        gold_q = set(qrels[d])
        for method, fname in METHODS.items():
            run = load_run(Path(f"results/runs/{d}/{fname}"))
            met = evaluate(run, qrels[d], k, rel_th, cer_th)
            rows.append(
                {
                    "domain": d,
                    "method": method,
                    "P@10": round(met[f"P@{k}"], 4),
                    "R@10": round(met[f"R@{k}"], 4),
                    "CER": round(met["CER"], 4),
                    "nDCG@10": round(met[f"nDCG@{k}"], 4),
                    "n_queries": len(gold_q),
                }
            )
    return rows


def avg_rows(rows: list[dict]) -> list[dict]:
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in rows:
        for m in ("P@10", "R@10", "CER", "nDCG@10"):
            by[rec["method"]][m].append(rec[m])
    out = []
    for method in METHODS:
        out.append(
            {
                "domain": "AVG",
                "method": method,
                **{m: round(sum(vs) / len(vs), 4) for m, vs in by[method].items()},
            }
        )
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def md_table(rows: list[dict], title: str) -> str:
    lines = [f"### {title}", "", "| Domain | Method | P@10 | R@10 | CER | nDCG@10 |", "|--------|--------|------|------|-----|---------|"]
    for rec in rows:
        lines.append(
            f"| {rec['domain']} | {rec['method']} | {rec['P@10']:.3f} | {rec['R@10']:.3f} | "
            f"{rec['CER']:.3f} | {rec['nDCG@10']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def build_onto_gold(domain: str) -> tuple[Path, dict]:
    DX = domain.upper()
    gold = domain_gold_dir(DX)
    proc = domain_processed_dir(DX)
    queries = [json.loads(l) for l in (gold / f"queries_{DX}_eval.jsonl").read_text().splitlines() if l.strip()]
    onto = json.loads((proc / f"ontology_{DX}.json").read_text(encoding="utf-8"))
    onto_by_id = {c["id"]: c for c in onto.get("concepts", [])}
    aliases = load_concept_aliases(proc, DX)
    chunks = [json.loads(l) for l in (proc / f"chunks_{DX}.jsonl").read_text().splitlines() if l.strip()]

    out_f = gold / f"retrieval_{DX}_onto_silver.jsonl"
    stats = {"n_pos": 0, "n_cer": 0, "n_dump": 0, "n_neighbor_only": 0}
    with out_f.open("w", encoding="utf-8") as fh:
        for q in queries:
            cid = q["concept_id"]
            q_forms = [f for f in surface_forms(q, aliases.get(cid, [])) if usable_form(f)]
            n_forms: list[str] = []
            for nid in neighbor_ids(onto, cid):
                for f in concept_forms(nid, onto_by_id, aliases):
                    if usable_form(f) and f not in q_forms and f not in n_forms:
                        n_forms.append(f)
            all_forms = q_forms + n_forms
            for ch in chunks:
                text = ch.get("text", "")
                hit_q = chunk_mentions(text, q_forms)
                hit_n = chunk_mentions(text, n_forms) if n_forms else False
                if not hit_q and not hit_n:
                    continue
                rel = 1 if is_dump_section(ch.get("section")) else 2
                via = "query" if hit_q else "neighbor"
                if via == "neighbor":
                    stats["n_neighbor_only"] += 1
                if rel == 1:
                    stats["n_dump"] += 1
                else:
                    stats["n_cer"] += 1
                stats["n_pos"] += 1
                fh.write(
                    json.dumps(
                        {
                            "query_id": q["query_id"],
                            "domain": DX,
                            "concept_id": cid,
                            "chunk_id": ch["chunk_id"],
                            "relevance": rel,
                            "annotator": "silver_onto_1hop",
                            "match_via": via,
                            "section": ch.get("section"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"[{DX}] onto-gold positives={stats['n_pos']} CER={stats['n_cer']} "
          f"dump={stats['n_dump']} neighbor_only={stats['n_neighbor_only']} -> {out_f}")
    return out_f, stats


def head_to_head(qrels_by_d: dict, k: int = 10) -> tuple[list[dict], list[dict]]:
    summary = []
    samples = []
    for d in ["D1", "D2", "D3"]:
        qrels = qrels_by_d[d]
        hr = load_run(Path(f"results/runs/{d}/run_hybrid_rerank.jsonl"))
        gg = load_run(Path(f"results/runs/{d}/run_geokgraph.jsonl"))
        queries = {
            json.loads(l)["query_id"]: json.loads(l)
            for l in Path(f"data/gold/{d.lower()}_gold/queries_{d}_eval.jsonl").read_text().splitlines()
            if l.strip()
        }
        win = tie = lose = 0
        diffs = []
        for qid, rels in qrels.items():
            def p10(run):
                top = run.get(qid, [])[:k]
                return (sum(1 for c in top if rels.get(c, 0) >= 2) / k) if top else 0.0

            p_hr, p_gg = p10(hr), p10(gg)
            if p_gg > p_hr:
                win += 1
            elif p_gg == p_hr:
                tie += 1
            else:
                lose += 1
            diffs.append((p_gg - p_hr, qid, p_gg, p_hr))
        summary.append({"domain": d, "GG_wins": win, "tie": tie, "HR_wins": lose, "n": len(qrels)})
        diffs.sort()
        picks = diffs[:3] + diffs[-3:]
        for delta, qid, p_gg, p_hr in picks:
            q = queries.get(qid, {})
            rel = {c for c, g in qrels[qid].items() if g >= 2}
            gset, hset = set(gg.get(qid, [])[:10]), set(hr.get(qid, [])[:10])
            samples.append(
                {
                    "domain": d,
                    "query_id": qid,
                    "query_text": q.get("query_text", ""),
                    "delta_CER_P@10": round(delta, 3),
                    "GeoKGraph_CER_P@10": round(p_gg, 3),
                    "HybridRerank_CER_P@10": round(p_hr, 3),
                    "GG_only_CER": sorted((gset - hset) & rel)[:5],
                    "HR_only_CER": sorted((hset - gset) & rel)[:5],
                }
            )
    return summary, samples


def main() -> None:
    cfg = global_config()
    k = 10
    out = Path("results/runs")
    mention = {}
    for d in ["D1", "D2", "D3"]:
        mention[d] = load_qrels(Path(f"data/gold/{d.lower()}_gold/retrieval_{d}_silver.jsonl"))

    print("=== Experiment A: CER-primary (grade ≥ 2 only) ===")
    cer_qrels = {d: remap_cer_qrels(mention[d]) for d in mention}
    rows_a = score_all(cer_qrels, k, rel_th=2, cer_th=2)
    avg_a = avg_rows(rows_a)
    write_csv(out / "claim_cer_primary.csv", rows_a + avg_a, list(rows_a[0].keys()))
    for rec in avg_a:
        print(f"  AVG {rec['method']:<14} P@10={rec['P@10']:.3f} R@10={rec['R@10']:.3f} "
              f"CER={rec['CER']:.3f} nDCG={rec['nDCG@10']:.3f}")

    print("\n=== Experiment B: ontology-aware silver gold (query + 1-hop) ===")
    onto_qrels = {}
    for d in ["D1", "D2", "D3"]:
        path, _ = build_onto_gold(d)
        onto_qrels[d] = load_qrels(path)
    rows_b = score_all(onto_qrels, k, rel_th=1, cer_th=2)
    avg_b = avg_rows(rows_b)
    write_csv(out / "claim_onto_silver.csv", rows_b + avg_b, list(rows_b[0].keys()))
    for rec in avg_b:
        print(f"  AVG {rec['method']:<14} P@10={rec['P@10']:.3f} R@10={rec['R@10']:.3f} "
              f"CER={rec['CER']:.3f} nDCG={rec['nDCG@10']:.3f}")

    print("\n=== Experiment C: HybridRerank vs GeoKGraph (CER P@10) ===")
    h2h, samples = head_to_head(cer_qrels, k)
    write_csv(out / "claim_h2h_hybrid_vs_geokgraph.csv", h2h, ["domain", "GG_wins", "tie", "HR_wins", "n"])
    samp_path = out / "claim_disagreement_samples.jsonl"
    with samp_path.open("w", encoding="utf-8") as f:
        for rec in samples:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for rec in h2h:
        print(f"  {rec['domain']}: GeoKGraph wins {rec['GG_wins']}  tie {rec['tie']}  "
              f"HybridRerank wins {rec['HR_wins']}  (n={rec['n']})")

    md = [
        "# GeoKGraph claim tests (not a replacement for mention-gold Table A)",
        "",
        "Original mention-gold table is unchanged (`T_rq1_retrieval_silver.md`).",
        "These protocols test CER / ontology-supported evidence.",
        "",
        md_table(rows_a + avg_a, "A. CER-primary (grade ≥ 2 only)"),
        md_table(rows_b + avg_b, "B. Ontology-aware silver (query + 1-hop neighbor mentions)"),
        "",
        "### C. Head-to-head CER P@10 (same reranker)",
        "",
        "| Domain | GeoKGraph wins | Tie | HybridRerank wins | N |",
        "|--------|----------------|-----|-------------------|---|",
    ]
    for rec in h2h:
        md.append(f"| {rec['domain']} | {rec['GG_wins']} | {rec['tie']} | {rec['HR_wins']} | {rec['n']} |")
    md += ["", f"Disagreement samples: `{samp_path}`", ""]
    report = out / "T_rq1_geokgraph_claim.md"
    report.write_text("\n".join(md), encoding="utf-8")
    print("wrote", report)


if __name__ == "__main__":
    main()
