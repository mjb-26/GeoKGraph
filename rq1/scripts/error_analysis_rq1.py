"""Appendix error analysis: retrieval disagreements + ABC FP/FN samples."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.build_silver_retrieval import is_dump_section
from scripts.eval_abc import load_abc
from scripts.eval_retrieval import load_qrels, load_run
from scripts.utils import domain_gold_dir, domain_processed_dir, read_jsonl

METHODS = {
    "BM25": "run_bm25.jsonl",
    "Dense": "run_dense.jsonl",
    "HybridRerank": "run_hybrid_rerank.jsonl",
    "OGRAG": "run_ograg.jsonl",
    "GeoKGraph": "run_geokgraph.jsonl",
}


def load_chunks(d: str) -> dict[str, dict]:
    out = {}
    for rec in read_jsonl(domain_processed_dir(d) / f"chunks_{d}.jsonl"):
        out[rec["chunk_id"]] = rec
    return out


def snippet(text: str, n: int = 280) -> str:
    t = (text or "").replace("\n", " ").strip()
    return t[:n] + ("…" if len(t) > n else "")


def retrieval_error_modes() -> list[dict]:
    """Classify per-query GeoKGraph vs OGRAG / HybridRerank on CER P@10."""
    rows = []
    for d in ["D1", "D2", "D3"]:
        qrels = load_qrels(Path(f"data/gold/{d.lower()}_gold/retrieval_{d}_silver.jsonl"))
        queries = {
            json.loads(l)["query_id"]: json.loads(l)
            for l in Path(f"data/gold/{d.lower()}_gold/queries_{d}_eval.jsonl").read_text().splitlines()
            if l.strip()
        }
        chunks = load_chunks(d)
        gg = load_run(Path(f"results/runs/{d}/run_geokgraph.jsonl"))
        og = load_run(Path(f"results/runs/{d}/run_ograg.jsonl"))
        hr = load_run(Path(f"results/runs/{d}/run_hybrid_rerank.jsonl"))
        for qid, rels in qrels.items():
            cer = {c for c, g in rels.items() if g >= 2}
            dump = {c for c, g in rels.items() if g == 1}

            def p10(run):
                top = run.get(qid, [])[:10]
                return sum(1 for c in top if c in cer) / 10.0

            modes = []
            gset, oset, hset = set(gg.get(qid, [])[:10]), set(og.get(qid, [])[:10]), set(hr.get(qid, [])[:10])
            if (oset & cer) - gset:
                modes.append("gate_or_pool_dropped_CER")
            if (gset - oset) & cer:
                modes.append("gg_unique_CER")
            if gset & dump and not (gset & cer):
                modes.append("dump_without_CER")
            if p10(gg) + 0.15 < p10(og):
                modes.append("ograg_lexical_advantage")
            if p10(gg) + 0.15 < p10(hr):
                modes.append("rerank_without_gate_better")
            rows.append(
                {
                    "domain": d,
                    "query_id": qid,
                    "query_text": queries.get(qid, {}).get("query_text", ""),
                    "GG_CER_P@10": round(p10(gg), 3),
                    "OGRAG_CER_P@10": round(p10(og), 3),
                    "HR_CER_P@10": round(p10(hr), 3),
                    "modes": modes,
                    "GG_only_CER_snip": [
                        {
                            "chunk_id": c,
                            "section": chunks.get(c, {}).get("section"),
                            "text": snippet(chunks.get(c, {}).get("text", "")),
                        }
                        for c in sorted((gset - oset) & cer)[:2]
                    ],
                    "OGRAG_only_CER_snip": [
                        {
                            "chunk_id": c,
                            "section": chunks.get(c, {}).get("section"),
                            "text": snippet(chunks.get(c, {}).get("text", "")),
                        }
                        for c in sorted((oset - gset) & cer)[:2]
                    ],
                }
            )
    return rows


def abc_fp_fn(limit: int = 4) -> list[dict]:
    samples = []
    for d in ["D1", "D2", "D3"]:
        gold_path = domain_gold_dir(d) / f"abc_{d}_llm_adj.jsonl"
        if not gold_path.exists():
            continue
        gold = {r["chunk_id"]: set(r.get("adjudicated") or []) for r in load_abc(gold_path)}
        chunks = load_chunks(d)
        onto = json.loads((domain_processed_dir(d) / f"ontology_{d}.json").read_text(encoding="utf-8"))
        labels = {c["id"]: c.get("label", c["id"]) for c in onto.get("concepts", [])}
        for variant, fname in [
            ("Full_ABC", "abc_full.jsonl"),
            ("ZeroShot_LLM", "abc_zeroshot_sample.jsonl"),
            ("Lexical_Only", "abc_lexical_only.jsonl"),
        ]:
            pred_path = Path(f"results/runs/{d}/{fname}")
            if not pred_path.exists():
                continue
            preds = {r["chunk_id"]: set(r.get("concepts") or []) for r in load_abc(pred_path)}
            fps, fns = [], []
            for cid, g in gold.items():
                p = preds.get(cid, set())
                for c in sorted(p - g)[:1]:
                    fps.append((cid, c))
                for c in sorted(g - p)[:1]:
                    fns.append((cid, c))
            for kind, pairs in (("FP", fps[:limit]), ("FN", fns[:limit])):
                for cid, concept in pairs:
                    ch = chunks.get(cid, {})
                    samples.append(
                        {
                            "domain": d,
                            "variant": variant,
                            "kind": kind,
                            "chunk_id": cid,
                            "concept_id": concept,
                            "concept_label": labels.get(concept, ""),
                            "dump_section": is_dump_section(ch.get("section")),
                            "section": ch.get("section"),
                            "gold": sorted(gold[cid]),
                            "pred": sorted(preds.get(cid, set())),
                            "text": snippet(ch.get("text", "")),
                        }
                    )
    return samples


def main() -> None:
    ret = retrieval_error_modes()
    mode_counts = Counter()
    for r in ret:
        for m in r["modes"] or ["tie_or_close"]:
            mode_counts[(r["domain"], m)] += 1
    out = Path("results/runs")
    with (out / "error_retrieval_per_query.jsonl").open("w", encoding="utf-8") as f:
        for r in ret:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    abc_s = abc_fp_fn()
    with (out / "error_abc_samples.jsonl").open("w", encoding="utf-8") as f:
        for r in abc_s:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    md = ["# RQ1 error analysis", "", "## Retrieval failure modes (GeoKGraph vs OGRAG/HybridRerank, CER P@10)", "",
          "| Domain | Mode | Count |", "|--------|------|-------|"]
    for (d, m), n in sorted(mode_counts.items()):
        md.append(f"| {d} | {m} | {n} |")
    md += ["", "Per-query file: `results/runs/error_retrieval_per_query.jsonl`",
           "Head-to-head samples: `results/runs/claim_disagreement_samples.jsonl`",
           "", "## ABC FP/FN samples", ""]
    if abc_s:
        md += ["| Domain | Variant | Kind | Chunk | Concept | Dump |",
               "|--------|---------|------|-------|---------|------|"]
        for r in abc_s[:24]:
            md.append(
                f"| {r['domain']} | {r['variant']} | {r['kind']} | `{r['chunk_id']}` | "
                f"{r['concept_label'] or r['concept_id']} | {r['dump_section']} |"
            )
        md.append("")
        md.append("Full ABC/ZeroShot/Lexical samples: `results/runs/error_abc_samples.jsonl`")
    else:
        md.append("_ABC gold not written yet; re-run after `llm_adjudicate_abc.py`._")
    (out / "T_rq1_error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("mode counts:", dict(mode_counts))
    print("wrote", out / "T_rq1_error_analysis.md")


if __name__ == "__main__":
    main()
