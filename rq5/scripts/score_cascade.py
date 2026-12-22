"""Score S1/S2/S3 and lean ablations. Paired on question_id vs RQ4 GeoKGraph."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.cascade_paths import prediction_path, rq4_gold, rq4_results
from scripts.llm_client import chat, load_paper_env
from scripts.utils import REPO_ROOT, read_jsonl, result_path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_scoring import PROTOCOL, evaluate, validate_batch


from scripts.cascade_paths import rq4_processed


def load_gold() -> dict:
    gold = {}
    for domain in ("D1", "D2", "D3"):
        for rec in read_jsonl(rq4_gold() / f"{domain}.jsonl"):
            if rec["question_id"] in gold or rec["domain"] != domain:
                raise ValueError("Duplicate question or incorrect benchmark domain")
            gold[rec["question_id"]] = rec
    return gold


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def load_rq4_scores(method: str) -> list[dict]:
    rows = []
    for domain in ("D1", "D2", "D3"):
        path = rq4_results() / f"scores_{domain}_{method}_final.jsonl"
        if not path.exists():
            continue
        for rec in read_jsonl(path):
            rec = dict(rec)
            rec["coverage"] = 1.0
            rec["delivered"] = True
            rec["condition"] = "s1" if method == "geokgraph" else "s2"
            rows.append(rec)
    return rows


def judge_predictions(preds: list[dict], gold: dict, score_path: Path, method: str) -> list[dict]:
    done = {}
    tmp = score_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out_f:
        for p in preds:
            qid = p["question_id"]
            if p.get("l4", {}).get("delivered") is False or (p.get("error") or "").startswith("l4_abstain"):
                rec = {
                    "question_id": qid,
                    "domain": p.get("domain"),
                    "method": method,
                    "question_type": gold[qid]["question_type"],
                    "accuracy": None,
                    "faithfulness": None,
                    "citation_precision": None,
                    "contradiction": None,
                    "n_claims": 0,
                    "latency_s": p.get("latency_s"),
                    "delivered": False,
                    "coverage": 0.0,
                    "judge_rationale": "l4_abstain", "protocol": PROTOCOL,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                done[qid] = rec
                print(f"  {qid} abstain", flush=True)
                continue
            g = gold[qid]
            domain = g["domain"]
            chunks = rq4_processed() / domain / f"chunks_{domain}.jsonl"
            assessment = evaluate(p, g, chunks, chat)
            rec = {
                "question_id": qid, "domain": domain, "method": method,
                "question_type": g["question_type"], "latency_s": p.get("latency_s"),
                "delivered": True, "coverage": 1.0, **assessment,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[qid] = rec
    tmp.replace(score_path)
    return list(done.values())


def gold_ev_hit(pred: dict, gold: dict, span_map: list[dict] | None) -> float | None:
    required = gold.get("required_evidence_chunks") or []
    if not required:
        return None
    trace = pred.get("retrieval_trace") or {}
    items = trace.get("chunks") or trace.get("chunk_evidence") or pred.get("citations") or []
    retrieved = {c.get("chunk_id") or c.get("id") or c.get("citation_id")
                 if isinstance(c, dict) else c for c in items}
    retrieved.discard(None)
    retrieved_docs = {str(c).rsplit("-CH", 1)[0] for c in retrieved}
    if span_map:
        deg_to_docs = {}
        for rec in span_map:
            deg_to_docs[rec["degraded_chunk_id"]] = rec.get("doc_id")
        retrieved_docs |= {deg_to_docs[c] for c in retrieved if c in deg_to_docs}
    hits = 0
    for cid in required:
        doc = str(cid).rsplit("-CH", 1)[0]
        if cid in retrieved or doc in retrieved_docs:
            hits += 1
    return float(hits > 0)


def aggregate(recs: list[dict], delivered_only: bool = False, abstain_as_zero: bool = False) -> dict:
    use = list(recs)
    if delivered_only:
        use = [r for r in recs if r.get("delivered", True) and r.get("accuracy") is not None]
    elif abstain_as_zero:
        scored = []
        for r in recs:
            r = dict(r)
            if not r.get("delivered", True):
                r["accuracy"] = 0.0
                r["faithfulness"] = 0.0
                # Abstain is a refusal, not a contradicted claim.
                r["contradiction"] = None
                r["citation_precision"] = None
            scored.append(r)
        use = scored
    accs = [r["accuracy"] for r in use if r.get("accuracy") is not None]
    multi = [r["accuracy"] for r in use if r.get("question_type") == "multi_hop" and r.get("accuracy") is not None]
    faith = [r["faithfulness"] for r in use if r.get("faithfulness") is not None]
    cit = [r["citation_precision"] for r in use if r.get("citation_precision") is not None]
    contradictions = [r["contradiction"] for r in use if r.get("contradiction") is not None]
    cov = [r.get("coverage", 1.0 if r.get("delivered", True) else 0.0) for r in recs]
    gev = [r["gold_ev_hit"] for r in use if r.get("gold_ev_hit") is not None]
    return {
        "n": len(recs),
        "n_delivered": sum(1 for r in recs if r.get("delivered", True)),
        "Acc.": mean(accs),
        "Multi": mean(multi),
        "Faith.": mean(faith),
        "Contrad.": mean(contradictions),
        "Cit. P": mean(cit),
        "Coverage": mean(cov),
        "gold_ev_hit": mean(gev),
    }


def _paired_metric(left: dict[str, dict], right: dict[str, dict], key: str) -> tuple[list[float], list[float]]:
    tvals, cvals = [], []
    for qid in sorted(set(left) & set(right)):
        tv, cv = left[qid].get(key), right[qid].get(key)
        if tv is None or cv is None:
            continue
        tvals.append(float(tv))
        cvals.append(float(cv))
    return tvals, cvals


def _holm_block(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    adj = holm_correction([r["pvalue"] for r in rows])
    out = []
    for rec, hp in zip(rows, adj):
        out.append(
            {
                **rec,
                "diff": round(rec["diff"], 4),
                "pvalue": round(rec["pvalue"], 4),
                "pvalue_holm": round(hp, 4),
                "significant_05": hp < 0.05,
            }
        )
    return out


def holm_correction(pvalues: list[float]) -> list[float]:
    """Apply Holm's step-down correction and restore the original order."""
    if any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("Expected probabilities between zero and one")
    n = len(pvalues)
    adjusted = [0.0] * n
    running = 0.0
    for rank, i in enumerate(sorted(range(n), key=pvalues.__getitem__)):
        running = max(running, (n - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_bootstrap(treatment, control, rng, iterations=1000):
    t = np.asarray(treatment, dtype=float)
    c = np.asarray(control, dtype=float)
    if t.size == 0 or t.shape != c.shape:
        return 0.0, 1.0
    observed = float(t.mean() - c.mean())
    centered = (t - c) - observed
    boots = np.array([rng.choice(centered, size=len(centered), replace=True).mean() for _ in range(iterations)])
    pvalue = float(np.mean(np.abs(boots) >= abs(observed)))
    return observed, pvalue


def superadditivity(d1: dict[str, list[dict]]) -> dict:
    """D1 only: cascade decline vs sum of single-stage declines vs clean."""
    need = ("clean", "l1_off", "l2_off", "l3_off", "l1_l2_l3")
    if not all(d1.get(k) for k in need):
        return {"status": "incomplete", "n": 0}

    def acc_map(rows):
        return {r["question_id"]: r["accuracy"] for r in rows if r.get("accuracy") is not None}

    maps = {k: acc_map(d1[k]) for k in need}
    ids = sorted(set.intersection(*[set(m) for m in maps.values()]))
    if not ids:
        return {"status": "no_overlap", "n": 0}
    clean = np.array([maps["clean"][i] for i in ids])
    d_l1 = clean - np.array([maps["l1_off"][i] for i in ids])
    d_l2 = clean - np.array([maps["l2_off"][i] for i in ids])
    d_l3 = clean - np.array([maps["l3_off"][i] for i in ids])
    d_full = clean - np.array([maps["l1_l2_l3"][i] for i in ids])
    excess = d_full - (d_l1 + d_l2 + d_l3)
    rng = np.random.default_rng(2026)
    _, p = paired_bootstrap(excess, np.zeros_like(excess), rng)
    return {
        "status": "ok",
        "n": len(ids),
        "mean_clean": float(clean.mean()),
        "mean_l1_decline": float(d_l1.mean()),
        "mean_l2_decline": float(d_l2.mean()),
        "mean_l3_decline": float(d_l3.mean()),
        "mean_cascade_decline": float(d_full.mean()),
        "mean_excess": float(excess.mean()),
        "pvalue": p,
        "superadditive": bool(excess.mean() > 0 and p < 0.05),
        "label": "D1 only; do not generalize",
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fmt(v, nd=2):
    return "--" if v is None else f"{v:.{nd}f}"


def load_decisions(path, expected):
    decisions = list(read_jsonl(path))
    validate_batch(decisions, expected)
    for d in decisions:
        if (d.get("policy") != "evidence-v2" or type(d.get("delivered")) is not bool
                or d.get("reason", "").startswith("verify_failed")):
            raise ValueError("Re-run incomplete or outdated L4 verification")
    return {r["question_id"]: r for r in decisions}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-judge", action="store_true")
    args, _ = ap.parse_known_args()
    load_paper_env()
    gold = load_gold()

    s1 = load_rq4_scores("geokgraph")
    s2 = load_rq4_scores("llm_only")
    for rows in (s1, s2):
        validate_batch(rows, gold, scored=True)
    print(f"S1 reused {len(s1)}; S2 reused {len(s2)}")

    s3_scores = []
    for domain in ("D1", "D2", "D3"):
        s3p = result_path("runs") / f"{domain}_s3_l4_cascade.jsonl"
        l4p = result_path("runs") / f"l4_{domain}_geokgraph.jsonl"
        if not l4p.exists():
            continue
        verdicts = load_decisions(l4p, {qid for qid, g in gold.items() if g["domain"] == domain})
        by = {r["question_id"]: r for r in s1 if r["domain"] == domain}
        for qid, v in verdicts.items():
            if qid not in by:
                continue
            rec = dict(by[qid])
            rec["condition"] = "s3"
            rec["delivered"] = bool(v.get("delivered"))
            rec["coverage"] = 1.0 if rec["delivered"] else 0.0
            if not rec["delivered"]:
                rec["accuracy"] = None
                rec["faithfulness"] = None
                rec["citation_precision"] = None
                rec["contradiction"] = None
                rec["false_abstain"] = (by[qid].get("accuracy") == 1.0)
            else:
                rec["false_abstain"] = False
            s3_scores.append(rec)

    s2_l4 = []
    for domain in ("D1", "D2", "D3"):
        l4p = result_path("runs") / f"l4_{domain}_llm_only.jsonl"
        if not l4p.exists():
            continue
        verdicts = load_decisions(l4p, {qid for qid, g in gold.items() if g["domain"] == domain})
        by = {r["question_id"]: r for r in s2 if r["domain"] == domain}
        for qid, v in verdicts.items():
            if qid not in by:
                continue
            rec = dict(by[qid])
            rec["condition"] = "s2_l4"
            rec["delivered"] = bool(v.get("delivered"))
            rec["coverage"] = 1.0 if rec["delivered"] else 0.0
            if not rec["delivered"]:
                rec["accuracy"] = None
                rec["faithfulness"] = None
                rec["contradiction"] = None
            s2_l4.append(rec)

    ablation_scores: dict[str, list[dict]] = {"clean": s1}
    for cond, domains in (
        ("l2_off", ["D1", "D2", "D3"]),
        ("l1_off", ["D1"]),
        ("l3_off", ["D1", "D2"]),
        ("l1_l2", ["D1"]),
        ("l1_l2_l3", ["D1"]),
    ):
        rows = []
        for domain in domains:
            pred = prediction_path(domain, cond, "cascade")
            score_path = result_path("runs") / f"scores_{domain}_{cond}_cascade.jsonl"
            preds = read_jsonl(pred) if pred.exists() else []
            span = None
            span_p = REPO_ROOT / "data" / "processed" / "cascade" / cond / domain / "l1_span_map.jsonl"
            if span_p.exists():
                span = read_jsonl(span_p)
            for p in preds:
                g = gold.get(p["question_id"])
                if g:
                    p["gold_ev_hit"] = gold_ev_hit(p, g, span)
            gev = {p["question_id"]: p.get("gold_ev_hit") for p in preds}
            expected = {qid for qid, g in gold.items() if g["domain"] == domain}
            if not args.skip_judge:
                validate_batch(preds, expected)
            if args.skip_judge:
                if not score_path.exists():
                    raise FileNotFoundError(score_path)
                scored = list(read_jsonl(score_path))
            else:
                if not pred.exists():
                    print(f"missing {pred}")
                    continue
                print(f"Judge {cond}/{domain} ({len(preds)})")
                scored = judge_predictions(preds, gold, score_path, f"geokgraph_{cond}")
            validate_batch(scored, expected, scored=True)
            for r in scored:
                r["condition"] = cond
                r["gold_ev_hit"] = gev.get(r["question_id"])
                r.setdefault("delivered", True)
                r.setdefault("coverage", 1.0)
            rows.extend(scored)
        ablation_scores[cond] = rows

    validate_batch(s3_scores, gold, scored=True)
    if s2_l4:
        validate_batch(s2_l4, gold, scored=True)
    scenario_rows = [
        {"scenario": "S2 LLM-only (no technique, no QC)", "condition": "s2", **aggregate(s2), "domains": "D1+D2+D3"},
        {"scenario": "S1 GeoKGraph techniques, L4 off", "condition": "s1", **aggregate(s1), "domains": "D1+D2+D3"},
        {"scenario": "S3 S1 + L4 abstain", "condition": "s3", **aggregate(s3_scores, delivered_only=True), "domains": "D1+D2+D3"},
    ]
    if s3_scores:
        scenario_rows[2]["Coverage"] = mean([r["coverage"] for r in s3_scores])
        scenario_rows[2]["n"] = len(s3_scores)
        scenario_rows[2]["n_delivered"] = sum(1 for r in s3_scores if r.get("delivered"))

    fields = ["scenario", "condition", "n", "n_delivered", "Acc.", "Multi", "Faith.", "Contrad.", "Cit. P", "Coverage", "domains"]
    write_csv(result_path("runs", "metrics_three_scenarios.csv"), scenario_rows, fields)

    per_domain = []
    for domain in ("D1", "D2", "D3"):
        for label, recs, cond in (
            ("S2", s2, "s2"),
            ("S1", s1, "s1"),
            ("S3", s3_scores, "s3"),
        ):
            subset = [r for r in recs if r.get("domain") == domain]
            if not subset:
                continue
            row = {"domain": domain, "scenario": label, "condition": cond, **aggregate(subset, delivered_only=(cond == "s3"))}
            if cond == "s3":
                row["Coverage"] = mean([r["coverage"] for r in subset])
            per_domain.append(row)
    write_csv(
        result_path("runs", "metrics_three_scenarios_per_domain.csv"),
        per_domain,
        ["domain", "scenario", "condition", "n", "n_delivered", "Acc.", "Multi", "Faith.", "Contrad.", "Cit. P", "Coverage"],
    )

    abl_rows = []
    for cond, recs in ablation_scores.items():
        if cond == "clean":
            continue
        if not recs:
            continue
        domains = sorted({r.get("domain") for r in recs if r.get("domain")})
        ids = {r["question_id"] for r in recs}
        control = [r for r in s1 if r["question_id"] in ids]
        validate_batch(control, ids, scored=True)
        abl_rows.append({
            "condition": f"clean ({cond})", "domains": "+".join(domains),
            **aggregate(control),
        })
        abl_rows.append(
            {
                "condition": cond,
                "n": len(recs),
                "domains": "+".join(domains),
                **aggregate(recs),
            }
        )
    write_csv(
        result_path("runs", "metrics_quality_ablation.csv"),
        abl_rows,
        ["condition", "n", "domains", "Acc.", "Multi", "Faith.", "Contrad.", "Cit. P", "Coverage", "gold_ev_hit"],
    )

    false_abstain = mean([1.0 if r.get("false_abstain") else 0.0 for r in s3_scores]) if s3_scores else None
    s3_zero = aggregate(s3_scores, abstain_as_zero=True) if s3_scores else {}
    l4_rows = [
        {"delivery": "RQ4 GeoKGraph always deliver", **aggregate(s1), "false_abstain": 0.0},
        {
            "delivery": "S1 + L4 abstain (selective)",
            **aggregate(s3_scores, delivered_only=True),
            "false_abstain": false_abstain,
        },
        {
            "delivery": "S1 + L4 (abstain as Acc.=0)",
            **s3_zero,
            "false_abstain": false_abstain,
        },
        {
            "delivery": "S2 + L4 abstain (control)",
            **aggregate(s2_l4, delivered_only=True),
            "false_abstain": None,
        },
    ]
    if s3_scores:
        cov = mean([r["coverage"] for r in s3_scores])
        n_s3 = len(s3_scores)
        n_del = sum(1 for r in s3_scores if r.get("delivered"))
        l4_rows[1]["Coverage"] = cov
        l4_rows[1]["n"] = n_s3
        l4_rows[1]["n_delivered"] = n_del
        l4_rows[2]["Coverage"] = cov
        l4_rows[2]["n"] = n_s3
        l4_rows[2]["n_delivered"] = n_del
    if s2_l4:
        l4_rows[3]["Coverage"] = mean([r["coverage"] for r in s2_l4])
        l4_rows[3]["n"] = len(s2_l4)
        l4_rows[3]["n_delivered"] = sum(1 for r in s2_l4 if r.get("delivered"))

    cascade_l4_path = result_path("runs") / "l4_D1_l1_l2_l3.jsonl"
    cascade_scores = ablation_scores.get("l1_l2_l3") or []
    if cascade_l4_path.exists() and cascade_scores:
        verdicts = load_decisions(cascade_l4_path, {r["question_id"] for r in cascade_scores})
        cascade_l4 = []
        by = {r["question_id"]: r for r in cascade_scores}
        for qid, v in verdicts.items():
            if qid not in by:
                continue
            rec = dict(by[qid])
            rec["delivered"] = bool(v.get("delivered"))
            rec["coverage"] = 1.0 if rec["delivered"] else 0.0
            rec["false_abstain"] = (not rec["delivered"]) and by[qid].get("accuracy") == 1.0
            if not rec["delivered"]:
                rec["accuracy"] = None
                rec["faithfulness"] = None
                rec["contradiction"] = None
            cascade_l4.append(rec)
        if cascade_l4:
            row = {
                "delivery": "D1 cascade + L4 (selective)",
                **aggregate(cascade_l4, delivered_only=True),
                "false_abstain": mean([1.0 if r.get("false_abstain") else 0.0 for r in cascade_l4]),
            }
            row["Coverage"] = mean([r["coverage"] for r in cascade_l4])
            row["n"] = len(cascade_l4)
            row["n_delivered"] = sum(1 for r in cascade_l4 if r.get("delivered"))
            l4_rows.append(row)
    write_csv(
        result_path("runs", "metrics_l4_vs_rq4.csv"),
        l4_rows,
        ["delivery", "n", "n_delivered", "Acc.", "Multi", "Faith.", "Contrad.", "Cit. P", "Coverage", "false_abstain"],
    )

    # S3 reuses S1 answers. The policy comparison scores abstentions as zero.
    rng = np.random.default_rng(2026)
    s1m = {r["question_id"]: r for r in s1}
    s2m = {r["question_id"]: r for r in s2}
    headline_raw = []
    for metric, key in (("accuracy", "accuracy"), ("faithfulness", "faithfulness")):
        tvals, cvals = _paired_metric(s1m, s2m, key)
        diff, p = paired_bootstrap(tvals, cvals, rng)
        headline_raw.append(
            {"family": "headline", "contrast": "S1_vs_S2", "metric": metric, "n": len(tvals), "diff": diff, "pvalue": p}
        )
    if s3_scores:
        s3_zero_map = {}
        for r in s3_scores:
            rec = dict(r)
            if not rec.get("delivered"):
                rec["accuracy"] = 0.0
                rec["faithfulness"] = 0.0
            s3_zero_map[rec["question_id"]] = rec
        tvals, cvals = _paired_metric(s3_zero_map, s1m, "accuracy")
        diff, p = paired_bootstrap(tvals, cvals, rng)
        headline_raw.append(
            {
                "family": "headline",
                "contrast": "S3_zero_vs_S1",
                "metric": "accuracy",
                "n": len(tvals),
                "diff": diff,
                "pvalue": p,
            }
        )
        s3m = {r["question_id"]: r for r in s3_scores if r.get("delivered")}
        tvals, cvals = _paired_metric(s3m, s1m, "accuracy")
        diff, p = paired_bootstrap(tvals, cvals, rng)
        headline_raw.append(
            {
                "family": "headline",
                "contrast": "S3_vs_S1_delivered",
                "metric": "accuracy",
                "n": len(tvals),
                "diff": diff,
                "pvalue": p,
                "note": "zero by construction; same answers",
            }
        )

    abl_raw = []
    for cond, recs in ablation_scores.items():
        if cond == "clean":
            continue
        if cond == "clean" or not recs:
            continue
        cm = {r["question_id"]: r for r in recs}
        for metric, key in (
            ("accuracy", "accuracy"),
            ("faithfulness", "faithfulness"),
            ("citation_precision", "citation_precision"),
        ):
            tvals, cvals = _paired_metric(cm, s1m, key)
            if len(tvals) < 5:
                continue
            diff, p = paired_bootstrap(tvals, cvals, rng)
            abl_raw.append(
                {
                    "family": "ablation",
                    "contrast": f"{cond}_vs_S1",
                    "metric": metric,
                    "n": len(tvals),
                    "diff": diff,
                    "pvalue": p,
                }
            )

    holm_rows = _holm_block(headline_raw) + _holm_block(abl_raw)
    write_csv(
        result_path("runs", "significance_rq5.csv"),
        holm_rows,
        ["family", "contrast", "metric", "n", "diff", "pvalue", "pvalue_holm", "significant_05", "note"],
    )

    d1_abl = {k: [r for r in v if r.get("domain") == "D1"] for k, v in ablation_scores.items()}
    d1_abl["clean"] = [r for r in s1 if r.get("domain") == "D1"]
    sup = superadditivity(d1_abl)
    (result_path("runs", "superadditivity_d1.json")).write_text(json.dumps(sup, indent=2), encoding="utf-8")

    print("Three scenarios:")
    for row in scenario_rows:
        print(" ", row)
    print("Superadditivity D1:", sup)


if __name__ == "__main__":
    main()
