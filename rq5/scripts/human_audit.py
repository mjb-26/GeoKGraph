"""Build a 20-item stratified audit pack and record reader scores."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.cascade_paths import rq4_gold, rq4_results
from scripts.utils import read_jsonl, result_path

# Stratified: S1 clean, S3 abstain, L2-off, D1 cascade. 20 items.
SAMPLE = [
    ("D1-F01", "s1", "geokgraph"),
    ("D1-M01", "s1", "geokgraph"),
    ("D1-C01", "s1", "geokgraph"),
    ("D1-S01", "s1", "geokgraph"),
    ("D2-F01", "s1", "geokgraph"),
    ("D2-M01", "s1", "geokgraph"),
    ("D2-C01", "s1", "geokgraph"),
    ("D3-F01", "s1", "geokgraph"),
    ("D3-M01", "s1", "geokgraph"),
    ("D3-S01", "s1", "geokgraph"),
    ("D1-F01", "s2", "llm_only"),
    ("D2-M05", "s2", "llm_only"),
    ("D3-C01", "s2", "llm_only"),
    ("D1-F02", "s3", "geokgraph"),
    ("D2-M02", "s3", "geokgraph"),
    ("D3-S05", "s3", "geokgraph"),
    ("D1-M03", "l2_off", "geokgraph"),
    ("D2-M01", "l2_off", "geokgraph"),
    ("D1-F03", "l1_l2_l3", "geokgraph"),
    ("D1-S05", "l1_l2_l3", "geokgraph"),
]


def _pred(qid: str, kind: str, method: str) -> dict:
    domain = qid.split("-")[0]
    if kind in ("s1", "s3"):
        path = rq4_results() / f"{domain}_geokgraph_final.jsonl"
    elif kind == "s2":
        path = rq4_results() / f"{domain}_llm_only_final.jsonl"
    else:
        path = result_path("runs") / f"{domain}_{kind}_cascade.jsonl"
    if not path.exists():
        return {}
    for rec in read_jsonl(path):
        if rec.get("question_id") == qid:
            return rec
    return {}


def _l4(qid: str) -> dict:
    domain = qid.split("-")[0]
    path = result_path("runs") / f"l4_{domain}_geokgraph.jsonl"
    if not path.exists():
        return {}
    for rec in read_jsonl(path):
        if rec.get("question_id") == qid:
            return rec
    return {}


def _score(qid: str, method: str) -> dict:
    domain = qid.split("-")[0]
    path = rq4_results() / f"scores_{domain}_{method}_final.jsonl"
    if not path.exists():
        return {}
    for rec in read_jsonl(path):
        if rec.get("question_id") == qid:
            return rec
    return {}


def build_pack() -> Path:
    gold = {r["question_id"]: r for d in ("D1", "D2", "D3") for r in read_jsonl(rq4_gold() / f"{d}.jsonl")}
    lines = [
        "# RQ5 human audit pack (20 answers)",
        "",
        "Reader scores accuracy 0 / 0.5 / 1 against gold atomic claims.",
        "Do not rescale the three-scenario table from this sheet.",
        "",
    ]
    items = []
    for i, (qid, kind, method) in enumerate(SAMPLE, start=1):
        g = gold.get(qid, {})
        p = _pred(qid, kind, method)
        sc = _score(qid, method if kind in ("s1", "s2", "s3") else "geokgraph")
        v = _l4(qid) if kind == "s3" else {}
        claims = "\n".join(f"  {j}. {c}" for j, c in enumerate(g.get("atomic_claims") or [], 1))
        delivered = v.get("delivered")
        note = ""
        if kind == "s3":
            note = f"L4 delivered={delivered} reason={v.get('reason')}"
        lines += [
            f"## {i}. {qid} · {kind} · {g.get('question_type','')}",
            f"*Why sampled:* {kind}",
            "",
            f"**Question:** {g.get('question','')}",
            "",
            f"**Gold claims:**\n{claims}",
            "",
            f"**System answer ({kind}):**",
            (p.get("answer") or "(empty / abstain)")[:2000],
            "",
            f"**LLM judge (RQ4 if S1/S2):** acc={sc.get('accuracy')} faith={sc.get('faithfulness')}",
            f"**{note}**" if note else "",
            "",
            "**Human score (0 / 0.5 / 1):**",
            "",
            "---",
            "",
        ]
        items.append({"question_id": qid, "kind": kind, "method": method, "llm_acc": sc.get("accuracy")})
    out = result_path("manifest", "rq5_human_audit_pack.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    (result_path("manifest", "rq5_human_audit_index.json")).write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"Audit pack -> {out}")
    return out


if __name__ == "__main__":
    build_pack()
