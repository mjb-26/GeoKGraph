"""Evidence-only L4 verify/abstain. No gold. No repair."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.cascade_paths import prediction_path, rq4_processed, rq4_results
from scripts.llm_client import chat, load_paper_env
from scripts.utils import REPO_ROOT, read_jsonl, result_path

VERIFY_PROMPT = """You verify whether an answer is supported by retrieved evidence ONLY.
Do not use outside knowledge. Do not use a gold answer. You are not given one.

QUESTION: {question}

EVIDENCE:
{evidence}

SYSTEM ANSWER:
{answer}

Split the system answer into atomic claims. For each claim score SUPPORT 0, 0.5, or 1
using only the evidence. 0 = unsupported or contradicted; 0.5 = partial; 1 = fully supported.
Respond exactly:
CLAIM: <text> | SUPPORT: 0|0.5|1 | CONTRADICTION: yes|no
CONFIDENCE: <0.0-1.0>
"""


def parse_verify(text: str) -> tuple[list[dict], float]:
    claims = []
    conf = 0.5
    for line in (text or "").splitlines():
        u = line.strip()
        if u.startswith("CLAIM:"):
            try:
                body, rest = u[6:].split("|", 1)
                parts = [p.strip() for p in rest.split("|")]
                if not body.strip() or len(parts) != 2 or not parts[0].startswith("SUPPORT:"):
                    raise ValueError("Invalid verification claim")
                sup = float(parts[0].split(":", 1)[1])
                if sup not in (0, 0.5, 1) or parts[1].lower() not in ("contradiction: yes", "contradiction: no"):
                    raise ValueError("Invalid verification judgment")
                contrad = parts[1].lower().endswith("yes")
                claims.append({"claim": body.strip(), "support": sup, "contradiction": contrad})
            except ValueError:
                return [], 0.0
        elif u.startswith("CONFIDENCE:"):
            try:
                conf = max(0.0, min(1.0, float(u.split(":", 1)[1].strip())))
            except ValueError:
                pass
    return claims, conf


def load_chunk_text(domain: str) -> dict[str, str]:
    path = rq4_processed() / domain / f"chunks_{domain}.jsonl"
    out = {}
    if not path.exists():
        return out
    for rec in read_jsonl(path):
        out[rec["chunk_id"]] = rec.get("text") or ""
    return out


def evidence_from_pred(pred: dict, chunk_text: dict[str, str]) -> str:
    trace = pred.get("retrieval_trace") or {}
    items = trace.get("chunk_evidence") or []
    if items:
        blocks = [f"[{it.get('id')}]\n{(it.get('text') or '')[:1200]}" for it in items[:20] if (it.get("text") or "").strip()]
        if blocks:
            return "\n\n".join(blocks)
    cids = pred.get("citations") or trace.get("chunks") or []
    blocks = []
    for cid in cids[:20]:
        if isinstance(cid, dict):
            cid = cid.get("chunk_id") or cid.get("citation_id") or ""
        text = chunk_text.get(str(cid), "")
        if text:
            blocks.append(f"[{cid}]\n{text[:1200]}")
    return "\n\n".join(blocks)


def verify_one(pred: dict, chunk_text: dict[str, str]) -> dict:
    evidence = evidence_from_pred(pred, chunk_text)
    answer = (pred.get("answer") or "").strip()
    if not evidence or not answer:
        return {
            "question_id": pred["question_id"],
            "domain": pred.get("domain"),
            "method": pred.get("method"),
            "delivered": False,
            "policy": "evidence-v2",
            "reason": "no_retrieved_evidence" if not evidence else "empty_answer",
            "claims": [{"claim": answer[:200] or "(empty)", "support": 0.0, "contradiction": False}],
            "confidence": 1.0,
            "used_gold": False,
        }
    prompt = VERIFY_PROMPT.format(
        question=pred.get("question") or "",
        evidence=evidence[:12000],
        answer=answer,
    )
    try:
        raw = chat(
            prompt,
            system="You verify claims against evidence only. Never use gold or world knowledge.",
            max_tokens=700,
        )
        claims, conf = parse_verify(raw)
        if not claims:
            raise ValueError("Invalid verifier output")
    except Exception as exc:  # noqa: BLE001
        claims, conf = [], 0.0
        return {
            "question_id": pred["question_id"],
            "domain": pred.get("domain"),
            "method": pred.get("method"),
            "delivered": False,
            "policy": "evidence-v2",
            "reason": f"verify_failed:{exc}",
            "claims": [],
            "confidence": 0.0,
            "used_gold": False,
        }
    unsupported = any(c["support"] == 0.0 or c["contradiction"] for c in claims)
    return {
        "question_id": pred["question_id"],
        "domain": pred.get("domain"),
        "method": pred.get("method"),
        "delivered": not unsupported,
        "policy": "evidence-v2",
        "reason": "unsupported_claim" if unsupported else "ok",
        "claims": claims,
        "confidence": conf,
        "used_gold": False,
        "n_claims": len(claims),
        "n_unsupported": sum(1 for c in claims if c["support"] == 0.0),
    }


def write_s3(verdicts: list[dict], preds: list[dict], out: Path) -> None:
    by_id = {p["question_id"]: p for p in preds}
    records = []
    for v in verdicts:
        src = by_id.get(v["question_id"], {})
        rec = dict(src)
        rec["method"] = "geokgraph_l4"
        rec["l4"] = {
            "delivered": v["delivered"],
            "reason": v["reason"],
            "n_unsupported": v.get("n_unsupported"),
            "used_gold": False,
        }
        if not v["delivered"]:
            rec["answer"] = ""
            rec["error"] = f"l4_abstain:{v['reason']}"
        records.append(rec)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_file(pred_path: Path, out_path: Path, s3_path: Path | None, domain_hint: str | None) -> None:
    preds = read_jsonl(pred_path)
    if not preds:
        print(f"skip empty {pred_path}")
        return
    cache: dict[str, dict[str, str]] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for pred in preds:
            qid = pred["question_id"]
            domain = pred.get("domain") or domain_hint or qid.split("-")[0]
            if domain not in cache:
                cache[domain] = load_chunk_text(domain)
            verdict = verify_one(pred, cache[domain])
            out.write(json.dumps(verdict, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  {qid} delivered={verdict['delivered']} {verdict['reason']}", flush=True)
    tmp.replace(out_path)
    verdicts = read_jsonl(out_path)
    if s3_path:
        write_s3(verdicts, preds, s3_path)
        print(f"S3 predictions -> {s3_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["s1", "s2", "cascade", "all"], default="all")
    args, _ = ap.parse_known_args()
    load_paper_env()
    rq4 = rq4_results()
    out_dir = result_path("runs")
    tasks = []
    if args.target in ("s1", "all"):
        for domain in ("D1", "D2", "D3"):
            tasks.append(
                (
                    rq4 / f"{domain}_geokgraph_final.jsonl",
                    out_dir / f"l4_{domain}_geokgraph.jsonl",
                    out_dir / f"{domain}_s3_l4_cascade.jsonl",
                    domain,
                )
            )
    if args.target in ("s2", "all"):
        for domain in ("D1", "D2", "D3"):
            tasks.append(
                (
                    rq4 / f"{domain}_llm_only_final.jsonl",
                    out_dir / f"l4_{domain}_llm_only.jsonl",
                    out_dir / f"{domain}_s2_l4_cascade.jsonl",
                    domain,
                )
            )
    if args.target in ("cascade", "all"):
        p = prediction_path("D1", "l1_l2_l3", "cascade")
        if p.exists():
            tasks.append(
                (
                    p,
                    out_dir / "l4_D1_l1_l2_l3.jsonl",
                    out_dir / "D1_l1_l2_l3_l4_cascade.jsonl",
                    "D1",
                )
            )
    for pred, out, s3, domain in tasks:
        if not pred.exists():
            print(f"missing {pred}")
            continue
        print(f"L4 {pred.name}")
        run_file(pred, out, s3, domain)


if __name__ == "__main__":
    main()
