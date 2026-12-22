"""Shared prediction records and prompts for RQ4 in-repo methods."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.utils import read_jsonl

SYSTEM_QA = (
    "You are a geoscience research assistant. Answer using ONLY the evidence "
    "provided below. Be concise (a few sentences). If the evidence does not "
    "contain the answer, say you cannot determine it from the retrieved evidence. "
    "Do not invent facts, numbers, or citations."
)

SYSTEM_LLM_ONLY = (
    "You are a geoscience research assistant. Answer from your own knowledge. "
    "Be concise (a few sentences). Do not invent citations or document IDs. "
    "If you are uncertain, say so."
)


def load_questions(path: Path, domain: str | None = None) -> list[dict]:
    records = read_jsonl(path) if path.is_file() else []
    if path.is_dir():
        for file in sorted(path.glob("*.jsonl")):
            records.extend(read_jsonl(file))
    if domain:
        records = [r for r in records if r.get("domain") == domain]
    return records


def prediction_record(
    question: dict,
    method: str,
    answer: str,
    citations: list[str],
    latency_s: float,
    retrieval_trace: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict:
    return {
        "question_id": question["question_id"],
        "domain": question.get("domain", ""),
        "method": method,
        "question_type": question.get("question_type", ""),
        "question": question.get("question", ""),
        "answer": answer or "",
        "citations": citations,
        "latency_s": round(latency_s, 2) if latency_s is not None else None,
        "retrieval_trace": retrieval_trace or {"chunks": [], "triples": [], "concepts": []},
        "error": error,
    }


def format_chunks(hits, max_chars: int = 1800) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        text = (h.text or "").strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        blocks.append(f"[{i}] chunk_id={h.item_id}\n{text}")
    return "\n\n".join(blocks) if blocks else "(no chunks retrieved)"


def format_triples(hits, max_n: int = 20) -> str:
    lines = []
    for h in hits[:max_n]:
        lines.append(f"- {h.item_id}: {h.text}")
    return "\n".join(lines) if lines else "(no triples retrieved)"


def format_concepts(hits) -> str:
    if not hits:
        return "(no matching ontology concepts)"
    return ", ".join(f"{h.item_id}:{h.text}" for h in hits)


def already_done(
    path: Path, gold_questions: dict[str, str] | None = None
) -> set[str]:
    """IDs already predicted. If gold_questions is given, an ID counts as
    done only when the stored question text matches the current gold.

    Same IDs with different wording (retired D2 pilot vs frozen gold) must
    not resume. Stale files fail loudly so they get moved aside.
    """
    if not path.exists():
        return set()
    done: set[str] = set()
    stale: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = rec.get("question_id")
            if not qid:
                continue
            if gold_questions is None:
                done.add(qid)
                continue
            gq = gold_questions.get(qid)
            if gq is None:
                continue
            stored = (rec.get("question") or "").strip()
            if stored != gq.strip():
                stale.append(qid)
                continue
            done.add(qid)
    if stale:
        sample = stale[0]
        raise SystemExit(
            f"{path} has {len(stale)} question_id(s) whose stored question "
            f"does not match the current gold (e.g. {sample}). Move this file "
            "aside before --tag final so a retired gold cannot resume."
        )
    return done
