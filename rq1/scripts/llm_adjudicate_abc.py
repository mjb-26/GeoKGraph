"""Generate model judgments for the stratified ABC sample."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from scripts.build_silver_retrieval import chunk_mentions, is_dump_section
from scripts.filter_queries import load_concept_aliases, normalize_label
from scripts.llm_helper import MODEL, chat
from scripts.utils import domain_gold_dir, domain_processed_dir, read_jsonl

SYSTEM = """You are a geoscience expert labeling a paper chunk with ontology concepts.

Rules:
- Choose ONLY from the CANDIDATE list. Never invent IDs.
- Tag a concept only if this chunk's own narrative explicitly names or clearly describes it.
- Do NOT tag bibliographic hits, reference-list titles, keyword dumps, or author addresses.
- Do NOT add a parent concept just because it is broader.
- Prefer specific evidenced concepts. Return at most 8 IDs.
- Cross-language matching is required (English text may match a Chinese label and vice versa).
- If nothing in the candidates is evidenced, return [].
Return ONLY a JSON array of concept IDs."""

PROMPT = """CHUNK (section={section}):
{text}

CANDIDATES (id: label):
{cands}

JSON array of evidenced concept IDs:"""

MAX_TAGS = 8
MAX_CANDS = 40
ID_RE = re.compile(r"D[123]-C\d+")


def parse_ids(text: str, valid: set[str]) -> list[str]:
    m = re.search(r"\[.*\]", text or "", re.DOTALL)
    ids: list[str] = []
    if m:
        try:
            arr = json.loads(m.group(0))
            ids = [str(x) for x in arr if isinstance(x, str)]
        except json.JSONDecodeError:
            ids = ID_RE.findall(text or "")
    else:
        ids = ID_RE.findall(text or "")
    out, seen = [], set()
    for i in ids:
        if i in valid and i not in seen:
            seen.add(i)
            out.append(i)
        if len(out) >= MAX_TAGS:
            break
    return out


def load_channel_map(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if not path.exists():
        return out
    for rec in read_jsonl(path):
        out[rec["chunk_id"]] = list(rec.get("concepts") or [])
    return out


def concept_forms(cid: str, onto_by_id: dict, aliases: dict[str, list[str]]) -> list[str]:
    rec = onto_by_id.get(cid) or {}
    forms = normalize_label(rec.get("label") or "") + list(rec.get("aliases") or []) + list(aliases.get(cid) or [])
    seen, out = set(), []
    for f in forms:
        f = (f or "").strip()
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def label_one(rec: dict, cands: list[dict], model: str) -> list[str]:
    valid = {c["id"] for c in cands}
    if not cands:
        return []
    cand_block = "\n".join(f"{c['id']}: {c.get('label', c['id'])}" for c in cands)
    text = (rec.get("text") or "")[:3500]
    resp = chat(
        PROMPT.format(section=rec.get("section") or "", text=text, cands=cand_block),
        system=SYSTEM,
        max_tokens=256,
        temperature=0.0,
        retries=2,
        timeout=45,
        model=model,
    )
    return parse_ids(resp, valid)


def adjudicate(
    a1: list[str],
    a2: list[str],
    text: str,
    dump: bool,
    onto_by_id: dict,
    aliases: dict[str, list[str]],
) -> list[str]:
    if dump:
        return []
    s1, s2 = list(dict.fromkeys(a1)), list(dict.fromkeys(a2))
    inter = [c for c in s1 if c in set(s2)]
    disagreed = [c for c in s1 + s2 if c not in set(inter)]
    extra = []
    seen = set(inter)
    for c in disagreed:
        if c in seen:
            continue
        if chunk_mentions(text, concept_forms(c, onto_by_id, aliases)):
            extra.append(c)
            seen.add(c)
    gold = (inter + extra)[:MAX_TAGS]
    return gold


def run_domain(domain: str, model_a: str, model_b: str, workers_unused: int = 1) -> None:
    DX = domain.upper()
    gold_dir = domain_gold_dir(DX)
    proc = domain_processed_dir(DX)
    sample_path = gold_dir / f"abc_sample_{DX}.jsonl"
    out_path = gold_dir / f"abc_{DX}_llm_adj.jsonl"
    sample = read_jsonl(sample_path)
    onto = json.loads((proc / f"ontology_{DX}.json").read_text(encoding="utf-8"))
    onto_by_id = {c["id"]: c for c in onto.get("concepts", [])}
    aliases = load_concept_aliases(proc, DX)
    ch_a = load_channel_map(Path(f"results/runs/{DX}/abc_channel_a.jsonl"))
    ch_b = load_channel_map(Path(f"results/runs/{DX}/abc_channel_b.jsonl"))

    done = set()
    if out_path.exists():
        for rec in read_jsonl(out_path):
            if rec.get("adjudicated") is not None and rec.get("annotator_1") is not None:
                done.add(rec["chunk_id"])
    todo = [s for s in sample if s["chunk_id"] not in done]
    print(f"[{DX}] sample={len(sample)} done={len(done)} todo={len(todo)} "
          f"models={model_a} | {model_b}")

    t0 = time.time()
    n_ok = n_err = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for rec in todo:
            cid = rec["chunk_id"]
            dump = bool(rec.get("dump_section") or is_dump_section(rec.get("section")))
            cand_ids = list(dict.fromkeys(ch_a.get(cid, []) + ch_b.get(cid, [])))[:MAX_CANDS]
            cands = [onto_by_id[i] for i in cand_ids if i in onto_by_id]
            try:
                if dump or not cands:
                    a1 = a2 = gold = []
                    skip_reason = "dump" if dump else "no_candidates"
                else:
                    skip_reason = ""
                    a1 = label_one(rec, cands, model_a)
                    if model_b == "lexical_mention":
                        a2 = [
                            i for i in cand_ids
                            if chunk_mentions(rec.get("text") or "", concept_forms(i, onto_by_id, aliases))
                        ][:MAX_TAGS]
                    else:
                        a2 = label_one(rec, cands, model_b)
                    gold = adjudicate(a1, a2, rec.get("text") or "", dump, onto_by_id, aliases)
                row = {
                    "chunk_id": cid,
                    "domain": DX,
                    "language": rec.get("language"),
                    "section": rec.get("section"),
                    "dump_section": dump,
                    "figure_derived": rec.get("figure_derived"),
                    "annotator_1": a1,
                    "annotator_2": a2,
                    "annotator_1_model": model_a,
                    "annotator_2_model": model_b or "lexical_mention",
                    "adjudicated": gold,
                    "gold_concepts": gold,
                    "candidates": cand_ids,
                    "skip_reason": skip_reason,
                    "annotator": "llm_dual_adj",
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                n_ok += 1
                if n_ok % 10 == 0:
                    print(f"  [{DX}] {n_ok}/{len(todo)} ok err={n_err}", flush=True)
            except Exception as e:  # noqa: BLE001
                n_err += 1
                print(f"  [{DX}] error {cid}: {type(e).__name__}: {e}", flush=True)
                if n_err >= 8 and n_ok == 0:
                    raise
    print(f"[{DX}] wrote {n_ok} (err={n_err}) -> {out_path} ({(time.time()-t0)/60:.1f} min)")


def mean_jaccard(path: Path) -> float:
    recs = read_jsonl(path)
    js = []
    for r in recs:
        a, b = set(r.get("annotator_1") or []), set(r.get("annotator_2") or [])
        if not a and not b:
            js.append(1.0)
        else:
            js.append(len(a & b) / len(a | b))
    return sum(js) / len(js) if js else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["D1", "D2", "D3"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    domains = ["D1", "D2", "D3"] if args.all else [args.domain]
    if not domains or domains[0] is None:
        parser.error("pass --domain DX or --all")

    model_a = os.getenv("LLM_MODEL", MODEL)
    model_b = os.getenv("LLM_FALLBACK_MODEL", "minimax/minimax-m3:free")
    print(f"ABC gold annotators: A={model_a}  B={model_b} (no GLM probe)", flush=True)

    for d in domains:
        run_domain(d, model_a, model_b)
        out = domain_gold_dir(d) / f"abc_{d}_llm_adj.jsonl"
        if out.exists():
            print(f"[{d}] mean Jaccard(annotator_1, annotator_2) = {mean_jaccard(out):.3f}")


if __name__ == "__main__":
    main()
