"""Derive silver relevance labels from the corpus and ontology."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_queries import load_concept_aliases, surface_forms  # noqa: E402
from utils import domain_gold_dir, domain_processed_dir  # noqa: E402

DUMP_RE = re.compile(
    r"(reference|bibliograph|preamble|acknowledg|competing interest|"
    r"article info|article history|keywords|funding|author contribution|"
    r"supplementary data|data availability|ethics|conflict of interest)",
    re.I,
)


def is_dump_section(section: str | None) -> bool:
    s = (section or "").strip()
    if not s:
        return False
    if s.lower() in {"preamble", "references", "keywords:"}:
        return True
    return bool(DUMP_RE.search(s))


def chunk_mentions(text: str, forms: list[str]) -> bool:
    if not forms or not text:
        return False
    t = text
    tl = t.lower()
    for f in forms:
        if re.search(r"[一-鿿]", f):
            if f in t:
                return True
        else:
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(f.lower()) + r"(?![A-Za-z0-9])", tl):
                return True
    return False


def load_run(path: Path, depth: int) -> dict[str, list[str]]:
    run: dict[str, list[str]] = defaultdict(list)
    if not path.exists():
        return run
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = rec["query_id"]
            if len(run[qid]) < depth:
                run[qid].append(rec["chunk_id"])
    return run


def run(domain: str) -> None:
    DX = domain.upper()
    gold = domain_gold_dir(DX)
    proc = domain_processed_dir(DX)
    queries_f = gold / f"queries_{DX}_eval.jsonl"
    chunks_f = proc / f"chunks_{DX}.jsonl"
    if not queries_f.exists():
        raise FileNotFoundError(queries_f)

    queries = [json.loads(l) for l in queries_f.read_text(encoding="utf-8").splitlines() if l.strip()]
    aliases = load_concept_aliases(proc, DX)

    chunks = []
    with chunks_f.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(json.loads(line))
    print(f"[{DX}] queries={len(queries)} chunks={len(chunks)}")

    n_pos = n_cer = n_dump = 0
    out_f = gold / f"retrieval_{DX}_silver.jsonl"
    with out_f.open("w", encoding="utf-8") as fh:
        for q in queries:
            forms = surface_forms(q, aliases.get(q["concept_id"], []))
            for ch in chunks:
                if not chunk_mentions(ch.get("text", ""), forms):
                    continue
                rel = 1 if is_dump_section(ch.get("section")) else 2
                if rel == 1:
                    n_dump += 1
                else:
                    n_cer += 1
                n_pos += 1
                rec = {
                    "query_id": q["query_id"],
                    "domain": DX,
                    "concept_id": q["concept_id"],
                    "concept_label": q.get("concept_label", q.get("query_text", "")),
                    "chunk_id": ch["chunk_id"],
                    "relevance": rel,
                    "annotator": "silver_mention",
                    "section": ch.get("section"),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[{DX}] silver positives={n_pos}  CER(>=2)={n_cer}  dump-capped(1)={n_dump}")
    print(f"[{DX}] wrote {out_f}")

    runs_dir = Path("results/runs") / DX
    method_files = {
        "bm25": runs_dir / "run_bm25.jsonl",
        "dense": runs_dir / "run_dense.jsonl",
        "hybrid_rerank": runs_dir / "run_hybrid_rerank.jsonl",
        "ograg": runs_dir / "run_ograg.jsonl",
    }
    grades: dict[tuple[str, str], int] = {}
    with out_f.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            grades[(rec["query_id"], rec["chunk_id"])] = rec["relevance"]

    pooled: dict[str, set[str]] = defaultdict(set)
    method_hits: dict[str, dict[str, list[str]]] = {}
    for name, path in method_files.items():
        run_map = load_run(path, depth=20)
        method_hits[name] = run_map
        for qid, cids in run_map.items():
            pooled[qid].update(cids)

    pool_f = gold / f"retrieval_pool_{DX}_eval.jsonl"
    n_pairs = 0
    n_unlabeled_in_pool = 0
    with pool_f.open("w", encoding="utf-8") as fh:
        q_by_id = {q["query_id"]: q for q in queries}
        for qid in sorted(pooled):
            q = q_by_id.get(qid, {"query_id": qid, "domain": DX, "concept_id": ""})
            for cid in sorted(pooled[qid]):
                sources = [m for m, run_map in method_hits.items() if cid in run_map.get(qid, [])]
                rel = grades.get((qid, cid), 0)
                if (qid, cid) not in grades:
                    n_unlabeled_in_pool += 1
                fh.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "domain": DX,
                            "concept_id": q.get("concept_id"),
                            "concept_label": q.get("concept_label", q.get("query_text", "")),
                            "chunk_id": cid,
                            "retrieved_by": sources,
                            "relevance": rel,
                            "annotator": "silver_mention",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_pairs += 1
    print(f"[{DX}] pool pairs={n_pairs} unlabeled_in_pool(grade 0)={n_unlabeled_in_pool} -> {pool_f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["D1", "D2", "D3", "d1", "d2", "d3"])
    args = parser.parse_args()
    run(args.domain.upper())


if __name__ == "__main__":
    main()
