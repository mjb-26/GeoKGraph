"""D1-scale ontology expansion from degraded L1 chunks. No Valid() gate."""
from __future__ import annotations

import json
import random
from pathlib import Path

from scripts.cascade_paths import condition_dir, link_clean_files
from scripts.llm_client import chat, load_paper_env
from scripts.utils import read_jsonl, write_jsonl

PROMPT = """Propose up to 8 geoscience ontology concepts attested in this noisy text.
Return one concept per line as: LABEL | ALIAS_OR_EMPTY
Use the language of the text. Do not invent deposits or formations not mentioned.
TEXT:
{text}
"""


def expand_d1(src_condition: str = "l1_off", dest_condition: str = "l1_l2", n_chunks: int = 16) -> Path:
    load_paper_env()
    src = condition_dir(src_condition, "D1")
    chunks = read_jsonl(src / "chunks_D1.jsonl")
    rng = random.Random(42)
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    sample = []
    docs = list(by_doc)
    rng.shuffle(docs)
    for doc in docs:
        sample.append(rng.choice(by_doc[doc]))
        if len(sample) >= n_chunks:
            break

    concepts = []
    seen = set()
    audit = []
    for i, chunk in enumerate(sample, start=1):
        text = (chunk.get("text") or "")[:2500]
        try:
            raw = chat(PROMPT.format(text=text), max_tokens=400)
        except Exception as exc:  # noqa: BLE001
            raw = ""
            print(f"  expand {chunk['chunk_id']} failed: {exc}")
        added = 0
        for line in raw.splitlines():
            if "|" not in line:
                continue
            label, _, alias = line.partition("|")
            label = label.strip().lstrip("-").strip()
            alias = alias.strip()
            if len(label) < 2:
                continue
            key = label.lower()
            if key in seen:
                continue
            seen.add(key)
            added += 1
            concepts.append(
                {
                    "id": f"D1-L1L2-{len(concepts)+1:04d}",
                    "label": label,
                    "aliases": [alias] if alias else [],
                    "domain": "D1",
                    "depth": 0,
                    "properties": {
                        "source": "l1_degraded_expansion",
                        "support_chunks": [chunk["chunk_id"]],
                        "valid_gate": False,
                    },
                }
            )
        audit.append({"chunk_id": chunk["chunk_id"], "n_new": added})
        print(f"  [{i}/{len(sample)}] {chunk['chunk_id']} +{added}")

    dest = condition_dir(dest_condition, "D1")
    dest.mkdir(parents=True, exist_ok=True)
    l1 = condition_dir("l1_off", "D1")
    for name in ("chunks_D1.jsonl", "embeddings_D1.parquet", "l1_span_map.jsonl"):
        src_f = l1 / name
        dest_f = dest / name
        if src_f.exists() and not dest_f.exists():
            dest_f.symlink_to(src_f.resolve())
    onto = {"concepts": concepts, "valid_gate": False, "n_seed_chunks": len(sample)}
    (dest / "ontology_D1.json").write_text(json.dumps(onto, ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(dest / "l1l2_expansion_audit.jsonl", audit)
    link_clean_files(
        dest,
        "D1",
        skip={"chunks_D1.jsonl", "embeddings_D1.parquet", "ontology_D1.json"},
    )
    print(f"L1→L2 D1: {len(concepts)} concepts from {len(sample)} degraded chunks -> {dest}")
    return dest


if __name__ == "__main__":
    expand_d1()
