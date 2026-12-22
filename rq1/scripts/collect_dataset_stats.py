"""Calculate domain statistics from processed records."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.utils import (
    data_path,
    domain_processed_dir,
    global_config,
    read_jsonl,
    result_path,
)


DOMAIN_ORDER = ["D1", "D2", "D3"]


def _domain_label(domain_id: str, cfg: dict) -> str:
    name = cfg["domains"][domain_id]["name"]
    return f"{domain_id} -- {name}"


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _count_docs_chunks() -> Dict[str, Dict[str, Optional[int]]]:
    counts = {d: {"Docs": None, "Chunks": None} for d in DOMAIN_ORDER}
    docs_path = data_path("processed", "documents.jsonl")
    chunks_path = data_path("processed", "chunks.jsonl")

    if docs_path.exists():
        docs = read_jsonl(docs_path)
        c = Counter(r.get("domain") for r in docs)
        for d in DOMAIN_ORDER:
            if d in c:
                counts[d]["Docs"] = int(c[d])

    for d in DOMAIN_ORDER:
        if counts[d]["Docs"] is None:
            p_dir = domain_processed_dir(d)
            for cand in [f"documents_{d}.jsonl", "documents.jsonl"]:
                if (p_dir / cand).exists():
                    counts[d]["Docs"] = len(read_jsonl(p_dir / cand))
                    break

    if chunks_path.exists():
        chunks = read_jsonl(chunks_path)
        c = Counter(r.get("domain") for r in chunks)
        for d in DOMAIN_ORDER:
            if d in c:
                counts[d]["Chunks"] = int(c[d])

    for d in DOMAIN_ORDER:
        if counts[d]["Chunks"] is None:
            p_dir = domain_processed_dir(d)
            for cand in [f"chunks_{d}.jsonl", "chunks.jsonl"]:
                if (p_dir / cand).exists():
                    counts[d]["Chunks"] = len(read_jsonl(p_dir / cand))
                    break

    return counts


def _ontology_counts(domain_id: str) -> Dict[str, Optional[int]]:
    """Count ontology concepts/relations for a domain."""
    p_dir = domain_processed_dir(domain_id)
    candidates = [
        p_dir / f"ontology_{domain_id}.json",
        p_dir / "ontology.json",
        data_path("processed", f"ontology_{domain_id}.json"),
        data_path("processed", "ontology.json"),
    ]
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        return {"Ontology Concepts": None, "Ontology Relations": None}

    onto = _load_json(path)
    if onto is None:
        return {"Ontology Concepts": None, "Ontology Relations": None}

    concepts = onto.get("concepts", [])
    relations = onto.get("relations", [])
    if "domain" not in (concepts[0] if concepts and isinstance(concepts[0], dict) else {}):
        return {
            "Ontology Concepts": len(concepts),
            "Ontology Relations": len(relations),
        }

    concepts_d = [c for c in concepts if c.get("domain") == domain_id]
    concept_ids = {c["id"] for c in concepts_d}
    relations_d = [
        r
        for r in relations
        if r.get("domain") == domain_id
        or (r.get("source") in concept_ids and r.get("target") in concept_ids)
    ]
    return {
        "Ontology Concepts": len(concepts_d),
        "Ontology Relations": len(relations_d),
    }


def _instance_counts(domain_id: str) -> Dict[str, Optional[int]]:
    p_dir = domain_processed_dir(domain_id)
    candidates = [
        p_dir / f"instance_graph_{domain_id}.json",
        p_dir / "instance_graph.json",
        data_path("processed", f"instance_graph_{domain_id}.json"),
        data_path("processed", "instance_graph.json"),
    ]
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        return {"Instance Entities": None, "Instance Relations": None}

    graph = _load_json(path)
    if graph is None:
        return {"Instance Entities": None, "Instance Relations": None}

    entities = graph.get("entities", graph.get("nodes", []))
    relations = graph.get("relations", graph.get("edges", []))
    if "domain" not in (entities[0] if entities and isinstance(entities[0], dict) else {}):
        return {
            "Instance Entities": len(entities),
            "Instance Relations": len(relations),
        }

    entities_d = [e for e in entities if e.get("domain") == domain_id]
    entity_ids = {e.get("id") for e in entities_d}
    relations_d = [
        r
        for r in relations
        if r.get("domain") == domain_id
        or (r.get("source") in entity_ids and r.get("target") in entity_ids)
    ]
    return {
        "Instance Entities": len(entities_d),
        "Instance Relations": len(relations_d),
    }


def _from_manifest() -> Optional[Dict[str, Dict[str, Any]]]:
    manifest = _load_json(data_path("processed", "corpus_manifest.json"))
    if not manifest:
        return None
    out = {}
    for d in DOMAIN_ORDER:
        if d not in manifest:
            continue
        m = manifest[d]
        out[d] = {
            "Docs": m.get("docs", m.get("Docs")),
            "Chunks": m.get("chunks", m.get("Chunks")),
            "Ontology Concepts": m.get("ontology_concepts", m.get("Ontology Concepts")),
            "Ontology Relations": m.get("ontology_relations", m.get("Ontology Relations")),
            "Instance Entities": m.get("instance_entities", m.get("Instance Entities")),
            "Instance Relations": m.get("instance_relations", m.get("Instance Relations")),
        }
    return out or None


def collect_core() -> pd.DataFrame:
    cfg = global_config()

    manifest_counts = _from_manifest()
    doc_chunk = _count_docs_chunks()

    rows = []
    for d in DOMAIN_ORDER:
        row: Dict[str, Any] = {"Dataset Domain": _domain_label(d, cfg)}
        if manifest_counts and d in manifest_counts:
            row.update(manifest_counts[d])
        else:
            row.update(doc_chunk[d])
            row.update(_ontology_counts(d))
            row.update(_instance_counts(d))

        rows.append(row)

    columns = [
        "Dataset Domain",
        "Docs",
        "Chunks",
        "Ontology Concepts",
        "Ontology Relations",
        "Instance Entities",
        "Instance Relations",
    ]
    df = pd.DataFrame(rows)[columns]
    return df.fillna("")


def collect_aux() -> pd.DataFrame:
    """Calculate language and PDF statistics from corpus records."""
    cfg = global_config()

    rows = []
    for domain_id, domain_cfg in cfg["domains"].items():
        zh = en = native = scanned = embedded = figure = ""
        p_dir = domain_processed_dir(domain_id)
        chunks_candidates = [
            p_dir / f"chunks_{domain_id}.jsonl",
            p_dir / "chunks.jsonl",
            data_path("processed", "chunks.jsonl"),
        ]
        docs_candidates = [
            p_dir / f"documents_{domain_id}.jsonl",
            p_dir / "documents.jsonl",
            data_path("processed", "documents.jsonl"),
        ]

        chunks_path = next((c for c in chunks_candidates if c.exists()), None)
        docs_path = next((d for d in docs_candidates if d.exists()), None)

        if chunks_path:
            chunks = [c for c in read_jsonl(chunks_path) if c.get("domain", domain_id) == domain_id]
            if chunks:
                langs = Counter(c.get("language", "other") for c in chunks)
                n = len(chunks)
                zh = round(100 * langs.get("zh", 0) / n)
                en = round(100 * langs.get("en", 0) / n)
                figure = sum(1 for c in chunks if c.get("figure_derived"))
                embedded = n
        if docs_path:
            docs = [d for d in read_jsonl(docs_path) if d.get("domain", domain_id) == domain_id]
            if docs:
                native = sum(1 for d in docs if d.get("native", True))
                scanned = sum(1 for d in docs if not d.get("native", True))
        rows.append(
            {
                "Dataset": domain_id,
                "Name": domain_cfg["name"],
                "ZH %": zh,
                "EN %": en,
                "Native PDFs": native,
                "Scanned PDFs": scanned,
                "Embedded Chunks": embedded,
                "Figure-derived Chunks": figure,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    core = collect_core()
    aux = collect_aux()

    core.to_csv(result_path("runs", "T_dataset_core.csv"), index=False)
    aux.to_csv(result_path("runs", "T_dataset_aux.csv"), index=False)
    print("Wrote T_dataset_core.csv and T_dataset_aux.csv")
    print(core.to_string(index=False))


if __name__ == "__main__":
    main()
