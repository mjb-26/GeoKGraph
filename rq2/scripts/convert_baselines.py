"""Convert AutoSchemaKG / OntoGen native output to canonical RQ2 artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

from scripts.domain_paths import (
    DOMAIN_IDS,
    artifact_path,
    askg_run_dir,
    chunks_path,
    ontogen_run_dir,
    seed_json,
)
from scripts.utils import read_jsonl

RQ2 = Path(__file__).resolve().parents[1]


def load_seed_labels(domain: str) -> set[str]:
    seed = json.loads(seed_json(domain).read_text(encoding="utf-8"))
    labels = set()
    for concept in seed["concepts"]:
        for text in (concept.get("label_zh"), concept.get("label_en"), concept.get("label")):
            if text:
                labels.add(text.strip().lower())
    return labels


def convert_autoschemakg(domain: str, n_concepts: int, n_relations: int) -> None:
    out_dir = askg_run_dir(domain) / "output" / "kg_extraction"
    files = sorted(out_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no AutoSchemaKG extraction output in {out_dir}")
    recs = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                recs.append(json.loads(line))
    print(f"{domain} AutoSchemaKG: {len(recs)} extracted chunks")

    ent_support: dict[str, set[str]] = defaultdict(set)
    rel_support: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for rec in recs:
        cid = rec["id"]
        for triple in rec.get("entity_relation_dict") or []:
            head, rel, tail = triple.get("Head"), triple.get("Relation"), triple.get("Tail")
            if head:
                ent_support[head.strip().lower()].add(cid)
            if tail:
                ent_support[tail.strip().lower()].add(cid)
            if head and rel and tail:
                rel_support[(head.strip(), rel.strip(), tail.strip())].add(cid)

    seed_labels = load_seed_labels(domain)
    new_ents = [(e, s) for e, s in ent_support.items() if e not in seed_labels and len(e) > 2]
    new_ents.sort(key=lambda item: -len(item[1]))

    idx = 1
    out = []
    for entity, support in new_ents[:n_concepts]:
        out.append({
            "artifact_id": f"ONT-{domain}-ASKG-{idx:04d}",
            "domain": domain,
            "method": "AutoSchemaKG",
            "artifact_type": "concept",
            "label_en": entity,
            "label_zh": None,
            "parent_concept": None,
            "source": None,
            "target": None,
            "relation_type": None,
            "statement": None,
            "support_chunks": sorted(support)[:5],
            "expert_accept": None,
            "redundant_with": None,
            "hierarchy_valid": None,
        })
        idx += 1
    for (head, rel, tail), support in sorted(rel_support.items(), key=lambda item: -len(item[1]))[:n_relations]:
        out.append({
            "artifact_id": f"ONT-{domain}-ASKG-{idx:04d}",
            "domain": domain,
            "method": "AutoSchemaKG",
            "artifact_type": "relation",
            "label_en": None,
            "label_zh": None,
            "parent_concept": None,
            "source": head,
            "target": tail,
            "relation_type": rel,
            "statement": None,
            "support_chunks": sorted(support)[:5],
            "expert_accept": None,
            "redundant_with": None,
            "hierarchy_valid": None,
        })
        idx += 1

    out_path = artifact_path(domain, "ontology_autoschemakg.jsonl")
    with open(out_path, "w", encoding="utf-8") as handle:
        for rec in out:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(out)} artifacts to {out_path}")


def convert_ontogen(domain: str, n_concepts: int) -> None:
    run_dir = ontogen_run_dir(domain)
    tax_dirs = sorted(run_dir.glob("taxonomy_sc*"))
    if not tax_dirs:
        raise FileNotFoundError(f"no OntoGen taxonomy dir in {run_dir}")
    trees = sorted(tax_dirs[-1].glob("tree_*.pkl"))
    if not trees:
        raise FileNotFoundError(f"no tree pickles in {tax_dirs[-1]}")

    sys.path.insert(0, str(RQ2 / "external" / "ontogen" / "src" / "OntoGen"))
    tree = pickle.load(open(trees[-1], "rb"))
    wordmaps = sorted(tax_dirs[-1].glob("wordmap_*.pkl"))
    wordmap = pickle.load(open(wordmaps[-1], "rb")) if wordmaps else {}

    term_docs: dict[str, set[str]] = defaultdict(set)
    for path in sorted((run_dir / "txts").glob("*.terms.csv")):
        title = path.name[: -len(".terms.csv")]
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if row:
                    term_docs[row[0].strip()].add(title)

    doc_chunks: dict[str, list[str]] = defaultdict(list)
    for rec in read_jsonl(chunks_path(domain)):
        doc_chunks[rec["doc_id"]].append(rec["chunk_id"])

    def support(term: str) -> list[str]:
        ids = []
        for doc in sorted(term_docs.get(term, [])):
            ids.extend(doc_chunks.get(doc, [])[:3])
        return ids[:5]

    edges, nodes = [], set()

    def walk(node, parent_label):
        label = node.synonyms[0]
        if parent_label is not None:
            edges.append((label, parent_label))
        nodes.add(label)
        for child in node.children:
            walk(child, label)

    for child in tree.children:
        walk(child, None)

    for key in wordmap:
        label = key.strip() if isinstance(key, str) else ""
        if label:
            nodes.add(label)

    seed_labels = load_seed_labels(domain)
    tree_labels = sorted(n for n in nodes if any(n == src or n == parent for src, parent in edges))
    extra = sorted(nodes - set(tree_labels))
    ranked_nodes = tree_labels + extra
    if len(ranked_nodes) > n_concepts:
        ranked_nodes = ranked_nodes[:n_concepts]
    kept = set(ranked_nodes)
    kept_edges = [(src, parent) for src, parent in edges if src in kept and parent in kept]

    idx = 1
    out = []
    for label in ranked_nodes:
        out.append({
            "artifact_id": f"ONT-{domain}-OTG-{idx:04d}",
            "domain": domain,
            "method": "OntoGen",
            "artifact_type": "concept",
            "label_en": label,
            "label_zh": None,
            "parent_concept": next((parent for src, parent in kept_edges if src == label), None),
            "source": None,
            "target": None,
            "relation_type": None,
            "statement": None,
            "support_chunks": support(label),
            "expert_accept": None,
            "redundant_with": label.lower() if label.lower() in seed_labels else None,
            "hierarchy_valid": None,
        })
        idx += 1
    for src, parent in kept_edges:
        out.append({
            "artifact_id": f"ONT-{domain}-OTG-{idx:04d}",
            "domain": domain,
            "method": "OntoGen",
            "artifact_type": "relation",
            "label_en": None,
            "label_zh": None,
            "parent_concept": None,
            "source": src,
            "target": parent,
            "relation_type": "is-a",
            "statement": None,
            "support_chunks": support(src),
            "expert_accept": None,
            "redundant_with": None,
            "hierarchy_valid": True,
        })
        idx += 1

    out_path = artifact_path(domain, "ontology_ontogen.jsonl")
    with open(out_path, "w", encoding="utf-8") as handle:
        for rec in out:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"Wrote {len(out)} artifacts ({len(ranked_nodes)} concepts, "
        f"{len(kept_edges)} relations) to {out_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=DOMAIN_IDS)
    parser.add_argument("--method", required=True, choices=["autoschemakg", "ontogen"])
    parser.add_argument("--n-concepts", type=int, default=120)
    parser.add_argument("--n-relations", type=int, default=60)
    args = parser.parse_args()
    if args.method == "autoschemakg":
        convert_autoschemakg(args.domain, args.n_concepts, args.n_relations)
    else:
        convert_ontogen(args.domain, args.n_concepts)


if __name__ == "__main__":
    main()
