"""Export the D1 graph using read-only Neo4j queries."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import domain_processed_dir, ensure_dir  # noqa: E402

try:
    from neo4j import GraphDatabase
except ImportError:
    raise SystemExit(
        "The 'neo4j' Python driver is not installed. "
        "Install it with: pip install neo4j"
    )

ONTOLOGY_LABEL = "烃源岩0722"
INSTANCE_LABEL = "烃源岩0722_instance"
ONTOLOGY_NAME_PROP = "name"
INSTANCE_NAME_PROP = "name"

# Sanity guard: refuse to run anything that is not a plain read query.
_FORBIDDEN = ("CREATE", "MERGE", "SET ", "DELETE", "REMOVE", "DROP", "CALL {", "dbms", "admin")


def run_read(session, query: str, **params):
    """Execute a read-only query after a safety check."""
    upper = query.upper()
    for bad in _FORBIDDEN:
        if bad in upper:
            raise ValueError(f"Refusing to run non-read-only query containing {bad!r}")
    return list(session.run(query, **params))


def inspect_properties(session, label: str) -> dict:
    rows = run_read(
        session,
        f"MATCH (n:`{label}`) WITH keys(n) AS ks, n LIMIT 200 "
        "UNWIND ks AS k RETURN k AS key, count(*) AS n ORDER BY n DESC",
    )
    return {r["key"]: r["n"] for r in rows}


def compute_depths(session, label: str) -> dict:
    rows = run_read(
        session,
        f"MATCH (a:`{label}`)-[r]->(b:`{label}`) RETURN DISTINCT type(r) AS t",
    )
    rel_types = [r["t"] for r in rows]
    hier = [t for t in rel_types if any(k in t.lower() for k in ("subclass", "is_a", "is-a", "sub", "parent", "type_of", "属于", "继承"))]
    if not hier:
        return {}
    rel = hier[0]
    rows = run_read(
        session,
        f"MATCH p=(root:`{label}`)-[:`{rel}`*0..]->(n:`{label}`) "
        f"WHERE NOT ()-[:`{rel}`]->(root) "
        "RETURN id(n) AS nid, max(length(p)) AS depth",
    )
    return {r["nid"]: r["depth"] for r in rows}


def export_ontology(session) -> dict:
    props = inspect_properties(session, ONTOLOGY_LABEL)
    depths = compute_depths(session, ONTOLOGY_LABEL)

    node_rows = run_read(
        session,
        f"MATCH (n:`{ONTOLOGY_LABEL}`) "
        f"RETURN id(n) AS nid, properties(n) AS props",
    )
    concepts = []
    internal_to_cid: dict[int, str] = {}
    for i, r in enumerate(node_rows, start=1):
        p = r["props"]
        cid = f"D1-C{i:05d}"
        internal_to_cid[r["nid"]] = cid
        label = p.get(ONTOLOGY_NAME_PROP) or p.get("label") or p.get("title") or str(r["nid"])
        aliases = p.get("aliases") or p.get("alias") or []
        if isinstance(aliases, str):
            aliases = [aliases]
        concepts.append(
            {
                "id": cid,
                "label": label,
                "aliases": aliases,
                "domain": "D1",
                "depth": depths.get(r["nid"]),
                "properties": {k: v for k, v in p.items() if isinstance(v, (str, int, float)) and k not in (ONTOLOGY_NAME_PROP,)},
            }
        )

    rel_rows = run_read(
        session,
        f"MATCH (a:`{ONTOLOGY_LABEL}`)-[r]->(b:`{ONTOLOGY_LABEL}`) "
        "RETURN id(a) AS src, id(b) AS dst, type(r) AS t",
    )
    relations = [
        {
            "source": internal_to_cid.get(r["src"]),
            "target": internal_to_cid.get(r["dst"]),
            "type": r["t"],
        }
        for r in rel_rows
        if r["src"] in internal_to_cid and r["dst"] in internal_to_cid
    ]
    return {"concepts": concepts, "relations": relations, "_property_keys": props}


def export_instance(session) -> dict:
    node_rows = run_read(
        session,
        f"MATCH (n:`{INSTANCE_LABEL}`) "
        f"RETURN id(n) AS nid, labels(n) AS labels, properties(n) AS props",
    )
    entities = []
    internal_to_eid: dict[int, str] = {}
    for i, r in enumerate(node_rows, start=1):
        p = r["props"]
        eid = f"D1-E{i:06d}"
        internal_to_eid[r["nid"]] = eid
        label = p.get(INSTANCE_NAME_PROP) or p.get("standardized_name") or p.get("name") or p.get("label") or str(r["nid"])
        aliases = p.get("aliases") or p.get("alias") or []
        if isinstance(aliases, str):
            aliases = [aliases]
        etype = next((l for l in r["labels"] if l != INSTANCE_LABEL), None) or p.get("ontology")
        entities.append(
            {
                "id": eid,
                "label": label,
                "aliases": aliases,
                "type": etype,
                "domain": "D1",
                "properties": {k: v for k, v in p.items() if isinstance(v, (str, int, float)) and k not in (INSTANCE_NAME_PROP, "standardized_name")},
            }
        )

    rel_rows = run_read(
        session,
        f"MATCH (a:`{INSTANCE_LABEL}`)-[r]->(b:`{INSTANCE_LABEL}`) "
        "RETURN id(a) AS src, id(b) AS dst, type(r) AS t",
    )
    relations = [
        {
            "source": internal_to_eid.get(r["src"]),
            "target": internal_to_eid.get(r["dst"]),
            "type": r["t"],
        }
        for r in rel_rows
        if r["src"] in internal_to_eid and r["dst"] in internal_to_eid
    ]
    return {"entities": entities, "relations": relations}


def build_concept_dictionary(ontology: dict) -> list[dict]:
    dict_records = []
    for c in ontology.get("concepts", []):
        dict_records.append(
            {
                "concept_id": c["id"],
                "label": c["label"],
                "aliases": c.get("aliases", []),
                "depth": c.get("depth"),
                "domain": "D1",
            }
        )
    return dict_records


def main() -> None:
    p_dir = domain_processed_dir("D1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--uri",
        default=os.environ.get("NEO4J_URI", "neo4j://localhost:7687"),
        help="Neo4j Bolt URI",
    )
    parser.add_argument(
        "--user",
        default=os.environ.get("NEO4J_USERNAME", "neo4j"),
        help="Neo4j username",
    )
    parser.add_argument(
        "--password",
        default=os.environ.get("NEO4J_PASSWORD", ""),
        help="Neo4j password",
    )
    parser.add_argument(
        "--database",
        default=os.environ.get("NEO4J_DATABASE", "neo4j"),
        help="Neo4j database name",
    )
    parser.add_argument(
        "--out-ontology",
        default=str(p_dir / "ontology_D1.json"),
    )
    parser.add_argument(
        "--out-instance",
        default=str(p_dir / "instance_graph_D1.json"),
    )
    parser.add_argument(
        "--out-concept-dict",
        default=str(p_dir / "concept_dictionary_D1.json"),
    )
    args = parser.parse_args()

    print(f"Connecting (read-only) to {args.uri} [db={args.database}] as {args.user}...")
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    with driver.session(database=args.database) as session:
        print(f"Exporting D1 ontology ({ONTOLOGY_LABEL})...")
        onto = export_ontology(session)
        print(f"  -> {len(onto['concepts'])} concepts, {len(onto['relations'])} relations")

        print(f"Exporting D1 instance graph ({INSTANCE_LABEL})...")
        inst = export_instance(session)
        print(f"  -> {len(inst['entities'])} entities, {len(inst['relations'])} relations")

        cdict = build_concept_dictionary(onto)
        print(f"  -> {len(cdict)} concept dictionary entries")

    driver.close()

    ensure_dir(Path(args.out_ontology).parent)
    with open(args.out_ontology, "w", encoding="utf-8") as f:
        json.dump(onto, f, ensure_ascii=False, indent=2)
    with open(args.out_instance, "w", encoding="utf-8") as f:
        json.dump(inst, f, ensure_ascii=False, indent=2)
    with open(args.out_concept_dict, "w", encoding="utf-8") as f:
        json.dump(cdict, f, ensure_ascii=False, indent=2)

    print(f"Wrote:")
    print(f"  - {args.out_ontology}")
    print(f"  - {args.out_instance}")
    print(f"  - {args.out_concept_dict}")


if __name__ == "__main__":
    main()
