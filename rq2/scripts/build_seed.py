"""Build DX_seed.json from an RQ1 Neo4j ontology export."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scripts.utils import REPO_ROOT, global_config

_EN_GLOSS = re.compile(r"[（(]([^（）()]*[A-Za-z][^（）()]*)[)）]")


def split_label(label: str) -> tuple[str, str]:
    has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in label)
    match = _EN_GLOSS.search(label)
    en = match.group(1).strip() if match else ("" if has_zh else label)
    zh = label if has_zh else ""
    return zh, en


def build_seed(ontology_path: Path, domain: str, source: str) -> dict:
    raw = json.loads(ontology_path.read_text(encoding="utf-8"))
    concepts = []
    for concept in raw["concepts"]:
        label = concept["label"]
        zh, en = split_label(label)
        concepts.append(
            {
                "id": concept["id"],
                "label": label,
                "label_zh": zh,
                "label_en": en,
                "aliases": concept.get("aliases", []),
                "depth": concept.get("depth"),
            }
        )
    relations = [
        {
            "source": rel["source"],
            "target": rel["target"],
            "type": rel["type"],
        }
        for rel in raw["relations"]
    ]
    return {
        "domain": domain,
        "source": source,
        "concepts": concepts,
        "relations": relations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RQ2 seed JSON from RQ1 ontology export.")
    parser.add_argument("--domain", choices=["D1", "D2", "D3"], required=True)
    parser.add_argument(
        "--output",
        default=None,
        help="Default: data/gold/ontology/seed/DX_seed.json",
    )
    args = parser.parse_args()

    cfg = global_config()
    domain_cfg = cfg["domains"][args.domain]
    rq1_processed = (REPO_ROOT / domain_cfg["rq1_processed"]).resolve()
    ontology_path = rq1_processed / f"ontology_{args.domain}.json"
    if not ontology_path.is_file():
        raise FileNotFoundError(ontology_path)

    source = (
        f"Neo4j {domain_cfg['neo4j_label']} "
        f"(read-only export from {ontology_path})"
    )
    seed = build_seed(ontology_path, args.domain, source)

    out_path = (
        Path(args.output)
        if args.output
        else REPO_ROOT / "data" / "gold" / "ontology" / "seed" / f"{args.domain}_seed.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(seed, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"{args.domain}: wrote {len(seed['concepts'])} concepts / "
        f"{len(seed['relations'])} relations -> {out_path}"
    )


if __name__ == "__main__":
    main()
