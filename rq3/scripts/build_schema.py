"""Construct a domain-specific extraction schema."""
from __future__ import annotations

import argparse
import json
import shutil

from scripts.domain_paths import (
    DOMAIN_IDS,
    ontology_path,
    require_domain,
    schema_attributes_path,
    schema_relations_path,
)
from scripts.utils import REPO_ROOT

TAXONOMY_RELATIONS = {
    "has subclass",
    "hassubclass",
    "has_subclass",
    "has subclass of",
    "is a subclass of",
    "is-a",
    "is_a",
    "isa",
    "is a type of",
    "type of",
    "subclass of",
    "subclassof",
}


def _is_taxonomy(rel: str) -> bool:
    return (rel or "").casefold().replace("-", " ").replace("_", " ").strip() in {
        "has subclass",
        "hassubclass",
        "is a subclass of",
        "is a",
        "isa",
        "is a type of",
        "type of",
        "subclass of",
        "subclassof",
    }


def _copy_d2() -> tuple[int, int]:
    dest_attr = schema_attributes_path("D2")
    dest_rel = schema_relations_path("D2")
    if dest_attr.exists() and dest_rel.exists():
        attrs = json.loads(dest_attr.read_text(encoding="utf-8"))
        rels = json.loads(dest_rel.read_text(encoding="utf-8"))
        print(f"D2 frozen schema kept: {len(attrs)} types, {len(rels)} patterns")
        return len(attrs), len(rels)
    inst = (
        REPO_ROOT
        / "Instance_developer"
        / "knowledgeextraction-develop"
        / "schema"
        / "全球铜金矿床"
    )
    src_attr = inst / "全球铜金矿床_本体属性对.json"
    src_rel = inst / "全球铜金矿床_关系.json"
    shutil.copy2(src_attr, dest_attr)
    shutil.copy2(src_rel, dest_rel)
    attrs = json.loads(dest_attr.read_text(encoding="utf-8"))
    rels = json.loads(dest_rel.read_text(encoding="utf-8"))
    print(f"D2 copied schema: {len(attrs)} types, {len(rels)} patterns")
    return len(attrs), len(rels)


def _derive(domain: str) -> tuple[int, int]:
    ont = json.loads(ontology_path(domain).read_text(encoding="utf-8"))
    label_by_id = {c["id"]: c.get("label", "").strip() for c in ont.get("concepts", [])}
    attrs = [{"本体": lab, "本体属性": {}} for lab in label_by_id.values() if lab]
    seen: set[tuple[str, str, str]] = set()
    rels = []
    dropped = 0
    for r in ont.get("relations", []):
        rel = str(r.get("type") or r.get("relation") or "").strip()
        if not rel or _is_taxonomy(rel):
            dropped += 1
            continue
        head = label_by_id.get(r.get("source"), "")
        tail = label_by_id.get(r.get("target"), "")
        if not head or not tail:
            continue
        key = (head, rel, tail)
        if key in seen:
            continue
        seen.add(key)
        rels.append({"本体A": head, "关系": rel, "本体B": tail})
    schema_attributes_path(domain).write_text(
        json.dumps(attrs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    schema_relations_path(domain).write_text(
        json.dumps(rels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{domain} derived schema: {len(attrs)} types, {len(rels)} patterns "
        f"(dropped {dropped} taxonomic / empty edges)"
    )
    return len(attrs), len(rels)


def build_domain(domain: str) -> tuple[int, int]:
    domain = require_domain(domain)
    schema_attributes_path(domain).parent.mkdir(parents=True, exist_ok=True)
    if domain == "D2":
        return _copy_d2()
    return _derive(domain)


def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze per-domain extraction schemas.")
    ap.add_argument("--domain", default="all", help="D1|D2|D3|all")
    args = ap.parse_args()
    domains = DOMAIN_IDS if args.domain == "all" else [require_domain(args.domain)]
    for domain in domains:
        build_domain(domain)


if __name__ == "__main__":
    main()
