"""Schema validation for RQ3 instance extraction."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.domain_paths import schema_attributes_path, schema_relations_path


class SchemaValidator:
    def __init__(
        self,
        domain: str | None = None,
        relations_path: Path | str | None = None,
        attributes_path: Path | str | None = None,
    ):
        if relations_path is None or attributes_path is None:
            if domain is None:
                raise ValueError("SchemaValidator requires domain= or explicit schema paths")
            relations_path = schema_relations_path(domain)
            attributes_path = schema_attributes_path(domain)
        relations_path = Path(relations_path)
        self.domain = domain
        self.patterns = json.loads(relations_path.read_text(encoding="utf-8"))
        self.pattern_set = {
            (p["本体A"], p["关系"], p["本体B"]) for p in self.patterns
        }
        self.relation_vocab = sorted({p["关系"] for p in self.patterns})
        self.type_vocab = sorted(
            {p["本体A"] for p in self.patterns} | {p["本体B"] for p in self.patterns}
        )
        attributes_path = Path(attributes_path)
        if attributes_path.exists():
            attrs = json.loads(attributes_path.read_text(encoding="utf-8"))
            for a in attrs:
                name = a.get("本体") or a.get("name") or a.get("类型")
                if name and name not in self.type_vocab:
                    self.type_vocab.append(name)
            self.type_vocab.sort()

    def validate_triple(self, head_type: str | None, relation: str,
                        tail_type: str | None) -> tuple[bool, str]:
        """Return (is_valid, reason)."""
        if relation not in self.relation_vocab:
            return False, f"relation_out_of_vocab:{relation}"
        if head_type is None or tail_type is None:
            return False, "endpoint_type_unknown"
        if (head_type, relation, tail_type) not in self.pattern_set:
            return False, f"domain_range_violation:{head_type}|{relation}|{tail_type}"
        return True, "ok"

    def validate_record(self, record: dict) -> dict:
        """Annotate every relation in an extraction record with validity."""
        mention_type = {e["mention"]: e.get("type") for e in record.get("entities", [])}
        for rel in record.get("relations", []):
            ht = mention_type.get(rel.get("head"))
            tt = mention_type.get(rel.get("tail"))
            ok, reason = self.validate_triple(ht, rel.get("relation", ""), tt)
            rel["valid"] = ok
            rel["violation"] = None if ok else reason
        return record

    def filter_valid(self, record: dict) -> tuple[dict, list[dict]]:
        self.validate_record(record)
        kept = [r for r in record["relations"] if r["valid"]]
        dropped = [r for r in record["relations"] if not r["valid"]]
        out = dict(record)
        out["relations"] = kept
        return out, dropped


if __name__ == "__main__":
    v = SchemaValidator(domain="D2")
    print(f"patterns={len(v.pattern_set)} relations={len(v.relation_vocab)} types={len(v.type_vocab)}")
    ok, reason = v.validate_triple("微量元素", "具有", "微量元素特征类型")
    print("valid sample:", ok, reason)
    ok, reason = v.validate_triple("矿床", "invented_relation", "岩石")
    print("invalid sample:", ok, reason)
