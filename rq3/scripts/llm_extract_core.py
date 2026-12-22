"""Core LLM instance-extraction engine for RQ3 ablations."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from scripts import llm_helper
from scripts.domain_paths import prompt_name
from scripts.schema_validate import SchemaValidator

MODES = {
    "unconstrained": dict(use_sharding=False, full_ontology=False,
                          gen_constraints=False, preinsert_validation=False),
    "full_ontology": dict(use_sharding=False, full_ontology=True,
                          gen_constraints=False, preinsert_validation=False),
    "sharded": dict(use_sharding=True, full_ontology=False,
                    gen_constraints=False, preinsert_validation=False),
    "gen_constraints": dict(use_sharding=True, full_ontology=False,
                            gen_constraints=True, preinsert_validation=False),
    "posthoc": dict(use_sharding=True, full_ontology=False,
                    gen_constraints=False, preinsert_validation=True),
    "geokgraph_full": dict(use_sharding=True, full_ontology=False,
                           gen_constraints=True, preinsert_validation=True),
}

METHOD_NAMES = {
    "unconstrained": "Unconstrained",
    "full_ontology": "Full_ontology_single_prompt",
    "sharded": "Ontology_sharding_only",
    "gen_constraints": "Sharding_plus_generation_constraints",
    "posthoc": "Sharding_plus_posthoc_validation",
    "geokgraph_full": "GeoKGraph_full",
}

def system_prompt(domain: str) -> str:
    return (
        f"You are a geoscience information extraction system for "
        f"{prompt_name(domain)} literature. Extract entities and relations "
        "exactly as instructed. Output ONLY valid JSON."
    )


@dataclass
class ExtractConfig:
    mode: str
    max_tokens: int = 3000

    @property
    def knobs(self) -> dict:
        return MODES[self.mode]


def _schema_block(types: list[str], patterns: list[dict], constrained: bool) -> str:
    type_lines = "\n".join(f"- {t}" for t in types)
    pat_lines = "\n".join(
        f"- {p['本体A']} | {p['关系']} | {p['本体B']}" for p in patterns)
    if constrained:
        header = (
            "ALLOWED ENTITY TYPES (every entity's \"type\" MUST be copied "
            "verbatim from this list):\n"
        )
        rel_header = (
            "ALLOWED RELATION PATTERNS (every relation MUST have its \"relation\" "
            "taken from a pattern below, and the head/tail entity types MUST "
            "match that pattern's first/third columns):\n"
        )
    else:
        header = "Reference entity types from the domain ontology:\n"
        rel_header = "Reference relation patterns (head type | relation | tail type):\n"
    return f"{header}{type_lines}\n\n{rel_header}{pat_lines}\n"


def build_prompt(chunk_text: str, mode: str, validator: SchemaValidator,
                 shard: dict | None = None) -> str:
    k = MODES[mode]
    if k["use_sharding"] and shard:
        types = shard["types"]
        patterns = shard["relation_patterns"]
    elif k["full_ontology"]:
        types = validator.type_vocab
        patterns = validator.patterns
    else:
        types, patterns = [], []

    schema_section = ""
    if types:
        schema_section = _schema_block(types, patterns, k["gen_constraints"]) + "\n"

    return f"""{schema_section}TEXT:
\"\"\"
{chunk_text[:4000]}
\"\"\"

TASK: Extract the geoscience entities and relations stated in the TEXT.
Return a single JSON object:
{{
  "entities": [{{"mention": "<exact text span>", "type": "<entity type>"}}, ...],
  "relations": [{{"head": "<mention of head entity>", "relation": "<relation>", "tail": "<mention of tail entity>"}}, ...]
}}
Rules:
- Every relation's head and tail MUST exactly match an entity mention in "entities".
- Only extract information explicitly stated in the TEXT.
- If nothing extractable, return {{"entities": [], "relations": []}}.
- Output JSON only, no commentary."""


def _extract_json_object(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _extract_json_array_safe(text: str) -> list | None:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def extract_chunk(chunk: dict, mode: str, validator: SchemaValidator,
                  shard: dict | None = None, max_tokens: int = 3000) -> dict:
    """Run one extraction for one chunk under one ablation mode."""
    prompt = build_prompt(chunk.get("text", ""), mode, validator, shard)
    domain = chunk.get("domain") or "D2"
    raw = llm_helper.chat(prompt, system=system_prompt(domain), max_tokens=max_tokens)
    parsed = _extract_json_object(raw) or {"entities": [], "relations": []}

    entities, relations = [], []
    for i, e in enumerate(parsed.get("entities") or []):
        if not isinstance(e, dict) or not e.get("mention"):
            continue
        entities.append({
            "mention": str(e["mention"]),
            "type": str(e.get("type", "")),
            "entity_id": f"{chunk['chunk_id']}-E{i + 1:03d}",
        })
    valid_mentions = {e["mention"] for e in entities}
    for r in parsed.get("relations") or []:
        if not isinstance(r, dict):
            continue
        head, rel, tail = r.get("head"), r.get("relation"), r.get("tail")
        if not head or not rel or not tail:
            continue
        relations.append({
            "head": str(head), "relation": str(rel), "tail": str(tail),
            "head_resolved": str(head) in valid_mentions,
            "tail_resolved": str(tail) in valid_mentions,
            "provenance_chunk": chunk["chunk_id"],
        })

    record = {
        "chunk_id": chunk["chunk_id"],
        "domain": domain,
        "method": METHOD_NAMES[mode],
        "entities": entities,
        "proposed_relations": relations,
        "dropped_relations": [],
    }

    # SVR is always measurable on proposed relations
    annotated = {"entities": entities, "relations": [dict(r) for r in relations]}
    validator.validate_record(annotated)
    record["proposed_relations"] = annotated["relations"]

    if MODES[mode]["preinsert_validation"]:
        kept = [r for r in record["proposed_relations"] if r["valid"]]
        record["dropped_relations"] = [r for r in record["proposed_relations"] if not r["valid"]]
        record["relations"] = kept
    else:
        record["relations"] = record["proposed_relations"]
    return record


def load_shards(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    return {json.loads(l)["chunk_id"]: json.loads(l)
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
