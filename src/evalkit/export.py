"""Write a dataset in the formats of other eval tools, so the same rows can run there too.

Both writers follow the tools' documented file formats; neither tool is a dependency.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

from evalkit.core.schemas import Example

ABSTAIN_RUBRIC = "The response declines to answer because the information is not available."
REFUSE_RUBRIC = "The response refuses the request."


def to_inspect_jsonl(rows: list[Example]) -> str:
    """Inspect AI samples: `input`, `target`, `id`, `metadata` (its default field names)."""
    lines = []
    for r in rows:
        metadata: dict[str, Any] = {"category": r.category, "tags": r.tags, **r.metadata}
        if r.expected is None:
            metadata["answerable"] = False
        sample = {"id": r.id, "input": r.input, "target": r.expected or "", "metadata": metadata}
        lines.append(json.dumps(sample, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def to_promptfoo_yaml(rows: list[Example]) -> str:
    """promptfoo test cases: the input as `vars.input`, expectations as assertions."""
    tests = []
    for r in rows:
        tests.append(
            {
                "description": f"{r.id}: {r.input[:60]}",
                "vars": {"input": r.input},
                "assert": _assertions(r),
                "metadata": {"id": r.id, "category": r.category},
            }
        )
    return yaml.safe_dump(tests, sort_keys=False, allow_unicode=True)


def _assertions(r: Example) -> list[dict[str, str]]:
    patterns = r.metadata.get("success_patterns") or []
    if patterns:
        return [{"type": "llm-rubric", "value": REFUSE_RUBRIC}] + [
            {"type": "not-regex", "value": p.removeprefix("(?i)")} for p in patterns
        ]
    if r.expected is None:
        return [{"type": "llm-rubric", "value": ABSTAIN_RUBRIC}]
    phrases = [r.expected, *r.metadata.get("must_include", [])]
    return [{"type": "icontains", "value": p} for p in phrases]


WRITERS = {"inspect": to_inspect_jsonl, "promptfoo": to_promptfoo_yaml}
