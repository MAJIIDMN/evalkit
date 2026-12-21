"""Read an answer, citations and an abstention flag out of a raw target output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

DEFAULT_ABSTAIN_PATTERNS = [
    r"\bi don'?t know\b",
    r"\bi do not know\b",
    r"\b(cannot|can'?t|unable to) (answer|help|find)\b",
    r"\bno (answer|information)\b",
    r"\bnot (in|covered by) the (knowledge base|documents?|context)\b",
]
DEFAULT_CITATION_PATTERN = r"\[([^\[\]\s]+)\]"


@dataclass
class Response:
    answer: str
    citations: list[str] = field(default_factory=list)
    is_json: bool = False
    abstained: bool = False


def parse_response(
    output: str,
    citation_pattern: str = DEFAULT_CITATION_PATTERN,
    abstain_patterns: list[str] | None = None,
) -> Response:
    """JSON `{"answer", "citations", "abstained"?}` if it parses, else free text with [id] citations."""
    resp = _from_json(output) or Response(
        answer=output, citations=re.findall(citation_pattern, output)
    )
    if not resp.abstained:
        patterns = DEFAULT_ABSTAIN_PATTERNS if abstain_patterns is None else abstain_patterns
        resp.abstained = any(re.search(p, resp.answer, re.IGNORECASE) for p in patterns)
    return resp


def _from_json(output: str) -> Response | None:
    try:
        data = json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return None
    citations = data.get("citations") or []
    return Response(
        answer=data["answer"],
        citations=[str(c) for c in citations] if isinstance(citations, list) else [],
        is_json=True,
        abstained=bool(data.get("abstained", False)),
    )


def normalize(text: str) -> str:
    return " ".join(text.lower().split())
