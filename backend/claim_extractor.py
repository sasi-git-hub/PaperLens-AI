"""Break a generated answer into atomic, checkable claims."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm_generator import GeneratedAnswer, parse_cites, strip_cites
from .textutils import split_sentences, tokenize

_META = re.compile(r"^(based on|according to the (passages|context|evidence)|the (passages|context|evidence) (do|does|state|mention)|"
                   r"in summary|overall,?|to summari[sz]e)\b", re.I)


@dataclass
class Claim:
    text: str
    kind: str = "stated"                  # stated | inferred
    cited: list[int] = field(default_factory=list)


def split_claims(text: str) -> list[str]:
    """Sentence split, then split on semicolons and 'and also' to keep claims atomic."""
    out = []
    for s in split_sentences(strip_cites(text) if False else text):
        for part in re.split(r";\s+|\s+(?:and also|as well as)\s+(?=[A-Z]?[a-z]+\s+(?:is|are|was|were|has|have|uses|achieves|reaches)\b)", s):
            part = part.strip(" -•")
            if part:
                out.append(part)
    return out


def extract_claims(answer: GeneratedAnswer) -> list[Claim]:
    claims, seen = [], set()
    for d in answer.claims:
        for part in split_claims(d.text):
            key = " ".join(tokenize(part))
            if key in seen or _META.match(part) or part.endswith("?") or len(tokenize(part)) < 2:
                continue
            seen.add(key)
            claims.append(Claim(strip_cites(part), d.kind, d.cited or parse_cites(part)))
    return claims


def claims_from_text(text: str, kind: str = "stated") -> list[Claim]:
    seen, out = set(), []
    for part in split_claims(text):
        key = " ".join(tokenize(part))
        if key not in seen and len(tokenize(part)) >= 2 and not _META.match(part):
            seen.add(key); out.append(Claim(strip_cites(part), kind, parse_cites(part)))
    return out
