"""Shared tokenisation / sentence / number / entity helpers."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""a an the and or but if of in on at to for from by with as is are was were be been being it its this that
these those which who whom what when where why how do does did done not no can could should would may might will shall we our
us you your they their them he she his her i me my than then so such also into over under between within about more most other
some any each both via per using use used based paper propose proposed show shows shown et al""".split())

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\.]*[A-Za-z0-9]|[A-Za-z0-9]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\(“\"])")
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")
_ABBREV = re.compile(r"\b(et al|e\.g|i\.e|Fig|Eq|Sec|vs|cf|No|Dr)\.$")


def stem(tok: str) -> str:
    for suf in ("ations", "ation", "ingly", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "ly", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            base = tok[: -len(suf)]
            return base + "y" if suf in ("ies", "ied") else base
    return tok


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = [t.lower().rstrip(".-") for t in _TOKEN.findall(text)]
    return [stem(t) for t in toks if t and (keep_stop or t not in STOPWORDS)]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"([.!?])?\s*[•▪◦●]\s+", lambda m: (m.group(1) or ".") + " ", text)     # bullet glyphs end a sentence
    text = re.sub(r"\.\s+\.(?=\s|$)", ".", text)
    parts = _SENT.split(text)
    merged: list[str] = []
    for p in parts:                       # re-join splits after abbreviations such as "et al." / "Fig."
        if merged and _ABBREV.search(merged[-1]):
            merged[-1] += " " + p
        else:
            merged.append(p)
    return [s.strip() for s in merged if s.strip()]


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


def entities(text: str) -> set[str]:
    """Capitalised mid-sentence words, acronyms and CamelCase names (lower-cased)."""
    out = set()
    for i, w in enumerate(_WORD.findall(text)):
        if (i > 0 and w[0].isupper() and w.lower() not in STOPWORDS) or any(c.isupper() for c in w[1:]):
            out.add(w.lower())
    return out


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
