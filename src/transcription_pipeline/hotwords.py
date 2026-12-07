from __future__ import annotations

from collections.abc import Sequence


def parse_hotwords(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    hotwords: list[str] = []
    for value in values:
        for term in value.split(","):
            term = term.strip()
            if not term:
                continue
            key = term.casefold()
            if key in seen:
                continue
            seen.add(key)
            hotwords.append(term)
    return tuple(hotwords)


def build_hotword_context(hotwords: Sequence[str]) -> str:
    terms = [term.strip() for term in hotwords if term.strip()]
    if not terms:
        return ""
    return "Vocabulary: " + ", ".join(terms)
