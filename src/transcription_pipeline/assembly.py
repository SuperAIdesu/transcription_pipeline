from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from .models import Chunk, ChunkResult, Utterance, Word

_CJK = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u3040-\u30ff\uac00-\ud7af]"
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def smart_join(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if _CJK.search(left[-1]) or _CJK.search(right[0]):
        return left + right
    if right[0] in ",.!?;:%)]}":
        return left + right
    if left[-1] in "([{":
        return left + right
    return f"{left} {right}"


def merge_languages(languages: Sequence[str]) -> str:
    merged: list[str] = []
    previous = None
    for language in languages:
        value = (language or "").strip()
        if not value or value == previous:
            continue
        merged.append(value)
        previous = value
    return ",".join(merged)


@dataclass(slots=True)
class _UtteranceBuilder:
    speaker: str
    start: float
    end: float
    text: str
    languages: list[str] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)


def assemble(
    chunks: Sequence[Chunk],
    results: Sequence[ChunkResult],
    utterance_gap_s: float,
    max_utterance_s: float,
) -> list[Utterance]:
    result_map = {result.chunk_id: result for result in results}
    builders: list[_UtteranceBuilder] = []
    current: _UtteranceBuilder | None = None

    for chunk in sorted(chunks, key=lambda item: (item.start, item.end)):
        result = result_map.get(chunk.id)
        if result is None:
            continue
        text = normalize_text(result.text)
        if not text:
            continue

        if current is not None:
            gap = chunk.start - current.end
            can_merge = (
                current.speaker == chunk.speaker
                and gap <= utterance_gap_s
                and chunk.end - current.start <= max_utterance_s
            )
            if can_merge:
                current.text = smart_join(current.text, text)
                current.end = chunk.end
                current.languages.append(result.language)
                current.words.extend(result.words)
                current.chunk_ids.append(chunk.id)
                continue
            builders.append(current)

        current = _UtteranceBuilder(
            speaker=chunk.speaker,
            start=chunk.start,
            end=chunk.end,
            text=text,
            languages=[result.language],
            words=list(result.words),
            chunk_ids=[chunk.id],
        )

    if current is not None:
        builders.append(current)

    return [
        Utterance(
            id=f"utt-{index:06d}",
            speaker=builder.speaker,
            start=round(builder.start, 3),
            end=round(builder.end, 3),
            text=builder.text,
            language=merge_languages(builder.languages),
            words=tuple(builder.words),
            chunk_ids=tuple(builder.chunk_ids),
        )
        for index, builder in enumerate(builders, start=1)
    ]
