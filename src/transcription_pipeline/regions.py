from __future__ import annotations

from collections.abc import Iterable, Sequence

from .models import SpeakerTurn, SpeechRegion


def merge_intervals(
    intervals: Iterable[SpeechRegion],
    max_gap: float = 0.0,
) -> tuple[SpeechRegion, ...]:
    ordered = sorted(
        (SpeechRegion(start=max(0.0, item.start), end=max(0.0, item.end)) for item in intervals),
        key=lambda item: (item.start, item.end),
    )
    if not ordered:
        return ()

    merged: list[SpeechRegion] = []
    current_start = ordered[0].start
    current_end = ordered[0].end

    for region in ordered[1:]:
        if region.end <= current_end:
            continue
        if region.start <= current_end + max_gap:
            current_end = max(current_end, region.end)
            continue
        merged.append(SpeechRegion(start=current_start, end=current_end))
        current_start = region.start
        current_end = region.end

    merged.append(SpeechRegion(start=current_start, end=current_end))
    return tuple(merged)


def derive_speech_regions(
    turns: Sequence[SpeakerTurn],
    merge_gap_s: float,
    min_speech_s: float,
    duration: float | None = None,
) -> tuple[SpeechRegion, ...]:
    regions = [
        SpeechRegion(
            start=turn.start,
            end=min(turn.end, duration) if duration is not None else turn.end,
        )
        for turn in turns
        if turn.end > turn.start
    ]
    merged = merge_intervals(regions, max_gap=merge_gap_s)
    return tuple(region for region in merged if region.duration >= min_speech_s)


def speech_coverage(regions: Sequence[SpeechRegion], duration: float) -> float:
    if duration <= 0:
        return 0.0
    return sum(region.duration for region in regions) / duration
