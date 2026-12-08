from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .audio import find_low_energy_split, write_span
from .models import Chunk, SpeakerTurn


@dataclass(slots=True)
class _Run:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _merge_same_speaker(runs: Sequence[_Run], max_gap_s: float) -> list[_Run]:
    merged: list[_Run] = []
    for run in runs:
        if (
            merged
            and merged[-1].speaker == run.speaker
            and run.start - merged[-1].end <= max_gap_s
        ):
            merged[-1].end = max(merged[-1].end, run.end)
            continue
        merged.append(_Run(run.start, run.end, run.speaker))
    return merged


def speaker_runs(
    turns: Sequence[SpeakerTurn],
    *,
    merge_gap_s: float,
    min_turn_s: float,
) -> list[_Run]:
    """Collapse diarization turns into speaker runs suitable for ASR.

    Consecutive turns from the same speaker are joined across short pauses, and
    runs shorter than ``min_turn_s`` are folded into a neighbour. The result
    contains only spans covered by a diarization turn, so silence between turns
    can never become a phantom ASR chunk.
    """
    ordered: list[_Run] = []
    for turn in turns:
        start = max(0.0, turn.start)
        end = max(0.0, turn.end)
        if end > start:
            ordered.append(_Run(start=start, end=end, speaker=turn.speaker))
    ordered.sort(key=lambda run: (run.start, run.end))
    runs = _merge_same_speaker(ordered, merge_gap_s)

    absorb_below = max(0.0, min_turn_s)
    while len(runs) > 1:
        index = next(
            (
                position
                for position, run in enumerate(runs)
                if run.duration < absorb_below
            ),
            None,
        )
        if index is None:
            break

        run = runs[index]
        if index == 0:
            runs[1].start = min(runs[1].start, run.start)
            del runs[0]
        elif index == len(runs) - 1:
            runs[-2].end = max(runs[-2].end, run.end)
            del runs[-1]
        else:
            previous_gap = run.start - runs[index - 1].end
            following_gap = runs[index + 1].start - run.end
            if following_gap < previous_gap:
                runs[index + 1].start = min(runs[index + 1].start, run.start)
            else:
                runs[index - 1].end = max(runs[index - 1].end, run.end)
            del runs[index]
        runs = _merge_same_speaker(runs, merge_gap_s)

    return runs


def _pad_runs(
    runs: Sequence[_Run],
    pad_s: float,
    duration: float,
) -> list[_Run]:
    """Extend runs by ``pad_s`` without crossing into a neighbouring run."""
    if not runs:
        return []

    padded: list[_Run] = []
    for index, run in enumerate(runs):
        start = max(0.0, run.start - pad_s)
        end = min(duration, run.end + pad_s)
        if padded:
            # Never overlap the previous padded run.
            start = max(start, padded[-1].end)
        if index + 1 < len(runs):
            end = min(end, runs[index + 1].start)
        if end > start:
            padded.append(_Run(start=start, end=end, speaker=run.speaker))
    return padded


def _merge_runs(
    runs: Sequence[_Run],
    max_gap_s: float,
    max_chunk_s: float,
) -> list[_Run]:
    merged: list[_Run] = []
    for run in runs:
        if (
            merged
            and merged[-1].speaker == run.speaker
            and run.start - merged[-1].end <= max_gap_s
            and run.end - merged[-1].start <= max_chunk_s
        ):
            merged[-1].end = max(merged[-1].end, run.end)
            continue
        merged.append(_Run(run.start, run.end, run.speaker))
    return merged


def _merge_short_runs(
    runs: list[_Run],
    min_chunk_s: float,
    max_chunk_s: float,
    merge_gap_s: float,
) -> list[_Run]:
    """Fold runs below ``min_chunk_s`` into a neighbour instead of dropping them."""
    index = 0
    while index < len(runs):
        run = runs[index]
        if run.duration >= min_chunk_s or len(runs) == 1:
            index += 1
            continue

        previous = runs[index - 1] if index > 0 else None
        following = runs[index + 1] if index + 1 < len(runs) else None
        previous_gap = run.start - previous.end if previous is not None else None
        following_gap = following.start - run.end if following is not None else None

        merge_previous = (
            previous is not None
            and previous_gap is not None
            and previous_gap <= merge_gap_s
            and run.end - previous.start <= max_chunk_s
        )
        merge_following = (
            following is not None
            and following_gap is not None
            and following_gap <= merge_gap_s
            and following.end - run.start <= max_chunk_s
        )

        if merge_previous and (
            not merge_following
            or previous_gap <= following_gap
        ):
            previous.end = max(previous.end, run.end)
            del runs[index]
            index = max(0, index - 1)
        elif merge_following:
            following.start = min(following.start, run.start)
            del runs[index]
        else:
            # Isolated short speech is kept rather than dropped or merged across
            # a long silence into an unrelated chunk.
            index += 1

    return _merge_runs(runs, max_gap_s=merge_gap_s, max_chunk_s=max_chunk_s)


def _split_run(
    run: _Run,
    audio_path: Path,
    max_chunk_s: float,
    min_chunk_s: float,
) -> list[_Run]:
    if run.duration <= max_chunk_s:
        # Short runs are already folded into a neighbour when possible; keep the
        # remainder rather than silently losing isolated speech.
        return [run]

    pieces: list[_Run] = []
    start = run.start
    while run.end - start > max_chunk_s:
        target = start + max_chunk_s
        lower = start + min_chunk_s
        upper = run.end - min_chunk_s
        split = find_low_energy_split(
            path=audio_path,
            start=start,
            end=run.end,
            target=target,
            min_chunk_s=min_chunk_s,
        )
        if split <= lower or split >= upper:
            split = target
        # Leave a full-size remainder instead of a sliver that would have to be
        # glued onto the previous piece and push it over max_chunk_s.
        if run.end - split < min_chunk_s:
            split = max(lower, upper)
        if split <= start or split >= run.end:
            split = target
        pieces.append(_Run(start=start, end=split, speaker=run.speaker))
        start = split

    remainder = run.end - start
    if remainder > 0:
        pieces.append(_Run(start=start, end=run.end, speaker=run.speaker))

    return pieces


def build_chunks(
    speaker_turns: Sequence[SpeakerTurn],
    audio_path: Path,
    duration: float,
    chunks_dir: Path,
    max_chunk_s: float,
    min_chunk_s: float,
    pad_s: float,
    merge_chunk_gap_s: float,
    min_turn_s: float,
) -> list[Chunk]:
    runs = speaker_runs(
        speaker_turns,
        merge_gap_s=merge_chunk_gap_s,
        min_turn_s=min_turn_s,
    )
    runs = _pad_runs(runs, pad_s=pad_s, duration=duration)
    runs = _merge_runs(
        runs,
        max_gap_s=merge_chunk_gap_s,
        max_chunk_s=max_chunk_s,
    )
    runs = _merge_short_runs(
        runs,
        min_chunk_s=min_chunk_s,
        max_chunk_s=max_chunk_s,
        merge_gap_s=merge_chunk_gap_s,
    )

    chunks: list[Chunk] = []
    for run in runs:
        for piece in _split_run(
            run,
            audio_path=audio_path,
            max_chunk_s=max_chunk_s,
            min_chunk_s=min_chunk_s,
        ):
            chunk_id = f"chunk-{len(chunks) + 1:06d}"
            target = chunks_dir / f"{chunk_id}.wav"
            write_span(
                source=audio_path,
                target=target,
                start=piece.start,
                end=piece.end,
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    start=round(piece.start, 3),
                    end=round(piece.end, 3),
                    speaker=piece.speaker,
                    audio_path=target,
                )
            )
    return chunks
