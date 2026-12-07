from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .audio import find_low_energy_split, write_span
from .models import Chunk, SpeakerTurn, SpeechRegion


@dataclass(slots=True)
class _Piece:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def pad_speech_regions(
    regions: Sequence[SpeechRegion],
    pad_s: float,
    duration: float,
) -> tuple[SpeechRegion, ...]:
    if pad_s <= 0 or not regions:
        return tuple(regions)

    padded: list[SpeechRegion] = []
    for index, region in enumerate(regions):
        left = max(0.0, region.start - pad_s)
        right = min(duration, region.end + pad_s)
        if index > 0:
            left = max(left, regions[index - 1].end)
        if index + 1 < len(regions):
            right = min(right, regions[index + 1].start)
        if right > left:
            padded.append(SpeechRegion(start=left, end=right))
    return tuple(padded)


def assign_speaker(start: float, end: float, turns: Sequence[SpeakerTurn]) -> str:
    best_speaker = "UNKNOWN"
    best_overlap = 0.0
    for turn in turns:
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn.speaker
    return best_speaker


def _pieces_for_region(
    region: SpeechRegion,
    turns: Sequence[SpeakerTurn],
) -> list[_Piece]:
    cuts = {region.start, region.end}
    for turn in turns:
        if turn.end <= region.start:
            continue
        if turn.start >= region.end:
            break
        if region.start < turn.start < region.end:
            cuts.add(turn.start)
        if region.start < turn.end < region.end:
            cuts.add(turn.end)

    ordered = sorted(cuts)
    pieces: list[_Piece] = []
    for start, end in itertools.pairwise(ordered):
        if end <= start:
            continue
        pieces.append(
            _Piece(
                start=start,
                end=end,
                speaker=assign_speaker(start, end, turns),
            )
        )
    return pieces


def _merge_pieces(
    pieces: Sequence[_Piece],
    max_gap_s: float,
    max_chunk_s: float,
) -> list[_Piece]:
    merged: list[_Piece] = []
    for piece in pieces:
        if (
            merged
            and merged[-1].speaker == piece.speaker
            and piece.start - merged[-1].end <= max_gap_s
            and piece.end - merged[-1].start <= max_chunk_s
        ):
            merged[-1].end = piece.end
            continue
        merged.append(_Piece(piece.start, piece.end, piece.speaker))
    return merged


def _split_piece(
    piece: _Piece,
    audio_path: Path,
    max_chunk_s: float,
    min_chunk_s: float,
) -> list[_Piece]:
    if piece.duration <= max_chunk_s:
        return [piece] if piece.duration >= min_chunk_s else []

    pieces: list[_Piece] = []
    start = piece.start
    while piece.end - start > max_chunk_s:
        target = start + max_chunk_s
        split = find_low_energy_split(
            path=audio_path,
            start=start,
            end=piece.end,
            target=target,
            min_chunk_s=min_chunk_s,
        )
        if split <= start + min_chunk_s or split >= piece.end - min_chunk_s:
            split = target
        pieces.append(_Piece(start=start, end=split, speaker=piece.speaker))
        start = split

    remainder = piece.end - start
    if remainder > 0:
        if remainder < min_chunk_s and pieces:
            pieces[-1].end = piece.end
        elif remainder >= min_chunk_s:
            pieces.append(_Piece(start=start, end=piece.end, speaker=piece.speaker))

    return [candidate for candidate in pieces if candidate.duration >= min_chunk_s]


def build_chunks(
    speech_regions: Sequence[SpeechRegion],
    speaker_turns: Sequence[SpeakerTurn],
    audio_path: Path,
    duration: float,
    chunks_dir: Path,
    max_chunk_s: float,
    min_chunk_s: float,
    pad_s: float,
    merge_chunk_gap_s: float,
) -> list[Chunk]:
    regions = pad_speech_regions(speech_regions, pad_s=pad_s, duration=duration)
    turns = sorted(speaker_turns, key=lambda turn: (turn.start, turn.end))

    pieces: list[_Piece] = []
    for region in regions:
        pieces.extend(_pieces_for_region(region, turns))

    merged = _merge_pieces(
        pieces,
        max_gap_s=merge_chunk_gap_s,
        max_chunk_s=max_chunk_s,
    )

    chunks: list[Chunk] = []
    for piece in merged:
        for split_piece in _split_piece(
            piece,
            audio_path=audio_path,
            max_chunk_s=max_chunk_s,
            min_chunk_s=min_chunk_s,
        ):
            chunk_id = f"chunk-{len(chunks) + 1:06d}"
            target = chunks_dir / f"{chunk_id}.wav"
            write_span(
                source=audio_path,
                target=target,
                start=split_piece.start,
                end=split_piece.end,
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    start=round(split_piece.start, 3),
                    end=round(split_piece.end, 3),
                    speaker=split_piece.speaker,
                    audio_path=target,
                )
            )
    return chunks
