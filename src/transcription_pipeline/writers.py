from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .models import SpeakerTurn, Utterance


def _clock(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds_part, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}.{milliseconds:03d}"


def srt_timestamp(seconds: float) -> str:
    return _clock(seconds).replace(".", ",")


def vtt_timestamp(seconds: float) -> str:
    return _clock(seconds)


def write_txt(path: Path, utterances: Sequence[Utterance]) -> None:
    lines = [
        f"[{_clock(utterance.start)[:-4]} - {_clock(utterance.end)[:-4]}] "
        f"{utterance.speaker}: {utterance.text}"
        for utterance in utterances
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_srt(path: Path, utterances: Sequence[Utterance]) -> None:
    blocks: list[str] = []
    for index, utterance in enumerate(utterances, start=1):
        blocks.append(
            f"{index}\n"
            f"{srt_timestamp(utterance.start)} --> {srt_timestamp(utterance.end)}\n"
            f"{utterance.speaker}: {utterance.text}"
        )
    path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def write_vtt(path: Path, utterances: Sequence[Utterance]) -> None:
    blocks = ["WEBVTT"]
    for utterance in utterances:
        blocks.append(
            f"{vtt_timestamp(utterance.start)} --> {vtt_timestamp(utterance.end)}\n"
            f"{utterance.speaker}: {utterance.text}"
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_rttm(path: Path, uri: str, turns: Sequence[SpeakerTurn]) -> None:
    uri = "_".join(uri.split())
    lines = [
        f"SPEAKER {uri} 1 {turn.start:.3f} {turn.duration:.3f} "
        f"<NA> <NA> {turn.speaker} <NA> <NA>"
        for turn in turns
        if turn.duration > 0
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
