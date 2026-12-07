from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from ..models import Chunk, ChunkResult, DiarizationResult


class DiarizationStage(Protocol):
    def diarize(
        self,
        audio_path: Path,
        duration: float,
        *,
        num_speakers: int | None,
        min_speakers: int | None,
        max_speakers: int | None,
        min_speech_s: float,
        merge_speech_gap_s: float,
    ) -> DiarizationResult: ...

    def close(self) -> None: ...


class ASRStage(Protocol):
    def transcribe(
        self,
        chunks: Sequence[Chunk],
        language: str | None,
        context: str = "",
    ) -> list[ChunkResult]: ...

    def close(self) -> None: ...


class AlignmentStage(Protocol):
    def align(self, chunk: Chunk, result: ChunkResult) -> ChunkResult: ...

    def close(self) -> None: ...
