from __future__ import annotations

from pathlib import Path

from transcription_pipeline.models import Chunk, ChunkResult
from transcription_pipeline.stages.alignment import (
    QwenAligner,
    primary_alignment_language,
)


class FakeItem:
    def __init__(self, text: str, start: float, end: float) -> None:
        self.text = text
        self.start_time = start
        self.end_time = end


class FakeModel:
    def __init__(self) -> None:
        self.calls = 0

    def align(self, audio, text, language):
        self.calls += 1
        return [[FakeItem("hello", 0.1, 0.4), FakeItem("world", 0.4, 0.9)]]


def _aligner(model: FakeModel) -> QwenAligner:
    aligner = object.__new__(QwenAligner)
    aligner._model = model
    aligner._device = "cpu"
    aligner._torch = None
    return aligner


def test_primary_alignment_language() -> None:
    assert primary_alignment_language("English") == "English"
    assert primary_alignment_language("Vietnamese") is None
    assert primary_alignment_language("Vietnamese,English") == "English"


def test_aligner_offsets_words_and_skips_unsupported_language(tmp_path: Path) -> None:
    chunk = Chunk(
        id="chunk-000001",
        start=10.0,
        end=12.0,
        speaker="SPEAKER_00",
        audio_path=tmp_path / "chunk.wav",
    )
    model = FakeModel()
    aligner = _aligner(model)

    result = aligner.align(
        chunk,
        ChunkResult(
            chunk_id=chunk.id,
            language="English",
            text="hello world",
            alignment="segment",
        ),
    )
    assert result.alignment == "word"
    assert [(word.text, word.start, word.end) for word in result.words] == [
        ("hello", 10.1, 10.4),
        ("world", 10.4, 10.9),
    ]

    unsupported = aligner.align(
        chunk,
        ChunkResult(
            chunk_id=chunk.id,
            language="Vietnamese",
            text="xin chao",
            alignment="segment",
        ),
    )
    assert unsupported.alignment == "segment"
    assert model.calls == 1
