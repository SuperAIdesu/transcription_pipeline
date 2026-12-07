from __future__ import annotations

from pathlib import Path

import pandas as pd

from transcription_pipeline.models import Chunk
from transcription_pipeline.stages.vllm import (
    ASRAlignerActor,
    QwenVLLMTranscribeAligner,
)


class _Item:
    def __init__(self, text: str, start: float, end: float) -> None:
        self.text = text
        self.start_time = start
        self.end_time = end


class _Output:
    def __init__(self) -> None:
        self.language = "English"
        self.text = "hello world"
        self.time_stamps = [_Item("hello", 0.5, 1.5), _Item("world", 1.5, 3.0)]


class _FakeModel:
    def __init__(self, fail_with_timestamps: bool = False) -> None:
        self.fail_with_timestamps = fail_with_timestamps
        self.calls: list[dict] = []

    def transcribe(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with_timestamps and kwargs.get("return_time_stamps"):
            raise RuntimeError("alignment unsupported")
        return [_Output()]


def _chunk() -> Chunk:
    return Chunk(
        id="chunk-000001",
        start=10.0,
        end=12.0,
        speaker="SPEAKER_00",
        audio_path=Path("chunk.wav"),
    )


def _backend(model: _FakeModel, align: bool = True) -> QwenVLLMTranscribeAligner:
    backend = object.__new__(QwenVLLMTranscribeAligner)
    backend._model = model
    backend._align = align
    backend._device = "cuda:0"
    backend._torch = None
    return backend


def test_combined_backend_offsets_and_clamps_timestamps() -> None:
    model = _FakeModel()
    result = _backend(model).transcribe([_chunk()], "English")[0]

    assert result.text == "hello world"
    assert result.alignment == "word"
    assert [(word.text, word.start, word.end) for word in result.words] == [
        ("hello", 10.5, 11.5),
        ("world", 11.5, 12.0),
    ]
    assert model.calls[0]["return_time_stamps"] is True


def test_combined_backend_falls_back_when_alignment_fails() -> None:
    model = _FakeModel(fail_with_timestamps=True)
    result = _backend(model).transcribe([_chunk()], "English")[0]

    assert result.text == "hello world"
    assert result.alignment == "segment"
    assert result.error is not None
    assert result.error.startswith("alignment:")


def test_actor_returns_serializable_rows() -> None:
    class _Backend:
        def transcribe(self, chunks, language, context):
            return [
                QwenVLLMTranscribeAligner._to_result(chunk, _Output())
                for chunk in chunks
            ]

    actor = object.__new__(ASRAlignerActor)
    actor._backend = _Backend()
    actor._language = "English"
    actor._context = ""

    batch = pd.DataFrame(
        [
            {
                "chunk_id": "chunk-000001",
                "start": 10.0,
                "end": 12.0,
                "speaker": "SPEAKER_00",
                "audio_path": "chunk.wav",
            }
        ]
    )
    rows = actor(batch)

    assert list(rows.columns) == [
        "chunk_id",
        "language",
        "text",
        "words_json",
        "alignment",
        "error",
    ]
    assert rows.iloc[0]["chunk_id"] == "chunk-000001"
    assert '"hello"' in rows.iloc[0]["words_json"]
