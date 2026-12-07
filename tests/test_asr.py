from __future__ import annotations

from pathlib import Path

from transcription_pipeline.models import Chunk
from transcription_pipeline.stages.asr import QwenASR


class FakeOutput:
    language = "English"
    text = "hello"


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe(self, **kwargs):
        self.calls.append(kwargs)
        return [FakeOutput() for _ in kwargs["audio"]]


def test_qwen_asr_passes_context(tmp_path: Path) -> None:
    model = FakeModel()
    asr = object.__new__(QwenASR)
    asr._model = model
    asr._device = "cpu"
    asr._torch = None
    chunk = Chunk(
        id="chunk-000001",
        start=0.0,
        end=1.0,
        speaker="SPEAKER_00",
        audio_path=tmp_path / "chunk.wav",
    )

    results = asr.transcribe([chunk], "English", "Vocabulary: Nvidia")

    assert results[0].text == "hello"
    assert model.calls[0]["context"] == "Vocabulary: Nvidia"
