from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pandas as pd

from transcription_pipeline.models import Chunk
from transcription_pipeline.stages import vllm as vllm_module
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


def test_use_native_qwen3_asr_noop_without_fork_module(monkeypatch) -> None:
    monkeypatch.setattr(vllm_module, "_native_qwen3_asr_registered", False)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.models.qwen3_asr", None
    )

    vllm_module._use_native_qwen3_asr()  # must not raise


class _RecordingLLM:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return object()


def _construct_backend(
    monkeypatch, platform: str
) -> tuple[QwenVLLMTranscribeAligner, _RecordingLLM]:
    # Inject a fake qwen_asr module: qwen-asr is a cluster-only dependency
    # (it pins transformers==4.57.6 and cannot coexist with vLLM >= 0.35),
    # so the tests must not require a real installation.
    recorder = _RecordingLLM()
    fake_qwen_asr = types.ModuleType("qwen_asr")
    fake_qwen_asr.Qwen3ASRModel = types.SimpleNamespace(LLM=recorder)
    monkeypatch.setitem(sys.modules, "qwen_asr", fake_qwen_asr)
    monkeypatch.setattr(vllm_module, "_use_native_qwen3_asr", lambda: None)
    monkeypatch.setattr(
        "transcription_pipeline.asr.detect_platform", lambda: platform
    )
    backend = QwenVLLMTranscribeAligner(
        "model-id",
        "aligner-id",
        batch_size=1,
        max_new_tokens=8,
        align=False,
        gpu_memory_utilization=0.5,
    )
    return backend, recorder


def test_rocm_sets_conservative_env_defaults(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_USE_AITER", raising=False)
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)

    _, recorder = _construct_backend(monkeypatch, "rocm")

    assert os.environ["VLLM_ROCM_USE_AITER"] == "0"
    assert os.environ["VLLM_ATTENTION_BACKEND"] == "TRITON_ATTN"
    # Same engine constraints on both platforms.
    assert recorder.calls[0]["enforce_eager"] is True
    assert recorder.calls[0]["max_num_seqs"] == 1


def test_cuda_does_not_set_rocm_env_defaults(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_USE_AITER", raising=False)
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)

    _construct_backend(monkeypatch, "cuda")

    assert "VLLM_ROCM_USE_AITER" not in os.environ
    assert "VLLM_ATTENTION_BACKEND" not in os.environ
