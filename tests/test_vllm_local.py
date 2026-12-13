from __future__ import annotations

import builtins
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from transcription_pipeline import asr
from transcription_pipeline.models import Chunk
from transcription_pipeline.stages import vllm_local
from transcription_pipeline.stages.vllm_local import (
    QwenVLLMLocalBackend,
    parse_asr_output,
)

_TORCHCODEC_NAMES = ("torchcodec", *vllm_local._TORCHCODEC_SUBMODULES)


@pytest.fixture
def isolated_torchcodec_modules():
    saved = {
        name: sys.modules[name]
        for name in _TORCHCODEC_NAMES
        if name in sys.modules
    }
    for name in _TORCHCODEC_NAMES:
        sys.modules.pop(name, None)
    yield
    for name in _TORCHCODEC_NAMES:
        sys.modules.pop(name, None)
    sys.modules.update(saved)


def test_neutralize_broken_torchcodec_installs_stubs(
    monkeypatch,
    isolated_torchcodec_modules,
) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torchcodec":
            raise OSError("CUDA-built torchcodec cannot load under ROCm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    vllm_local._neutralize_broken_torchcodec()

    for name in _TORCHCODEC_NAMES:
        module = sys.modules[name]
        assert module.__spec__ is not None
        assert module.__spec__.name == name


def test_neutralize_broken_torchcodec_noop_when_already_imported(
    isolated_torchcodec_modules,
) -> None:
    sentinel = types.ModuleType("torchcodec")
    sys.modules["torchcodec"] = sentinel

    vllm_local._neutralize_broken_torchcodec()

    assert sys.modules["torchcodec"] is sentinel


def test_neutralize_broken_torchcodec_noop_when_absent(
    monkeypatch,
    isolated_torchcodec_modules,
) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torchcodec":
            raise ImportError("torchcodec is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    vllm_local._neutralize_broken_torchcodec()

    assert "torchcodec" not in sys.modules


class _FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt,
        tokenize,
    ):
        self.calls.append(
            {
                "messages": messages,
                "add_generation_prompt": add_generation_prompt,
                "tokenize": tokenize,
            }
        )
        return "BASE"


def _backend(
    llm=None,
    processor: _FakeProcessor | None = None,
    batch_size: int = 8,
) -> QwenVLLMLocalBackend:
    backend = object.__new__(QwenVLLMLocalBackend)
    backend._llm = llm
    backend._processor = processor or _FakeProcessor()
    backend._sampling_params = object()
    backend._batch_size = batch_size
    backend._max_new_tokens = 16
    backend._torch = None
    return backend


def _chunk(index: int) -> Chunk:
    return Chunk(
        id=f"chunk-{index:06d}",
        start=float(index),
        end=float(index + 1),
        speaker="SPEAKER_00",
        audio_path=Path(f"chunk-{index:06d}.wav"),
    )


class _Generated:
    def __init__(self, text: str) -> None:
        self.outputs = [SimpleNamespace(text=text)]


class _FakeLLM:
    def __init__(
        self,
        text: str = "language English<asr_text>ok",
        fail_on_wav: str | None = None,
    ) -> None:
        self.text = text
        self.fail_on_wav = fail_on_wav
        self.batch_sizes: list[int] = []

    def generate(self, inputs, sampling_params, use_tqdm):
        self.batch_sizes.append(len(inputs))
        if self.fail_on_wav is not None:
            for item in inputs:
                if item["multi_modal_data"]["audio"][0] == self.fail_on_wav:
                    raise RuntimeError("boom")
        return [_Generated(self.text) for _ in inputs]


def test_prompt_includes_language_suffix_and_empty_context() -> None:
    processor = _FakeProcessor()
    backend = _backend(processor=processor)

    prompt = backend._build_text_prompt("", "Japanese")

    assert prompt == "BASE" + "language Japanese<asr_text>"
    call = processor.calls[0]
    assert call["add_generation_prompt"] is True
    assert call["tokenize"] is False
    assert call["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]


def test_prompt_without_forced_language_and_with_context() -> None:
    processor = _FakeProcessor()
    backend = _backend(processor=processor)

    prompt = backend._build_text_prompt("hot words", None)

    assert prompt == "BASE"
    assert processor.calls[0]["messages"][0]["content"] == "hot words"


def test_parse_language_tagged() -> None:
    assert parse_asr_output("language Japanese<asr_text>こんにちは") == (
        "Japanese",
        "こんにちは",
    )


def test_parse_no_tag_is_plain_text() -> None:
    assert parse_asr_output("  plain text  ") == ("", "plain text")


def test_parse_language_none_empty() -> None:
    assert parse_asr_output("language None<asr_text>") == ("", "")


def test_parse_forced_language_returns_plain_text() -> None:
    assert parse_asr_output("plain text", "Japanese") == ("Japanese", "plain text")


def test_parse_repairs_repetition_loop() -> None:
    raw = "language English<asr_text>" + "a" * 30 + "b"

    assert parse_asr_output(raw) == ("English", "ab")


def test_transcribe_batches_and_builds_segment_results(monkeypatch) -> None:
    monkeypatch.setattr(vllm_local, "_load_audio", lambda path: f"wav-{path.stem}")
    llm = _FakeLLM()
    backend = _backend(llm=llm, batch_size=2)
    chunks = [_chunk(index) for index in range(3)]

    results = backend.transcribe(chunks, None)

    assert llm.batch_sizes == [2, 1]
    assert [result.chunk_id for result in results] == [
        "chunk-000000",
        "chunk-000001",
        "chunk-000002",
    ]
    for result in results:
        assert result.alignment == "segment"
        assert result.words == ()
        assert result.language == "English"
        assert result.text == "ok"
        assert result.error is None


def test_transcribe_one_failure_isolated(monkeypatch) -> None:
    monkeypatch.setattr(vllm_local, "_load_audio", lambda path: f"wav-{path.stem}")
    llm = _FakeLLM(fail_on_wav="wav-chunk-000001")
    backend = _backend(llm=llm, batch_size=2)
    chunks = [_chunk(index) for index in range(2)]

    results = backend.transcribe(chunks, None)

    good, bad = results
    assert good.chunk_id == "chunk-000000"
    assert good.text == "ok"
    assert good.alignment == "segment"
    assert bad.chunk_id == "chunk-000001"
    assert bad.text == ""
    assert bad.alignment == "none"
    assert bad.error is not None
    assert "boom" in bad.error


def test_transcribe_forced_language_maps_to_canonical_name(monkeypatch) -> None:
    monkeypatch.setattr(vllm_local, "_load_audio", lambda path: "wav")
    llm = _FakeLLM(text="plain text")
    backend = _backend(llm=llm, batch_size=1)

    result = backend.transcribe([_chunk(0)], "ja")[0]

    assert result.language == "Japanese"
    assert result.text == "plain text"


class _RecordingBackend:
    calls: ClassVar[list[dict]] = []

    def __init__(self, model_id, *, batch_size, max_new_tokens, gpu_memory_utilization):
        type(self).calls.append(
            {
                "model_id": model_id,
                "batch_size": batch_size,
                "max_new_tokens": max_new_tokens,
                "gpu_memory_utilization": gpu_memory_utilization,
            }
        )


def _request(**overrides):
    values = {
        "asr_model": "model-id",
        "aligner_model": "aligner-id",
        "batch_size": 4,
        "max_new_tokens": 12,
        "gpu_memory_utilization": 0.5,
        "align": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_factory_passes_fields_and_warns_on_alignment(
    monkeypatch,
    caplog,
) -> None:
    _RecordingBackend.calls = []
    monkeypatch.setattr(vllm_local, "QwenVLLMLocalBackend", _RecordingBackend)

    with caplog.at_level(logging.WARNING):
        backend = asr.build_asr_backend(_request())

    assert isinstance(backend, _RecordingBackend)
    assert _RecordingBackend.calls == [
        {
            "model_id": "model-id",
            "batch_size": 4,
            "max_new_tokens": 12,
            "gpu_memory_utilization": 0.5,
        }
    ]
    assert any(
        "alignment" in record.getMessage().lower() for record in caplog.records
    )


def test_factory_surfaces_install_hint(monkeypatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "transcription_pipeline.stages.vllm_local",
        None,
    )

    with pytest.raises(ImportError, match="uv sync --extra local"):
        asr.build_asr_backend(_request(align=False))


class _RecordingLLM:
    def __init__(self, recorded: list[dict]) -> None:
        self.recorded = recorded

    def __call__(self, **kwargs):
        self.recorded.append(kwargs)
        return object()


def _install_fake_engine_modules(monkeypatch, recorded: list[dict]) -> None:
    vllm = types.ModuleType("vllm")
    vllm.LLM = _RecordingLLM(recorded)
    vllm.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)

    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda model_id: _FakeProcessor()
    )

    torch = types.ModuleType("torch")
    torch.cuda = SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
    )

    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_rocm_sets_conservative_env_defaults(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_USE_AITER", raising=False)
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    recorded: list[dict] = []
    _install_fake_engine_modules(monkeypatch, recorded)
    monkeypatch.setattr(asr, "detect_platform", lambda: "rocm")

    QwenVLLMLocalBackend(
        "model-id",
        batch_size=2,
        max_new_tokens=8,
        gpu_memory_utilization=0.5,
    )

    assert os.environ["VLLM_ROCM_USE_AITER"] == "0"
    assert os.environ["VLLM_ATTENTION_BACKEND"] == "TRITON_ATTN"
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert recorded[0]["enforce_eager"] is True
    assert recorded[0]["max_num_seqs"] == 1
    assert recorded[0]["limit_mm_per_prompt"] == {"audio": 1}


def test_cuda_does_not_set_rocm_env_defaults(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_USE_AITER", raising=False)
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    recorded: list[dict] = []
    _install_fake_engine_modules(monkeypatch, recorded)
    monkeypatch.setattr(asr, "detect_platform", lambda: "cuda")

    QwenVLLMLocalBackend(
        "model-id",
        batch_size=2,
        max_new_tokens=8,
        gpu_memory_utilization=0.5,
    )

    assert "VLLM_ROCM_USE_AITER" not in os.environ
    assert "VLLM_ATTENTION_BACKEND" not in os.environ
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_spawn_env_default_respects_user_value(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    recorded: list[dict] = []
    _install_fake_engine_modules(monkeypatch, recorded)
    monkeypatch.setattr(asr, "detect_platform", lambda: "cuda")

    QwenVLLMLocalBackend(
        "model-id",
        batch_size=2,
        max_new_tokens=8,
        gpu_memory_utilization=0.5,
    )

    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"
