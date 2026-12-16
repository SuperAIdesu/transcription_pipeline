from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

import pytest

from transcription_pipeline import job, local_runner
from transcription_pipeline.artifacts import read_json, read_jsonl
from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.models import (
    ChunkResult,
    DiarizationResult,
    SpeakerTurn,
    SpeechRegion,
    Word,
)


def _request(
    tmp_path: Path,
    **overrides,
) -> tuple[TranscriptionRequest, Path]:
    job_id = overrides.pop("job_id", "job-local")
    job_dir = tmp_path / "out" / job_id
    values = {
        "input_path": str(tmp_path / "input.wav"),
        "job_id": job_id,
        "job_dir": str(job_dir),
        "backend": "local",
        "formats": ("json", "txt", "srt", "vtt", "rttm"),
        "batch_size": 2,
    }
    values.update(overrides)
    return TranscriptionRequest(**values), job_dir


def _diarization() -> dict:
    return DiarizationResult(
        speakers=("SPEAKER_00",),
        turns=(SpeakerTurn(0.0, 3.0, "SPEAKER_00"),),
        exclusive_turns=(SpeakerTurn(0.0, 3.0, "SPEAKER_00"),),
        speech_regions=(SpeechRegion(0.0, 3.0),),
        coverage=1.0,
    ).to_dict()


def _chunk_rows(job_dir: Path, count: int) -> list[dict]:
    return [
        {
            "id": f"chunk-{index:06d}",
            "start": float(index),
            "end": float(index + 1),
            "speaker": "SPEAKER_00",
            "duration": 1.0,
            "audio_path": str(
                job_dir / "work" / "chunks" / f"chunk-{index:06d}.wav"
            ),
        }
        for index in range(count)
    ]


def _results(count: int) -> list[ChunkResult]:
    return [
        ChunkResult(
            chunk_id=f"chunk-{index:06d}",
            language="English",
            text=f"text {index}",
            words=(Word(f"text{index}", float(index), float(index) + 0.5),),
            alignment="word",
        )
        for index in range(count)
    ]


def _stub_stages(monkeypatch, job_dir: Path, chunk_rows: list[dict]) -> dict:
    # The dependency guard has its own test; keep these stage-focused tests
    # independent of whether the dev environment has the optional local extra.
    monkeypatch.setattr(local_runner, "_require_local_deps", lambda: None)
    prepared = {
        "canonical_path": str(job_dir / "work" / "audio" / "16k_mono.wav"),
        "duration": float(len(chunk_rows)),
        "sha256": "stub-sha",
        "staged_path": "stub",
    }
    monkeypatch.setattr(
        local_runner, "prepare_audio_impl", lambda *args, **kwargs: prepared
    )
    monkeypatch.setattr(
        local_runner, "diarize_impl", lambda *args, **kwargs: _diarization()
    )
    monkeypatch.setattr(
        local_runner,
        "chunk_audio_impl",
        lambda *args, **kwargs: chunk_rows,
    )
    return prepared


class FakeBackend:
    def __init__(self, results: list[ChunkResult], *, reverse: bool = False) -> None:
        self._by_id = {result.chunk_id: result for result in results}
        self._reverse = reverse
        self.calls: list[list[str]] = []
        self.closed = False

    def transcribe(self, chunks, language, context=""):
        self.calls.append([chunk.id for chunk in chunks])
        results = [self._by_id[chunk.id] for chunk in chunks]
        return list(reversed(results)) if self._reverse else results

    def close(self) -> None:
        self.closed = True


def test_run_local_preserves_order_and_writes_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request, job_dir = _request(tmp_path)
    chunk_rows = _chunk_rows(job_dir, 3)
    _stub_stages(monkeypatch, job_dir, chunk_rows)
    backend = FakeBackend(_results(3), reverse=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("remote-only code path was invoked")

    monkeypatch.setattr(local_runner, "build_asr_backend", lambda req: backend)
    monkeypatch.setattr(job.ray, "init", forbidden)
    monkeypatch.setattr(job, "upload_artifacts", forbidden)

    run_dir = local_runner.run_local(request)

    assert run_dir == job_dir / "run"
    assert backend.calls == [
        ["chunk-000000", "chunk-000001"],
        ["chunk-000002"],
    ]
    assert backend.closed is True

    alignment = read_jsonl(run_dir / "alignment.jsonl")
    assert [row["chunk_id"] for row in alignment] == [
        "chunk-000000",
        "chunk-000001",
        "chunk-000002",
    ]
    assert [row["text"] for row in alignment] == ["text 0", "text 1", "text 2"]

    asr = read_jsonl(run_dir / "asr.jsonl")
    assert [row["chunk_id"] for row in asr] == [
        "chunk-000000",
        "chunk-000001",
        "chunk-000002",
    ]
    assert [row["words"] for row in asr] == [[], [], []]

    for name in (
        "asr.jsonl",
        "alignment.jsonl",
        "transcript.json",
        "transcript.txt",
        "transcript.srt",
        "transcript.vtt",
        "diarization.rttm",
        "manifest.json",
    ):
        assert (run_dir / name).is_file(), name

    manifest = read_json(run_dir / "manifest.json")
    assert manifest["status"] == "succeeded"
    assert manifest["chunk_count"] == 3
    assert manifest["utterance_count"] == 1

    job_record = read_json(job_dir / "job.json")
    assert job_record["status"] == "succeeded"
    assert job_record["output_dir"] == str(run_dir)


def test_run_local_fail_fast_raises_on_failed_chunk(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request, job_dir = _request(tmp_path, fail_fast=True)
    chunk_rows = _chunk_rows(job_dir, 2)
    _stub_stages(monkeypatch, job_dir, chunk_rows)
    results = _results(2)
    results[1] = ChunkResult(chunk_id="chunk-000001", error="boom")
    backend = FakeBackend(results)
    monkeypatch.setattr(local_runner, "build_asr_backend", lambda req: backend)

    with pytest.raises(RuntimeError, match="first error: boom"):
        local_runner.run_local(request)

    assert backend.closed is True
    job_record = read_json(job_dir / "job.json")
    assert job_record["status"] == "failed"
    assert "boom" in job_record["error"]
    assert not (job_dir / "run" / "transcript.json").exists()


def test_run_local_surfaces_missing_backend_hint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request, job_dir = _request(tmp_path)
    _stub_stages(monkeypatch, job_dir, _chunk_rows(job_dir, 1))
    monkeypatch.setitem(
        sys.modules,
        "transcription_pipeline.stages.vllm_local",
        None,
    )

    with pytest.raises(ImportError, match="uv sync --extra local"):
        local_runner.run_local(request)


def test_run_local_requires_local_deps_before_any_stage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request, job_dir = _request(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("a stage ran before the dependency check")

    monkeypatch.setattr(local_runner, "prepare_audio_impl", forbidden)
    monkeypatch.setattr(local_runner, "diarize_impl", forbidden)
    monkeypatch.setattr(local_runner, "chunk_audio_impl", forbidden)
    monkeypatch.setattr(local_runner, "build_asr_backend", forbidden)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "vllm":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(local_runner.importlib.util, "find_spec", fake_find_spec)

    with pytest.raises(ImportError, match="uv sync --extra local"):
        local_runner.run_local(request)

    assert not (job_dir / "run").exists()


def test_run_local_writes_live_progress(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request, job_dir = _request(tmp_path, batch_size=2)
    chunk_rows = _chunk_rows(job_dir, 5)
    prepared = _stub_stages(monkeypatch, job_dir, chunk_rows)
    stages: list[str] = []

    def prepare(*args, **kwargs):
        stages.append(read_json(job_dir / "job.json")["stage"])
        return prepared

    def diarize(*args, **kwargs):
        stages.append(read_json(job_dir / "job.json")["stage"])
        return _diarization()

    def chunk(*args, **kwargs):
        stages.append(read_json(job_dir / "job.json")["stage"])
        return chunk_rows

    monkeypatch.setattr(local_runner, "prepare_audio_impl", prepare)
    monkeypatch.setattr(local_runner, "diarize_impl", diarize)
    monkeypatch.setattr(local_runner, "chunk_audio_impl", chunk)

    snapshots: list[dict] = []

    class ProgressBackend(FakeBackend):
        def transcribe(self, chunks, language, context=""):
            snapshots.append(read_json(job_dir / "job.json"))
            return super().transcribe(chunks, language, context)

    backend = ProgressBackend(_results(5))
    monkeypatch.setattr(
        local_runner, "build_asr_backend", lambda req: backend
    )

    local_runner.run_local(request)

    assert stages == ["prepare", "diarize", "chunk"]
    assert [snapshot["stage"] for snapshot in snapshots] == [
        "transcribe",
        "transcribe",
        "transcribe",
    ]
    assert [snapshot["chunks_done"] for snapshot in snapshots] == [0, 2, 4]
    assert [snapshot["chunks_total"] for snapshot in snapshots] == [5, 5, 5]

    final = read_json(job_dir / "job.json")
    assert final["status"] == "succeeded"
    assert final["stage"] == "assemble"
    assert final["chunks_done"] == 5
    assert final["chunks_total"] == 5


def test_run_local_cancel_between_stages_marks_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request, job_dir = _request(tmp_path)
    chunk_rows = _chunk_rows(job_dir, 2)
    prepared = _stub_stages(monkeypatch, job_dir, chunk_rows)
    cancel = threading.Event()
    diarize_calls: list[bool] = []

    def prepare(*args, **kwargs):
        cancel.set()
        return prepared

    def diarize(*args, **kwargs):
        diarize_calls.append(True)
        return _diarization()

    monkeypatch.setattr(local_runner, "prepare_audio_impl", prepare)
    monkeypatch.setattr(local_runner, "diarize_impl", diarize)

    with pytest.raises(RuntimeError, match="cancelled"):
        local_runner.run_local(request, cancel=cancel)

    assert diarize_calls == []
    record = read_json(job_dir / "job.json")
    assert record["status"] == "failed"
    assert "cancelled" in record["error"]
