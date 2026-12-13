from __future__ import annotations

import json
from pathlib import Path

from transcription_pipeline import local_runner
from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.local_client import (
    LocalJobHandle,
    LocalTranscriptionClient,
)


def _request(tmp_path: Path, **overrides) -> TranscriptionRequest:
    values = {"input_path": str(tmp_path / "input.wav")}
    values.update(overrides)
    return TranscriptionRequest(**values)


def _write_success(request: TranscriptionRequest) -> Path:
    job_dir = Path(request.job_dir)
    run_dir = request.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "transcript.txt").write_text("hello world", encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps({"status": "succeeded", "chunk_count": 1}),
        encoding="utf-8",
    )
    (job_dir / "job.json").write_text(
        json.dumps({"status": "succeeded"}), encoding="utf-8"
    )
    return run_dir


def test_submit_sets_job_id_and_job_dir(tmp_path: Path, monkeypatch) -> None:
    calls: list[TranscriptionRequest] = []

    def fake_run(request: TranscriptionRequest) -> Path:
        calls.append(request)
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    client = LocalTranscriptionClient(tmp_path / "runs")
    handle = client.submit(_request(tmp_path))

    assert isinstance(handle, LocalJobHandle)
    assert len(handle.job_id) == 32
    assert handle.request.backend == "local"
    assert Path(handle.request.job_dir) == (
        tmp_path / "runs" / "jobs" / handle.job_id
    )
    assert handle.job_id == calls[0].job_id
    assert calls[0].backend == "local"
    assert handle.status_value() == "SUCCEEDED"
    assert handle.wait() == "SUCCEEDED"


def test_manifest_and_fetch_and_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        local_runner, "run_local", lambda request: _write_success(request)
    )

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(_request(tmp_path))

    assert handle.manifest()["chunk_count"] == 1

    target = handle.fetch(tmp_path / "out")
    assert target == tmp_path / "out"
    assert (target / "transcript.txt").read_text(encoding="utf-8") == "hello world"

    job_dir = Path(handle.request.job_dir)
    assert job_dir.is_dir()
    handle.cleanup(delete_s3=False, delete_remote=False)
    assert not job_dir.exists()

    assert handle.cancel() is False


def test_status_and_logs_come_from_job_json(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(request: TranscriptionRequest) -> Path:
        job_dir = Path(request.job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "job.json").write_text(
            json.dumps({"status": "failed", "error": "boom"}),
            encoding="utf-8",
        )
        request.run_dir.mkdir(parents=True, exist_ok=True)
        return request.run_dir

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(_request(tmp_path))

    assert handle.status_value() == "FAILED"
    assert handle.wait(timeout=10) == "FAILED"
    assert "boom" in handle.logs()


def test_run_exception_returns_failed_handle(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(request: TranscriptionRequest) -> Path:
        Path(request.job_dir).mkdir(parents=True, exist_ok=True)
        (Path(request.job_dir) / "job.json").write_text(
            json.dumps({"status": "failed", "error": "RuntimeError: boom"}),
            encoding="utf-8",
        )
        raise RuntimeError("boom")

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(_request(tmp_path))

    assert handle.status_value() == "FAILED"
    assert "RuntimeError: boom" in handle.logs()
    assert handle.manifest() == {}
    target = handle.fetch(tmp_path / "out")
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_cleanup_after_failed_run_removes_job_dir(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(request: TranscriptionRequest) -> Path:
        Path(request.job_dir).mkdir(parents=True, exist_ok=True)
        raise RuntimeError("boom")

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(_request(tmp_path))
    job_dir = Path(handle.request.job_dir)
    assert job_dir.is_dir()

    handle.cleanup()
    assert not job_dir.exists()
