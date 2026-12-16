from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from transcription_pipeline import local_runner
from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.local_client import (
    LocalJobHandle,
    LocalTranscriptionClient,
)


@pytest.fixture(autouse=True)
def _stub_local_deps(monkeypatch):
    # The dependency guard has its own test; keep these submit-focused tests
    # independent of whether the dev environment has the optional local extra.
    monkeypatch.setattr(local_runner, "_require_local_deps", lambda: None)


def _request(tmp_path: Path, **overrides) -> TranscriptionRequest:
    values = {"input_path": str(tmp_path / "input.wav")}
    values.update(overrides)
    request = TranscriptionRequest(**values)
    # submit() now stages the input synchronously, so the source must exist.
    source = Path(request.input_path)
    if not source.exists():
        source.write_bytes(b"RIFF-fake-wav")
    return request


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


def _write_running(request: TranscriptionRequest, **progress) -> None:
    job_dir = Path(request.job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    record = {"status": "running", **progress}
    (job_dir / "job.json").write_text(json.dumps(record), encoding="utf-8")


def test_submit_returns_live_running_handle(
    tmp_path: Path, monkeypatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    calls: list[TranscriptionRequest] = []

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        calls.append(request)
        started.set()
        assert release.wait(10)
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    client = LocalTranscriptionClient(tmp_path / "runs")
    handle = client.submit(_request(tmp_path))

    assert started.wait(10)
    assert isinstance(handle, LocalJobHandle)
    assert handle.alive is True
    assert handle.status_value() == "RUNNING"
    assert len(handle.job_id) == 32
    assert handle.request.backend == "local"
    assert Path(handle.request.job_dir) == (
        tmp_path / "runs" / "jobs" / handle.job_id
    )
    assert handle.job_id == calls[0].job_id
    assert calls[0].backend == "local"

    release.set()
    assert handle.wait(timeout=10) == "SUCCEEDED"
    assert handle.alive is False


def test_progress_and_status_transition_after_run(
    tmp_path: Path, monkeypatch
) -> None:
    started = threading.Event()
    release = threading.Event()

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        _write_running(
            request,
            stage="transcribe",
            chunks_done=1,
            chunks_total=4,
        )
        started.set()
        assert release.wait(10)
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )

    assert started.wait(10)
    assert handle.progress() == {
        "stage": "transcribe",
        "chunks_done": 1,
        "chunks_total": 4,
    }
    assert handle.status_value() == "RUNNING"

    release.set()
    assert handle.wait(timeout=10) == "SUCCEEDED"
    assert handle.status_value() == "SUCCEEDED"


def test_wait_blocks_until_terminal(tmp_path: Path, monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        started.set()
        assert release.wait(10)
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )
    assert started.wait(10)

    result: dict[str, str] = {}

    def waiter() -> None:
        result["status"] = handle.wait(timeout=10)

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.1)
    assert thread.is_alive()
    assert result == {}

    release.set()
    thread.join(10)
    assert not thread.is_alive()
    assert result["status"] == "SUCCEEDED"


def test_wait_timeout_raises(tmp_path: Path, monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        started.set()
        assert release.wait(10)
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )
    assert started.wait(10)

    with pytest.raises(TimeoutError):
        handle.wait(timeout=0.05, poll_interval=0.01)

    release.set()
    assert handle.wait(timeout=10) == "SUCCEEDED"


def test_cancel_sets_event_and_run_ends_failed(
    tmp_path: Path, monkeypatch
) -> None:
    started = threading.Event()
    seen_cancel: list[threading.Event | None] = []

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        seen_cancel.append(cancel)
        started.set()
        assert cancel is not None
        while not cancel.wait(0.01):
            pass
        raise RuntimeError("cancelled")

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )
    assert started.wait(10)
    assert handle.alive is True

    assert handle.cancel() is True
    assert handle.wait(timeout=10) == "FAILED"
    assert "cancelled" in handle.logs()
    assert handle.cancel() is False
    assert seen_cancel and seen_cancel[0] is not None


def test_dependency_guard_failure_returns_failed_handle(
    tmp_path: Path, monkeypatch
) -> None:
    hint = (
        "The local backend requires the optional 'local' dependencies. "
        "Install them with `uv sync --extra local`."
    )

    def fake_guard() -> None:
        raise ImportError(hint)

    def forbidden(*args, **kwargs):
        raise AssertionError("run_local should not start without local deps")

    monkeypatch.setattr(local_runner, "_require_local_deps", fake_guard)
    monkeypatch.setattr(local_runner, "run_local", forbidden)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )

    assert handle.alive is False
    assert handle.status_value() == "FAILED"
    assert "uv sync --extra local" in handle.logs()


def test_manifest_and_fetch_and_cleanup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        local_runner,
        "run_local",
        lambda request, *, cancel=None: _write_success(request),
    )

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )
    assert handle.wait(timeout=10) == "SUCCEEDED"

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
    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        job_dir = Path(request.job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "job.json").write_text(
            json.dumps({"status": "failed", "error": "boom"}),
            encoding="utf-8",
        )
        request.run_dir.mkdir(parents=True, exist_ok=True)
        return request.run_dir

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )

    assert handle.wait(timeout=10) == "FAILED"
    assert handle.status_value() == "FAILED"
    assert "boom" in handle.logs()


def test_run_exception_returns_failed_handle(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        Path(request.job_dir).mkdir(parents=True, exist_ok=True)
        (Path(request.job_dir) / "job.json").write_text(
            json.dumps({"status": "failed", "error": "RuntimeError: boom"}),
            encoding="utf-8",
        )
        raise RuntimeError("boom")

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )

    assert handle.wait(timeout=10) == "FAILED"
    assert handle.status_value() == "FAILED"
    assert "RuntimeError: boom" in handle.logs()
    assert handle.manifest() == {}
    target = handle.fetch(tmp_path / "out")
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_cleanup_after_failed_run_removes_job_dir(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        Path(request.job_dir).mkdir(parents=True, exist_ok=True)
        raise RuntimeError("boom")

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        _request(tmp_path)
    )
    assert handle.wait(timeout=10) == "FAILED"
    job_dir = Path(handle.request.job_dir)
    assert job_dir.is_dir()

    handle.cleanup()
    assert not job_dir.exists()


def test_submit_stages_input_into_job_dir(
    tmp_path: Path, monkeypatch
) -> None:
    seen: list[TranscriptionRequest] = []

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        seen.append(request)
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    source = tmp_path / "upload.mp3"
    source.write_bytes(b"audio-bytes")

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        TranscriptionRequest(input_path=str(source))
    )
    assert handle.wait(timeout=10) == "SUCCEEDED"

    assert seen
    staged = Path(seen[0].input_path)
    assert staged == Path(handle.request.job_dir) / "input.mp3"
    assert staged.is_file()
    assert staged.read_bytes() == b"audio-bytes"
    assert staged != source
    assert Path(handle.request.input_path) == staged


def test_source_can_be_deleted_after_submit(
    tmp_path: Path, monkeypatch
) -> None:
    release = threading.Event()
    observed: dict[str, object] = {}

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        # Hold the run until the test has deleted the source file.
        assert release.wait(10)
        staged = Path(request.input_path)
        observed["path"] = staged
        observed["bytes"] = staged.read_bytes()
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    source = tmp_path / "upload.mp3"
    source.write_bytes(b"durable-audio")

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        TranscriptionRequest(input_path=str(source))
    )

    # Mirrors the GUI: the staged temp file disappears as soon as submit()
    # returns. The background run must be unaffected.
    source.unlink()
    assert not source.exists()

    release.set()
    assert handle.wait(timeout=10) == "SUCCEEDED"
    assert observed["bytes"] == b"durable-audio"
    assert observed["path"] == Path(handle.request.job_dir) / "input.mp3"


def test_staging_failure_returns_failed_handle(
    tmp_path: Path, monkeypatch
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("run_local should not start when staging fails")

    monkeypatch.setattr(local_runner, "run_local", forbidden)

    missing = tmp_path / "missing.wav"
    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        TranscriptionRequest(input_path=str(missing))
    )

    assert handle.alive is False
    assert handle.status_value() == "FAILED"
    assert f"Could not stage input {missing}" in handle.logs()


def test_submit_sets_input_name_from_source(
    tmp_path: Path, monkeypatch
) -> None:
    seen: list[TranscriptionRequest] = []

    def fake_run(
        request: TranscriptionRequest,
        *,
        cancel: threading.Event | None = None,
    ) -> Path:
        seen.append(request)
        return _write_success(request)

    monkeypatch.setattr(local_runner, "run_local", fake_run)

    source = tmp_path / "recording.flac"
    source.write_bytes(b"flac-bytes")

    handle = LocalTranscriptionClient(tmp_path / "runs").submit(
        TranscriptionRequest(input_path=str(source))
    )
    assert handle.wait(timeout=10) == "SUCCEEDED"

    assert seen[0].input_name == "recording.flac"
    assert handle.request.input_name == "recording.flac"
