from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.gui.forms import GuiError, OutputDirNotEmpty
from transcription_pipeline.gui.session import (
    ConnectionSettings,
    JobRecord,
    JobSession,
)


class FakeHandle:
    def __init__(
        self,
        request: TranscriptionRequest,
        *,
        statuses: list[str],
        logs: str = "",
        fail_fetch: bool = False,
        fail_cleanup: bool = False,
        after_cancel: list[str] | None = None,
    ) -> None:
        self.request = request
        self.job_id = request.job_id
        self.remote_job_dir = request.job_dir
        self._statuses = list(statuses)
        self._current = self._statuses[0] if self._statuses else "PENDING"
        self.logs_text = logs
        self.fail_fetch = fail_fetch
        self.fail_cleanup = fail_cleanup
        self.after_cancel = after_cancel
        self.fetch_calls: list[Path] = []
        self.cleanup_calls: list[tuple[bool, bool]] = []
        self.cancel_calls = 0

    def status_value(self) -> str:
        if self._statuses:
            self._current = self._statuses.pop(0)
        return self._current

    def logs(self) -> str:
        return self.logs_text

    def fetch(self, local_dir: str | Path) -> Path:
        target = Path(local_dir)
        self.fetch_calls.append(target)
        if self.fail_fetch:
            target.mkdir(parents=True, exist_ok=True)
            (target / "partial.txt").write_text("partial", encoding="utf-8")
            raise RuntimeError("fetch failed")
        target.mkdir(parents=True, exist_ok=True)
        transcript = {
            "schema_version": 1,
            "source": {"path": self.request.input_path, "duration": 12.0},
            "speakers": ["SPEAKER_00"],
            "utterances": [
                {
                    "id": "u1",
                    "speaker": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "text": "hello",
                    "language": "English",
                    "words": [{"text": "hello", "start": 0.1, "end": 0.4}],
                }
            ],
        }
        manifest = {
            "job_id": self.job_id,
            "source": {"path": self.request.input_path, "duration": 12.0},
            "speakers": ["SPEAKER_00"],
            "utterance_count": 1,
            "chunk_count": 1,
        }
        (target / "transcript.json").write_text(
            json.dumps(transcript), encoding="utf-8"
        )
        (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (target / "transcript.txt").write_text("hello\n", encoding="utf-8")
        return target

    def cleanup(self, *, delete_s3: bool = True, delete_remote: bool = True) -> None:
        self.cleanup_calls.append((delete_s3, delete_remote))
        if self.fail_cleanup:
            raise RuntimeError("cleanup failed")

    def cancel(self) -> bool:
        self.cancel_calls += 1
        if self.after_cancel is not None:
            self._statuses = list(self.after_cancel)
        return True


class FakeClient:
    def __init__(self, handle_factory: Any) -> None:
        self.handle_factory = handle_factory
        self.submit_calls: list[TranscriptionRequest] = []
        self.handle: FakeHandle | None = None

    def submit(self, request: TranscriptionRequest) -> FakeHandle:
        self.submit_calls.append(request)
        submitted = replace(
            request,
            job_id="job123",
            job_dir="/data/transcription/jobs/job123",
        )
        self.handle = self.handle_factory(submitted)
        self.handle.request = submitted
        self.handle.job_id = submitted.job_id
        self.handle.remote_job_dir = submitted.job_dir
        return self.handle


def _session(client: FakeClient, **kwargs: Any) -> JobSession:
    kwargs.setdefault("poll_interval", 0.01)
    kwargs.setdefault("log_interval", 0.0)
    return JobSession(
        client_factory=lambda _connection: client,
        **kwargs,
    )


async def _wait_for_poller(session: JobSession, timeout: float = 3.0) -> None:
    poller = session._poller
    assert poller is not None
    await asyncio.wait_for(poller, timeout=timeout)


def test_connection_settings_are_normalized(tmp_path: Path) -> None:
    normalized = ConnectionSettings(
        ray_address=" http://localhost:8265/ ",
        remote_root="/data/transcription/",
        code_dir=str(tmp_path),
        python_executable=" ",
        venv_python=" /data/venvs/transcription/bin/python ",
    ).normalized()
    assert normalized.ray_address == "http://localhost:8265"
    assert normalized.remote_root == "/data/transcription"
    assert normalized.code_dir == str(tmp_path)
    assert normalized.python_executable == "python"
    assert normalized.venv_python == "/data/venvs/transcription/bin/python"

    with pytest.raises(GuiError, match="code directory"):
        ConnectionSettings(code_dir=str(tmp_path / "missing")).normalized()
    with pytest.raises(GuiError, match="Ray address"):
        ConnectionSettings(ray_address=" ").normalized()
    with pytest.raises(GuiError, match="remote root"):
        ConnectionSettings(remote_root=" ").normalized()


def test_success_fetches_then_cleans(tmp_path: Path) -> None:
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "RUNNING", "SUCCEEDED"],
        logs=(
            "INFO preparing audio\n"
            "INFO running diarization\n"
            "INFO building chunks\n"
            "INFO transcribing 1 chunks\n"
            "INFO uploading 3 artifacts\n"
        ),
    )
    client = FakeClient(lambda request: handle)
    session = _session(client)

    async def scenario():
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            tmp_path / "out",
            ConnectionSettings(),
        )
        await _wait_for_poller(session)
        return session.record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.status == "SUCCEEDED"
    assert record.stage == "Complete"
    assert record.fetched is True
    assert record.cleaned is True
    assert record.transcript is not None
    assert "transcript.json" in record.artifacts
    assert len(handle.fetch_calls) == 1
    assert handle.cleanup_calls == [(True, True)]
    assert record.request["job_id"] == "job123"
    assert record.completed_at is not None


def test_fetch_failure_skips_cleanup_and_can_clean_manually(tmp_path: Path) -> None:
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "SUCCEEDED"],
        fail_fetch=True,
    )
    client = FakeClient(lambda request: handle)
    session = _session(client)

    async def scenario():
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            tmp_path / "out",
            ConnectionSettings(),
        )
        await _wait_for_poller(session)
        assert session.record is not None
        assert session.record.fetched is False
        assert session.record.cleaned is False
        assert session.record.stage == "Download failed"
        assert "Could not download" in (session.record.error or "")
        assert handle.cleanup_calls == []
        assert await session.cleanup() is True
        return session.record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.cleaned is True
    assert handle.cleanup_calls == [(True, True)]


def test_manual_fetch_after_partial_download_replaces_partial_files(
    tmp_path: Path,
) -> None:
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "SUCCEEDED"],
        fail_fetch=True,
    )
    client = FakeClient(lambda request: handle)
    session = _session(client)
    output = tmp_path / "out"

    async def scenario():
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            output,
            ConnectionSettings(),
        )
        await _wait_for_poller(session)
        assert session.record is not None
        assert session.record.fetched is False
        assert (output / "partial.txt").is_file()
        handle.fail_fetch = False
        await session.fetch_results()
        return session.record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.fetched is True
    assert record.cleaned is True
    assert not (output / "partial.txt").exists()
    assert (output / "transcript.json").is_file()


def test_cleanup_failure_keeps_results_and_warns(tmp_path: Path) -> None:
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "SUCCEEDED"],
        fail_cleanup=True,
    )
    client = FakeClient(lambda request: handle)
    session = _session(client)

    async def scenario():
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            tmp_path / "out",
            ConnectionSettings(),
        )
        await _wait_for_poller(session)
        assert session.record is not None
        assert session.record.fetched is True
        assert session.record.cleaned is False
        assert session.record.error is None
        assert "Cleanup failed" in (session.record.warning or "")
        assert session.record.stage == "Complete"
        handle.fail_cleanup = False
        assert await session.cleanup() is True
        return session.record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.cleaned is True
    assert record.warning is None


def test_failed_job_keeps_artifacts_until_manual_cleanup(tmp_path: Path) -> None:
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "RUNNING", "FAILED"],
        logs="INFO preparing audio\nRuntimeError: boom",
    )
    client = FakeClient(lambda request: handle)
    session = _session(client)

    async def scenario():
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            tmp_path / "out",
            ConnectionSettings(),
        )
        await _wait_for_poller(session)
        assert session.record is not None
        assert session.record.status == "FAILED"
        assert session.record.stage == "Failed"
        assert "boom" in (session.record.error or "")
        assert handle.fetch_calls == []
        assert handle.cleanup_calls == []
        assert await session.cleanup() is True
        return session.record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.cleaned is True


def test_cancel_updates_status_and_stops_polling(tmp_path: Path) -> None:
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "RUNNING"],
        after_cancel=["STOPPED"],
    )
    client = FakeClient(lambda request: handle)
    session = _session(client, poll_interval=0.05)

    async def scenario():
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            tmp_path / "out",
            ConnectionSettings(),
        )
        for _ in range(100):
            if session.record is not None and session.record.status == "RUNNING":
                break
            await asyncio.sleep(0.01)
        assert session.record is not None
        assert session.record.status == "RUNNING"
        await session.cancel()
        await _wait_for_poller(session)
        return session.record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.status == "STOPPED"
    assert record.stage == "Stopped"
    assert handle.cancel_calls == 1
    assert handle.fetch_calls == []


def test_nonempty_output_requires_replace(tmp_path: Path) -> None:
    output = tmp_path / "out"
    output.mkdir()
    old_file = output / "old.txt"
    old_file.write_text("old", encoding="utf-8")
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "SUCCEEDED"],
    )
    client = FakeClient(lambda request: handle)
    session = _session(client)

    async def scenario():
        with pytest.raises(OutputDirNotEmpty):
            await session.submit(
                TranscriptionRequest(input_path="/data/meeting.mp3"),
                output,
                ConnectionSettings(),
            )
        assert client.submit_calls == []
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            output,
            ConnectionSettings(),
            replace=True,
        )
        await _wait_for_poller(session)
        return session.record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.fetched is True
    assert not old_file.exists()
    assert (output / "transcript.json").is_file()


def test_reset_returns_to_idle(tmp_path: Path) -> None:
    handle = FakeHandle(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        statuses=["PENDING", "SUCCEEDED"],
    )
    client = FakeClient(lambda request: handle)
    session = _session(client)

    async def scenario():
        await session.submit(
            TranscriptionRequest(input_path="/data/meeting.mp3"),
            tmp_path / "out",
            ConnectionSettings(),
        )
        await _wait_for_poller(session)
        assert session.record is not None
        await session.reset()
        assert session.record is None
        assert session.handle is None

    asyncio.run(scenario())


def test_downloading_stage_is_busy_and_blocks_reset_cleanup_and_fetch() -> None:
    session = _session(FakeClient(lambda request: FakeHandle(request, statuses=[])))
    session.record = JobRecord(status="SUCCEEDED", stage="Downloading")
    session.handle = object()

    async def scenario() -> None:
        assert session.is_busy
        with pytest.raises(GuiError, match="download"):
            await session.reset()
        with pytest.raises(GuiError, match="download"):
            await session.cleanup()
        with pytest.raises(GuiError, match="already being downloaded"):
            await session.fetch_results()

    asyncio.run(scenario())


def test_load_local_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "transcript.json").write_text(
        json.dumps(
            {
                "source": {"path": "/data/old.mp3", "duration": 4.0},
                "speakers": ["A"],
                "utterances": [
                    {
                        "speaker": "A",
                        "start": 0,
                        "end": 1,
                        "text": "hi",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(
        json.dumps({"source": {"path": "/data/old.mp3", "duration": 4.0}}),
        encoding="utf-8",
    )
    session = _session(FakeClient(lambda request: FakeHandle(request, statuses=[])))

    async def scenario():
        record = await session.load_local(run_dir)
        assert record.mode == "local"
        assert record.status == "LOCAL"
        assert record.transcript is not None
        assert record.fetched is True
        await session.reset()
        assert session.record is None

    asyncio.run(scenario())
