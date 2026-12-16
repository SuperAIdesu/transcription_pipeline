from __future__ import annotations

import asyncio
import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.gui import session
from transcription_pipeline.gui.forms import (
    GuiError,
    JobDraft,
    OutputDirNotEmpty,
    default_backend,
    default_output_dir,
    is_nonempty_dir,
    request_defaults,
    resolve_output_dir,
    safe_remove_dir,
)


def test_draft_defaults_match_core_request() -> None:
    draft = JobDraft(input_path="/data/inputs/meeting.mp3")
    request = draft.to_request()
    reference = TranscriptionRequest(input_path="/data/inputs/meeting.mp3")

    assert request.input_path == "/data/inputs/meeting.mp3"
    assert request.formats == reference.formats
    assert request.hotwords == ()
    assert request.align == reference.align
    assert request.fail_fast == reference.fail_fast
    assert request.diarization_model == reference.diarization_model
    assert request.asr_model == reference.asr_model
    assert request.aligner_model == reference.aligner_model
    assert request.max_chunk_s == reference.max_chunk_s
    assert request.min_speech_s == reference.min_speech_s
    assert request.merge_speech_gap_s == reference.merge_speech_gap_s
    assert request.min_turn_s == reference.min_turn_s
    assert request.min_chunk_s == reference.min_chunk_s
    assert request.pad_s == reference.pad_s
    assert request.merge_chunk_gap_s == reference.merge_chunk_gap_s
    assert request.utterance_gap_s == reference.utterance_gap_s
    assert request.max_utterance_s == reference.max_utterance_s
    assert request.batch_size == reference.batch_size
    assert request.max_new_tokens == reference.max_new_tokens
    assert request.gpu_memory_utilization == reference.gpu_memory_utilization
    assert request.max_gpu_workers == reference.max_gpu_workers


def test_request_defaults_exposes_dataclass_defaults() -> None:
    defaults = request_defaults()
    assert defaults["formats"] == TranscriptionRequest(input_path="x").formats
    assert defaults["max_chunk_s"] == 30.0
    assert defaults["min_turn_s"] == 0.4
    assert defaults["backend"] == "remote"
    assert "input_path" not in defaults


def test_backend_defaults_to_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)
    assert default_backend() == "remote"
    assert JobDraft(input_path="/data/meeting.mp3").to_request().backend == "remote"


def test_backend_passes_through_to_request() -> None:
    draft = JobDraft(input_path="/data/meeting.mp3", backend="local")
    assert draft.to_request().backend == "local"


def test_backend_is_normalized() -> None:
    draft = JobDraft(input_path="/data/meeting.mp3", backend=" Local ")
    assert draft.to_request().backend == "local"


def test_invalid_backend_is_rejected() -> None:
    draft = JobDraft(input_path="/data/meeting.mp3", backend="cluster")
    with pytest.raises(GuiError, match="Unsupported backend"):
        draft.to_request()


def test_default_backend_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    assert default_backend() == "local"
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "bogus")
    assert default_backend() == "remote"
    monkeypatch.delenv("TRANSCRIPTION_BACKEND")
    assert default_backend() == "remote"


def test_json_is_always_requested() -> None:
    draft = JobDraft(input_path="/data/meeting.mp3", formats=("srt",))
    request = draft.to_request()
    assert request.formats == ("json", "srt")


def test_blank_formats_fall_back_to_json() -> None:
    draft = JobDraft(input_path="/data/meeting.mp3", formats=())
    assert draft.to_request().formats == ("json",)


def test_invalid_format_is_rejected() -> None:
    draft = JobDraft(input_path="/data/meeting.mp3", formats=("docx",))
    with pytest.raises(GuiError, match="Unsupported format"):
        draft.to_request()


def test_invalid_speaker_range_uses_core_validation() -> None:
    draft = JobDraft(
        input_path="/data/meeting.mp3",
        min_speakers=5,
        max_speakers=2,
    )
    with pytest.raises(ValueError, match="min_speakers"):
        draft.to_request()


def test_exact_and_range_speakers_are_mutually_exclusive() -> None:
    draft = JobDraft(
        input_path="/data/meeting.mp3",
        num_speakers=2,
        min_speakers=1,
    )
    with pytest.raises(GuiError, match="either an exact speaker count"):
        draft.to_request()


def test_empty_input_path_is_rejected() -> None:
    with pytest.raises(GuiError, match="input path"):
        JobDraft(input_path="   ").to_request()


def test_empty_model_is_rejected() -> None:
    draft = JobDraft(input_path="/data/meeting.mp3", asr_model=" ")
    with pytest.raises(GuiError, match="ASR model"):
        draft.to_request()


def test_hotwords_are_parsed() -> None:
    draft = JobDraft(
        input_path="/data/meeting.mp3",
        hotwords=("Nvidia, Blackwell", "nvidia"),
    )
    assert draft.to_request().hotwords == ("Nvidia", "Blackwell")


def test_default_output_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert (
        default_output_dir("/data/inputs/meeting.mp3")
        == (tmp_path / "runs" / "meeting").resolve()
    )


def test_resolve_output_dir_relative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert (
        resolve_output_dir("runs/custom", "/data/meeting.mp3")
        == (tmp_path / "runs" / "custom").resolve()
    )
    assert (
        resolve_output_dir("", "/data/meeting.mp3")
        == (tmp_path / "runs" / "meeting").resolve()
    )


def test_resolve_output_dir_rejects_file(tmp_path: Path) -> None:
    target = tmp_path / "meeting"
    target.write_text("not a directory", encoding="utf-8")
    with pytest.raises(GuiError, match="not a directory"):
        resolve_output_dir(target, "/data/meeting.mp3")


def test_is_nonempty_dir(tmp_path: Path) -> None:
    assert is_nonempty_dir(tmp_path) is False
    (tmp_path / "file.txt").write_text("x", encoding="utf-8")
    assert is_nonempty_dir(tmp_path) is True


def test_safe_remove_dir_removes_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "runs" / "meeting"
    target.mkdir(parents=True)
    (target / "transcript.json").write_text("{}", encoding="utf-8")
    safe_remove_dir(target)
    assert not target.exists()


def test_safe_remove_dir_protects_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(GuiError, match="current directory"):
        safe_remove_dir(tmp_path)


def test_output_dir_not_empty_error_includes_path(tmp_path: Path) -> None:
    error = OutputDirNotEmpty(tmp_path)
    assert str(tmp_path) in str(error)


def test_preflight_reports_local_unavailable_without_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args, **kwargs):
        if name == "vllm":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(session.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(
        "transcription_pipeline.asr.detect_platform", lambda: "rocm"
    )

    result = session.preflight()

    hint = "uv sync --extra gui --extra local"
    assert result.local_available is False
    assert result.can_submit("local") is False
    assert hint in result.local_detail
    assert any(hint in warning for warning in result.local_warnings)


class _ProgressHandle:
    def __init__(
        self,
        request: TranscriptionRequest,
        *,
        status: str = "RUNNING",
        progress: dict | None = None,
        logs: str = "",
    ) -> None:
        self.request = request
        self.job_id = request.job_id
        self.remote_job_dir = request.job_dir
        self._status = status
        self._progress = dict(progress or {})
        self._logs = logs

    def status_value(self) -> str:
        return self._status

    def progress(self) -> dict:
        return dict(self._progress)

    def logs(self) -> str:
        return self._logs

    def fetch(self, local_dir: str | Path) -> Path:
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def cleanup(self, *, delete_s3: bool = True, delete_remote: bool = True) -> None:
        pass


class _RemoteHandle:
    def __init__(
        self,
        request: TranscriptionRequest,
        *,
        status: str = "RUNNING",
        logs: str = "",
    ) -> None:
        self.request = request
        self.job_id = request.job_id
        self.remote_job_dir = request.job_dir
        self._status = status
        self._logs = logs

    def status_value(self) -> str:
        return self._status

    def logs(self) -> str:
        return self._logs

    def fetch(self, local_dir: str | Path) -> Path:
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def cleanup(self, *, delete_s3: bool = True, delete_remote: bool = True) -> None:
        pass


class _FakeClient:
    def __init__(self, handle) -> None:
        self.handle = handle

    def submit(self, request: TranscriptionRequest):
        submitted = replace(
            request,
            job_id="job-live",
            job_dir="/tmp/job-live",
        )
        self.handle.request = submitted
        self.handle.job_id = submitted.job_id
        self.handle.remote_job_dir = submitted.job_dir
        return self.handle


async def _poll_until_stage(session, stage: str) -> None:
    for _ in range(300):
        record = session.record
        if record is not None and record.stage == stage:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"stage never reached {stage!r}")


def test_poller_applies_local_progress(tmp_path: Path) -> None:
    request = TranscriptionRequest(
        input_path="/data/meeting.mp3", backend="local"
    )
    handle = _ProgressHandle(
        request,
        progress={"stage": "transcribe", "chunks_done": 2, "chunks_total": 5},
    )
    client = _FakeClient(handle)
    job = session.JobSession(
        client_factory=lambda _connection: client,
        local_client_factory=lambda: client,
        poll_interval=0.01,
        log_interval=0.0,
    )

    async def scenario():
        await job.submit(
            request, tmp_path / "out", session.ConnectionSettings()
        )
        await _poll_until_stage(job, "Transcribing")
        record = job.record
        await job.shutdown()
        return record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.status == "RUNNING"
    assert record.stage == "Transcribing"
    assert record.chunks_done == 2
    assert record.chunks_total == 5


def test_poller_leaves_remote_handles_unchanged(tmp_path: Path) -> None:
    request = TranscriptionRequest(input_path="/data/meeting.mp3")
    handle = _RemoteHandle(
        request,
        logs="INFO preparing audio\nINFO running diarization\n",
    )
    client = _FakeClient(handle)
    job = session.JobSession(
        client_factory=lambda _connection: client,
        poll_interval=0.01,
        log_interval=0.0,
    )

    async def scenario():
        await job.submit(
            request, tmp_path / "out", session.ConnectionSettings()
        )
        await _poll_until_stage(job, "Diarizing")
        record = job.record
        await job.shutdown()
        return record

    record = asyncio.run(scenario())
    assert record is not None
    assert record.status == "RUNNING"
    assert record.stage == "Diarizing"
    assert record.chunks_done is None
    assert record.chunks_total is None
