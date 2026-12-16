from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..client import RayTranscriptionClient, _detect_source_dir
from ..config import TranscriptionRequest, load_hf_token
from ..s3 import S3Config
from .forms import (
    GuiError,
    OutputDirNotEmpty,
    is_nonempty_dir,
    safe_remove_dir,
)
from .stages import (
    error_summary,
    is_active_status,
    is_terminal_status,
    normalize_status,
    parse_stage,
    strip_ansi,
    tail_lines,
)
from .transcript import LoadedRun, load_run, manifest_summary


@dataclass(frozen=True, slots=True)
class ConnectionSettings:
    ray_address: str = "http://localhost:8265"
    remote_root: str = "/data/transcription"
    code_dir: str | None = None
    python_executable: str = "python"
    venv_python: str | None = None

    @classmethod
    def from_env(cls) -> ConnectionSettings:
        return cls(
            ray_address=os.getenv("TRANSCRIPTION_RAY_ADDRESS", "http://localhost:8265"),
            remote_root=os.getenv("TRANSCRIPTION_REMOTE_ROOT", "/data/transcription"),
            code_dir=os.getenv("TRANSCRIPTION_CODE_DIR") or None,
            python_executable=os.getenv("TRANSCRIPTION_PYTHON", "python"),
            venv_python=os.getenv("TRANSCRIPTION_VENV_PYTHON") or None,
        )

    def normalized(self) -> ConnectionSettings:
        ray_address = self.ray_address.strip().rstrip("/")
        remote_root = self.remote_root.strip().rstrip("/")
        python_executable = self.python_executable.strip() or "python"
        venv_python = (self.venv_python or "").strip() or None
        code_dir = (self.code_dir or "").strip() or None
        if not ray_address:
            raise GuiError("The Ray address is required.")
        if not remote_root:
            raise GuiError("The remote root is required.")
        if code_dir is not None:
            resolved = Path(code_dir).expanduser()
            if not resolved.is_dir():
                raise GuiError(f"The code directory does not exist: {resolved}")
            code_dir = str(resolved)
        return ConnectionSettings(
            ray_address=ray_address,
            remote_root=remote_root,
            code_dir=code_dir,
            python_executable=python_executable,
            venv_python=venv_python,
        )


_HF_WARNING = "HF_TOKEN is not set. Gated diarization models may fail to load."

_LOCAL_STAGE_LABELS = {
    "prepare": "Preparing audio",
    "diarize": "Diarizing",
    "chunk": "Chunking",
    "transcribe": "Transcribing",
    "assemble": "Assembling",
}


def _read_status_and_progress(handle: Any) -> tuple[str, dict[str, Any]]:
    """Read status and live progress in one worker-thread hop."""
    return handle.status_value(), handle.progress()


@dataclass(frozen=True, slots=True)
class Preflight:
    s3_configured: bool
    s3_detail: str
    hf_token: bool
    ray_available: bool
    detected_code_dir: str | None
    warnings: tuple[str, ...]
    venv_python: str | None = None
    local_available: bool = True
    local_detail: str = ""
    local_warnings: tuple[str, ...] = ()

    def can_submit(self, backend: str = "remote") -> bool:
        """Whether jobs for ``backend`` may be submitted from this machine."""
        if backend == "local":
            return self.local_available
        return self.s3_configured and self.ray_available

    def warnings_for(self, backend: str = "remote") -> tuple[str, ...]:
        """Preflight warnings relevant to ``backend`` (HF warning included)."""
        base = self.local_warnings if backend == "local" else self.warnings
        if not self.hf_token:
            return (*base, _HF_WARNING)
        return tuple(base)


def preflight() -> Preflight:
    s3_configured = False
    s3_detail = "not configured"
    try:
        s3 = S3Config.from_env()
    except Exception as error:  # noqa: BLE001 - shown in the UI
        s3_detail = str(error)
    else:
        s3_configured = True
        endpoint = s3.endpoint_url or "AWS S3"
        s3_detail = f"{s3.bucket}/{s3.prefix} via {endpoint}"

    hf_token = bool(load_hf_token())
    ray_available = importlib.util.find_spec("ray") is not None
    detected = _detect_source_dir()
    venv_python = os.getenv("TRANSCRIPTION_VENV_PYTHON") or None
    warnings: list[str] = []
    if not s3_configured:
        warnings.append(
            "S3 is not configured. Set TRANSCRIPTION_S3_BUCKET and the AWS "
            "credentials before submitting a job."
        )
    if not ray_available:
        warnings.append("The ray package is not installed; jobs cannot be submitted.")

    # Local mode runs in-process and needs neither S3 nor Ray; it needs a
    # usable accelerator plus the optional local dependencies (vLLM).
    # detect_platform() imports torch, so guard it in case the optional local
    # stack is missing.
    local_available = False
    local_detail = "not available"
    local_warning: str | None = None
    try:
        from ..asr import detect_platform

        platform = detect_platform()
    except Exception as error:  # noqa: BLE001 - shown in the UI
        local_detail = f"could not detect a local GPU: {error}"
    else:
        if platform == "cpu":
            local_detail = "no GPU detected (CPU only)"
        elif importlib.util.find_spec("vllm") is None:
            local_detail = (
                "the 'local' dependencies are not installed "
                "(run `uv sync --extra gui --extra local`)"
            )
            local_warning = (
                "The local backend dependencies are not installed. Install them "
                "with `uv sync --extra gui --extra local`."
            )
        else:
            local_available = True
            local_detail = f"{platform} GPU detected"

    local_warnings: list[str] = []
    if not local_available:
        local_warnings.append(
            local_warning
            or (
                "No local GPU was detected. The local backend needs ROCm or CUDA "
                "with the optional local dependencies installed."
            )
        )

    return Preflight(
        s3_configured=s3_configured,
        s3_detail=s3_detail,
        hf_token=hf_token,
        ray_available=ray_available,
        detected_code_dir=str(detected) if detected else None,
        warnings=tuple(warnings),
        venv_python=venv_python,
        local_available=local_available,
        local_detail=local_detail,
        local_warnings=tuple(local_warnings),
    )


def default_client_factory(connection: ConnectionSettings) -> RayTranscriptionClient:
    connection = connection.normalized()
    return RayTranscriptionClient(
        address=connection.ray_address,
        remote_root=connection.remote_root,
        code_dir=connection.code_dir,
        python_executable=connection.python_executable,
        venv_python=connection.venv_python,
    )


def default_local_client_factory() -> Any:
    # Imported lazily so the remote-only install (and the other lanes) stay
    # importable without the local backend module.
    try:
        from ..local_client import LocalTranscriptionClient
    except ImportError as error:  # pragma: no cover - depends on the install
        raise GuiError(
            "The local backend is unavailable: could not import "
            f"transcription_pipeline.local_client ({error})."
        ) from error
    return LocalTranscriptionClient()


@dataclass(slots=True)
class JobRecord:
    job_id: str = ""
    # "remote" for a live submitted job (either backend), "local" for results
    # loaded from disk. The execution backend is tracked separately in
    # ``backend`` so the two concepts never collide.
    mode: str = "remote"
    backend: str = "remote"
    status: str = "SUBMITTING"
    stage: str = "Submitting"
    input_path: str = ""
    output_dir: Path | None = None
    remote_job_dir: str = ""
    request: dict[str, Any] = field(default_factory=dict)
    logs: str = ""
    error: str | None = None
    warning: str | None = None
    manifest: dict[str, Any] | None = None
    transcript: dict[str, Any] | None = None
    diarization: dict[str, Any] | None = None
    artifacts: tuple[str, ...] = ()
    fetched: bool = False
    cleaned: bool = False
    replace_output: bool = False
    chunks_done: int | None = None
    chunks_total: int | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    ray_address: str = ""
    remote_root: str = ""

    @property
    def normalized_status(self) -> str:
        return normalize_status(self.status)

    @property
    def is_active(self) -> bool:
        return is_active_status(self.status)

    @property
    def is_terminal(self) -> bool:
        return is_terminal_status(self.status)

    @property
    def is_busy(self) -> bool:
        # A successful Ray job can still be downloading or cleaning up. Treat
        # that window as busy so the UI does not discard the active handle.
        return self.is_active or self.stage == "Downloading"

    @property
    def elapsed_seconds(self) -> float:
        end = self.completed_at or datetime.now(UTC)
        return max(0.0, (end - self.created_at).total_seconds())

    @property
    def can_fetch(self) -> bool:
        return (
            self.normalized_status == "SUCCEEDED"
            and self.stage != "Downloading"
            and (not self.fetched or self.error is not None)
        )

    @property
    def summary(self) -> dict[str, Any]:
        if self.transcript is None:
            return {}
        loaded = LoadedRun(
            output_dir=self.output_dir or Path("."),
            manifest=self.manifest or {},
            transcript=self.transcript,
            diarization=self.diarization,
            artifacts=self.artifacts,
        )
        return manifest_summary(loaded)

    def touch(self) -> None:
        self.updated_at = datetime.now(UTC)


class JobSession:
    """The single in-memory job session used by the web UI.

    All blocking Ray/S3 calls are executed in worker threads. The only mutable
    job state shared with the UI is updated on the event loop.
    """

    def __init__(
        self,
        *,
        client_factory: Callable[[ConnectionSettings], Any] | None = None,
        local_client_factory: Callable[[], Any] | None = None,
        poll_interval: float = 2.0,
        log_interval: float = 5.0,
        cleanup_on_success: bool = True,
    ) -> None:
        self.record: JobRecord | None = None
        self.handle: Any | None = None
        self._client_factory = client_factory or default_client_factory
        self._local_client_factory = (
            local_client_factory or default_local_client_factory
        )
        self._poll_interval = max(0.01, poll_interval)
        self._log_interval = max(0.0, log_interval)
        self._cleanup_on_success = cleanup_on_success
        self._lock = asyncio.Lock()
        self._poller: asyncio.Task[None] | None = None
        self._last_log_fetch = 0.0
        self._closed = False

    @property
    def is_busy(self) -> bool:
        return bool(self.record and self.record.is_busy)

    @property
    def can_cleanup(self) -> bool:
        return bool(
            self.record
            and self.record.mode == "remote"
            and self.record.is_terminal
            and self.record.stage != "Downloading"
            and self.handle is not None
            and not self.record.cleaned
        )

    async def submit(
        self,
        request: TranscriptionRequest,
        output_dir: str | Path,
        connection: ConnectionSettings,
        *,
        replace: bool = False,
    ) -> JobRecord:
        if self.is_busy:
            raise GuiError("A transcription job is already running.")
        local = request.backend == "local"
        # Local jobs need neither Ray nor S3, so their connection fields are
        # not validated; remote jobs keep the existing strict normalization.
        if not local:
            connection = connection.normalized()
        output_dir = Path(output_dir).expanduser().resolve()
        if output_dir.exists() and not output_dir.is_dir():
            raise GuiError(
                f"The output path exists but is not a directory: {output_dir}"
            )
        if is_nonempty_dir(output_dir) and not replace:
            raise OutputDirNotEmpty(output_dir)

        client = (
            self._local_client_factory()
            if local
            else self._client_factory(connection)
        )
        record = JobRecord(
            input_path=request.input_path,
            output_dir=output_dir,
            backend=request.backend,
            request=request.to_dict(),
            replace_output=replace,
            status="SUBMITTING",
            stage="Submitting",
            ray_address="" if local else connection.ray_address,
            remote_root="" if local else connection.remote_root,
        )
        self.record = record
        self.handle = None
        record.touch()
        try:
            handle = await asyncio.to_thread(client.submit, request)
        except Exception as error:
            record.status = "FAILED"
            record.stage = "Failed"
            record.error = f"Could not submit the job: {error}"
            record.completed_at = datetime.now(UTC)
            record.touch()
            raise GuiError(record.error) from error

        self.handle = handle
        record.job_id = handle.job_id
        record.remote_job_dir = getattr(handle, "remote_job_dir", "") or ""
        record.request = {
            "job_id": handle.job_id,
            **handle.request.public_config(),
        }
        record.status = "PENDING"
        record.stage = "Queued"
        record.touch()
        self._start_poller()
        return record

    def _start_poller(self) -> None:
        if self._poller is not None and not self._poller.done():
            self._poller.cancel()
        self._last_log_fetch = 0.0
        self._poller = asyncio.create_task(
            self._poll(), name="transcription-gui-poller"
        )

    async def _stop_poller(self) -> None:
        poller, self._poller = self._poller, None
        if poller is None or poller.done():
            return
        poller.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await poller

    async def _poll(self) -> None:
        record = self.record
        handle = self.handle
        if record is None or handle is None:
            return
        try:
            while True:
                await asyncio.sleep(self._poll_interval)
                record = self.record
                handle = self.handle
                if record is None or handle is None or record.is_terminal:
                    return

                now = time.monotonic()
                should_fetch_logs = (
                    self._last_log_fetch == 0.0
                    or now - self._last_log_fetch >= self._log_interval
                )
                async with self._lock:
                    progress_reader = getattr(handle, "progress", None)
                    try:
                        if callable(progress_reader):
                            raw_status, progress = await asyncio.to_thread(
                                _read_status_and_progress, handle
                            )
                        else:
                            raw_status = await asyncio.to_thread(
                                handle.status_value
                            )
                            progress = None
                        status = normalize_status(raw_status)
                    except Exception as error:  # noqa: BLE001 - transient or lost job
                        record.warning = f"Could not read the job status: {error}"
                        record.touch()
                        continue

                    if (record.warning or "").startswith(
                        "Could not read the job status:"
                    ):
                        record.warning = None
                    record.status = status
                    if status == "SUCCEEDED":
                        record.stage = "Downloading"
                    elif status == "FAILED":
                        record.stage = "Failed"
                    elif status == "STOPPED":
                        record.stage = "Stopped"
                    record.touch()

                    if should_fetch_logs:
                        try:
                            logs = await asyncio.to_thread(handle.logs)
                        except Exception as error:  # noqa: BLE001
                            record.warning = f"Could not read the job logs: {error}"
                        else:
                            if (record.warning or "").startswith(
                                "Could not read the job logs:"
                            ):
                                record.warning = None
                            record.logs = tail_lines(strip_ansi(logs), 800)
                            self._last_log_fetch = now
                            record.touch()

                    if record.status == "SUCCEEDED":
                        record.stage = "Downloading"
                        record.touch()
                        await self._download_locked()
                        if (
                            self._cleanup_on_success
                            and record.fetched
                            and record.error is None
                            and not record.cleaned
                        ):
                            await self._cleanup_locked()
                        if record.error is None and record.fetched:
                            record.stage = "Complete"
                        elif record.fetched:
                            record.stage = "Fetched (preview unavailable)"
                        else:
                            record.stage = "Download failed"
                        record.completed_at = datetime.now(UTC)
                        record.touch()
                        return

                    if record.status in {"FAILED", "STOPPED"}:
                        record.stage = (
                            "Failed" if record.status == "FAILED" else "Stopped"
                        )
                        record.error = (
                            error_summary(record.logs)
                            or f"Job ended with status {record.status}."
                        )
                        record.completed_at = datetime.now(UTC)
                        record.touch()
                        return

                    if progress:
                        record.chunks_done = progress.get("chunks_done")
                        record.chunks_total = progress.get("chunks_total")
                        progress_stage = _LOCAL_STAGE_LABELS.get(
                            str(progress.get("stage") or "").strip().lower()
                        )
                        if progress_stage is not None:
                            record.stage = progress_stage
                        else:
                            record.stage = parse_stage(
                                record.logs, record.status
                            )
                    else:
                        record.stage = parse_stage(record.logs, record.status)
                    record.touch()
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - keep the session usable
            current = self.record
            if current is not None:
                current.error = f"Background monitoring failed: {error}"
                current.warning = current.error
                current.touch()

    async def _download_locked(self) -> None:
        record = self.record
        handle = self.handle
        if record is None or handle is None or record.output_dir is None:
            raise GuiError("There is no job to download.")
        output_dir = record.output_dir
        try:
            if is_nonempty_dir(output_dir):
                if not (record.replace_output or record.fetched):
                    raise OutputDirNotEmpty(output_dir)
                await asyncio.to_thread(safe_remove_dir, output_dir)
            # From here on, the directory belongs to this download. If the
            # transfer fails partway through, a retry may safely replace it.
            record.replace_output = True
            await asyncio.to_thread(handle.fetch, output_dir)
        except Exception as error:  # noqa: BLE001
            record.error = f"Could not download the results: {error}"
            record.stage = "Download failed"
            record.fetched = False
            record.touch()
            return

        record.fetched = True
        record.replace_output = False
        try:
            record.artifacts = tuple(
                sorted(
                    path.name
                    for path in output_dir.iterdir()
                    if path.is_file() and not path.name.startswith(".")
                )
            )
        except OSError:
            record.artifacts = ()
        try:
            loaded = await asyncio.to_thread(load_run, output_dir)
        except Exception as error:  # noqa: BLE001
            record.error = (
                "The results were downloaded, but the transcript preview could not "
                f"be loaded: {error}"
            )
            record.stage = "Fetched (preview unavailable)"
            record.touch()
            return

        record.manifest = loaded.manifest
        record.transcript = loaded.transcript
        record.diarization = loaded.diarization
        record.error = None
        record.touch()

    async def _cleanup_locked(self) -> bool:
        record = self.record
        handle = self.handle
        if record is None or handle is None:
            raise GuiError("There is no job handle available for cleanup.")
        try:
            await asyncio.to_thread(
                handle.cleanup,
                delete_s3=True,
                delete_remote=True,
            )
        except Exception as error:  # noqa: BLE001
            record.warning = f"Cleanup failed: {error}"
            record.touch()
            return False
        record.cleaned = True
        if (record.warning or "").startswith("Cleanup failed:"):
            record.warning = None
        record.touch()
        return True

    async def fetch_results(self) -> None:
        record = self.record
        if record is None or self.handle is None:
            raise GuiError("There is no job to fetch.")
        if record.normalized_status != "SUCCEEDED":
            raise GuiError("Results can only be fetched after the job succeeds.")
        if record.stage == "Downloading":
            raise GuiError("The results are already being downloaded.")
        async with self._lock:
            record.stage = "Downloading"
            record.touch()
            await self._download_locked()
            if record.fetched and record.error is None:
                if self._cleanup_on_success and not record.cleaned:
                    await self._cleanup_locked()
                record.stage = "Complete"
            elif record.fetched:
                record.stage = "Fetched (preview unavailable)"
            else:
                record.stage = "Download failed"
            record.completed_at = record.completed_at or datetime.now(UTC)
            record.touch()

    async def cleanup(self) -> bool:
        record = self.record
        if record is None or self.handle is None:
            raise GuiError("There is no job handle available for cleanup.")
        if record.is_active:
            raise GuiError("Cancel the job before cleaning it up.")
        if record.stage == "Downloading":
            raise GuiError("Wait for the download to finish before cleaning up.")
        async with self._lock:
            return await self._cleanup_locked()

    async def cancel(self) -> None:
        record = self.record
        handle = self.handle
        if record is None or handle is None:
            raise GuiError("There is no running job to cancel.")
        if not record.is_active:
            raise GuiError("The job has already finished.")
        async with self._lock:
            try:
                stopped = await asyncio.to_thread(handle.cancel)
            except Exception as error:
                raise GuiError(f"Could not cancel the job: {error}") from error
            if stopped:
                record.status = "CANCELLING"
                record.stage = "Cancelling"
            else:
                record.warning = "The backend did not confirm the cancellation request."
            record.touch()

    async def load_local(self, output_dir: str | Path) -> JobRecord:
        if self.is_busy:
            raise GuiError("Finish or cancel the running job first.")
        await self._stop_poller()
        loaded = await asyncio.to_thread(load_run, output_dir)
        summary = manifest_summary(loaded)
        config = loaded.transcript.get("config")
        if not isinstance(config, dict):
            config = loaded.manifest.get("config")
        if not isinstance(config, dict):
            config = {}
        record = JobRecord(
            mode="local",
            status="LOCAL",
            stage="Complete",
            input_path=str(summary.get("source") or loaded.output_dir),
            output_dir=loaded.output_dir,
            request=config,
            manifest=loaded.manifest,
            transcript=loaded.transcript,
            diarization=loaded.diarization,
            artifacts=loaded.artifacts,
            fetched=True,
            cleaned=True,
            completed_at=datetime.now(UTC),
        )
        record.touch()
        self.record = record
        self.handle = None
        return record

    async def reset(self) -> None:
        if self.is_busy:
            raise GuiError(
                "Wait for the current job or download to finish before starting a new one."
            )
        await self._stop_poller()
        self.record = None
        self.handle = None
        self._last_log_fetch = 0.0

    async def shutdown(self) -> None:
        self._closed = True
        await self._stop_poller()
