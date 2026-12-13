"""In-process transcription client (no S3, no Ray).

This is the counterpart to :class:`transcription_pipeline.client.RayTranscriptionClient`
for the ``local`` backend: it hands the request straight to
:func:`transcription_pipeline.local_runner.run_local` on this machine and
exposes the same handle surface so callers (CLI, GUI) can treat both backends
uniformly.
"""

from __future__ import annotations

import logging
import shutil
import traceback
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from .artifacts import read_json
from .config import TranscriptionRequest

logger = logging.getLogger(__name__)


class LocalJobHandle:
    """Handle returned by :meth:`LocalTranscriptionClient.submit`.

    Because local runs execute synchronously, every job is already terminal by
    the time the handle is created. The surface mirrors
    :class:`transcription_pipeline.client.JobHandle`:

    * :meth:`status_value` returns ``"SUCCEEDED"`` or ``"FAILED"`` (the same
      strings Ray uses), derived from the run outcome and ``job.json``.
    * :meth:`wait` returns immediately.
    * :meth:`fetch` copies the run artifacts into ``local_dir``.
    * :meth:`cleanup` deletes the local job directory.
    """

    def __init__(
        self,
        request: TranscriptionRequest,
        *,
        run_dir: str | Path | None = None,
        error: Exception | None = None,
        logs: str = "",
    ) -> None:
        self.request = request
        self.job_id = request.job_id
        self.job_dir = Path(request.job_dir)
        self.run_dir = (
            Path(run_dir) if run_dir is not None else request.run_dir
        )
        self._error = error
        self._logs = logs

    def status_value(self) -> str:
        job_json = self.job_dir / "job.json"
        if job_json.is_file():
            try:
                status = read_json(job_json).get("status")
            except (OSError, ValueError):
                status = None
            if status == "failed":
                return "FAILED"
            if status == "succeeded":
                return "SUCCEEDED"
            if status == "running":
                return "RUNNING"
        return "FAILED" if self._error is not None else "SUCCEEDED"

    def wait(
        self,
        timeout: float | None = None,
        poll_interval: float = 0.0,
    ) -> str:
        """Return the terminal status immediately.

        ``timeout`` and ``poll_interval`` are accepted for API symmetry with
        :class:`transcription_pipeline.client.JobHandle` but have no effect:
        the run already finished synchronously.
        """
        return self.status_value()

    def logs(self) -> str:
        """Return captured failure text when available, else an empty string."""
        if self._logs:
            return self._logs
        job_json = self.job_dir / "job.json"
        if job_json.is_file():
            try:
                error = read_json(job_json).get("error")
            except (OSError, ValueError):
                error = None
            if error:
                return str(error)
        return ""

    def manifest(self) -> dict[str, Any]:
        """Read ``manifest.json`` from the run directory (empty if absent)."""
        path = self.run_dir / "manifest.json"
        if not path.is_file():
            return {}
        return read_json(path)

    def fetch(
        self,
        local_dir: str | Path,
        *,
        verify: bool = True,
    ) -> Path:
        """Copy the run artifacts into ``local_dir`` and return it."""
        target = Path(local_dir)
        if self.run_dir.is_dir():
            shutil.copytree(self.run_dir, target, dirs_exist_ok=True)
        else:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def cleanup(
        self,
        *,
        delete_s3: bool = True,
        delete_remote: bool = True,
    ) -> None:
        """Delete the local job directory.

        ``delete_s3`` and ``delete_remote`` are accepted and ignored so callers
        can invoke the same cleanup code for both backends; local runs never
        touch S3 or a remote cluster.
        """
        shutil.rmtree(self.job_dir, ignore_errors=True)

    def cancel(self) -> bool:
        """Return ``False``: a synchronous local run cannot be cancelled."""
        return False


class LocalTranscriptionClient:
    """Run transcription jobs in-process on the local GPU.

    There is no S3 staging and no Ray submission: the request's ``input_path``
    is read directly by :func:`~transcription_pipeline.local_runner.run_local`,
    which writes artifacts under ``<jobs_root>/jobs/<job_id>``.
    """

    def __init__(self, jobs_root: str | Path = "runs") -> None:
        self.jobs_root = Path(jobs_root)

    def submit(self, request: TranscriptionRequest) -> LocalJobHandle:
        job_id = uuid.uuid4().hex
        job_dir = self.jobs_root / "jobs" / job_id
        submitted = replace(
            request,
            job_id=job_id,
            job_dir=str(job_dir),
            backend="local",
        )

        try:
            # Imported lazily so that selecting the remote backend does not
            # pull in the local runtime (and its Ray imports) at startup.
            from .local_runner import run_local

            run_dir = run_local(submitted)
        except Exception as error:
            # The run is synchronous, so surface the failure through the same
            # handle surface callers use for remote jobs rather than raising
            # from submit(). run_local has already recorded job.json.
            logger.exception("Local transcription job %s failed", job_id)
            return LocalJobHandle(
                submitted,
                run_dir=submitted.run_dir,
                error=error,
                logs=traceback.format_exc(),
            )

        return LocalJobHandle(submitted, run_dir=run_dir)
