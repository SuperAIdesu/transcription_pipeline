"""In-process transcription client (no S3, no Ray).

This is the counterpart to :class:`transcription_pipeline.client.RayTranscriptionClient`
for the ``local`` backend: it hands the request straight to
:func:`transcription_pipeline.local_runner.run_local` on this machine and
exposes the same handle surface so callers (CLI, GUI) can treat both backends
uniformly.

Unlike a Ray submission, the local run executes on a background thread so that
``submit`` returns immediately and callers can observe live progress while the
job runs.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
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

    The job runs on a background thread. The surface mirrors
    :class:`transcription_pipeline.client.JobHandle`:

    * :meth:`status_value` returns ``"RUNNING"`` while the run is alive, then
      ``"SUCCEEDED"`` or ``"FAILED"`` (the same strings Ray uses) derived from
      the run outcome and ``job.json``.
    * :meth:`progress` returns the live stage/chunk counters from ``job.json``.
    * :meth:`wait` blocks until the run reaches a terminal status.
    * :meth:`fetch` copies the run artifacts into ``local_dir``.
    * :meth:`cleanup` deletes the local job directory.
    * :meth:`cancel` asks the run to stop cooperatively.
    """

    def __init__(
        self,
        request: TranscriptionRequest,
        *,
        run_dir: str | Path | None = None,
        error: Exception | None = None,
        logs: str = "",
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.request = request
        self.job_id = request.job_id
        self.job_dir = Path(request.job_dir)
        self.run_dir = (
            Path(run_dir) if run_dir is not None else request.run_dir
        )
        self._error = error
        self._logs = logs
        self._cancel_event = cancel_event
        self._thread: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        """Whether the background run thread is still executing."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def _set_result(
        self,
        *,
        run_dir: str | Path | None = None,
        error: Exception | None = None,
        logs: str = "",
    ) -> None:
        if run_dir is not None:
            self.run_dir = Path(run_dir)
        self._error = error
        self._logs = logs

    def progress(self) -> dict[str, Any]:
        """Return the live stage and chunk counters from ``job.json``."""
        job_json = self.job_dir / "job.json"
        if not job_json.is_file():
            return {}
        try:
            record = read_json(job_json)
        except (OSError, ValueError):
            return {}
        return {
            "stage": record.get("stage"),
            "chunks_done": record.get("chunks_done"),
            "chunks_total": record.get("chunks_total"),
        }

    def status_value(self) -> str:
        if self.alive:
            return "RUNNING"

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
                # The thread has exited without recording a terminal status
                # (for example an abrupt crash): treat the stale record as a
                # failure rather than reporting a run that is not alive.
                return "FAILED"
        return "FAILED" if self._error is not None else "SUCCEEDED"

    def wait(
        self,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> str:
        """Block until the run reaches a terminal status and return it.

        Raises :class:`TimeoutError` when ``timeout`` elapses first, matching
        the Ray handle contract.
        """
        thread = self._thread
        if thread is None:
            return self.status_value()

        if timeout is None:
            thread.join()
            return self.status_value()

        interval = poll_interval if poll_interval > 0 else 0.05
        deadline = time.monotonic() + timeout
        while thread.is_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Local job {self.job_id} did not finish within "
                    f"{timeout} seconds"
                )
            thread.join(min(interval, remaining))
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
        """Request cooperative cancellation.

        Returns ``True`` when the run is still alive and the request was
        delivered, ``False`` when the job has already finished.
        """
        if self._cancel_event is None or not self.alive:
            return False
        self._cancel_event.set()
        return True


class LocalTranscriptionClient:
    """Run transcription jobs in-process on the local GPU.

    There is no S3 staging and no Ray submission. Instead, ``submit`` copies the
    input synchronously into ``<jobs_root>/jobs/<job_id>`` and rewrites the
    request to point at that durable copy, matching the remote client's
    synchronous S3 upload. :func:`~transcription_pipeline.local_runner.run_local`
    then reads the staged copy and writes artifacts under the job directory. The
    run executes on a background thread so ``submit`` returns a live handle
    immediately.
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
            # pull in the local runtime (and its Ray imports) at startup. The
            # dependency guard runs before the worker thread starts so a
            # missing local install still returns a terminal handle from
            # submit() instead of a briefly "running" job.
            from .local_runner import _require_local_deps, run_local

            _require_local_deps()
        except Exception as error:
            logger.exception("Local transcription job %s failed", job_id)
            return LocalJobHandle(
                submitted,
                run_dir=submitted.run_dir,
                error=error,
                logs=traceback.format_exc(),
            )

        # Stage a durable copy of the input in the job directory before the
        # worker thread starts. This is the local analogue of the remote
        # client's synchronous S3 upload inside submit(): callers may delete or
        # reuse the source file as soon as submit() returns (the GUI does
        # exactly that), so submit must take its own copy synchronously rather
        # than letting the background run read the caller's file later.
        # The suffix is preserved so decoders can still infer the format.
        staged_input = job_dir / f"input{Path(request.input_path).suffix or ''}"
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(request.input_path, staged_input)
        except OSError as error:
            logger.exception("Local transcription job %s failed", job_id)
            return LocalJobHandle(
                submitted,
                run_dir=submitted.run_dir,
                error=error,
                logs=(
                    f"Could not stage input {request.input_path}: {error}\n"
                    + traceback.format_exc()
                ),
            )

        submitted = replace(
            submitted,
            input_path=str(staged_input),
            input_name=submitted.input_name or Path(request.input_path).name,
        )

        cancel_event = threading.Event()
        handle = LocalJobHandle(submitted, cancel_event=cancel_event)

        def run() -> None:
            try:
                run_dir = run_local(submitted, cancel=cancel_event)
            except Exception as error:
                # run_local has already recorded job.json for stage failures;
                # the guard above and import errors are handled synchronously.
                logger.exception("Local transcription job %s failed", job_id)
                handle._set_result(
                    error=error,
                    logs=traceback.format_exc(),
                )
            else:
                handle._set_result(run_dir=run_dir)

        thread = threading.Thread(
            target=run,
            name=f"local-job-{job_id}",
            daemon=True,
        )
        handle._thread = thread
        thread.start()
        return handle
