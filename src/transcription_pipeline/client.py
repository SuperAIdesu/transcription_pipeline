from __future__ import annotations

import base64
import json
import logging
import shlex
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import TranscriptionRequest, load_hf_token
from .s3 import S3ArtifactStore, default_download_artifacts

logger = logging.getLogger(__name__)


def _detect_source_dir() -> Path | None:
    """Return ``src/`` when running from a source checkout, else ``None``."""
    package_dir = Path(__file__).resolve().parent
    source_dir = package_dir.parent
    if (
        source_dir.name == "src"
        and (source_dir.parent / "pyproject.toml").is_file()
    ):
        return source_dir
    return None


class JobHandle:
    """Handle returned by :meth:`RayTranscriptionClient.submit`.

    The handle is intentionally independent of the local Ray client internals
    so a web GUI can keep it in process state and poll status/logs.
    """

    def __init__(
        self,
        client: RayTranscriptionClient,
        request: TranscriptionRequest,
    ) -> None:
        self._client = client
        self.request = request
        self.job_id = request.job_id
        self.remote_job_dir = request.job_dir

    def status(self):
        return self._client.job_client.get_job_status(self.job_id)

    def status_value(self) -> str:
        return self.status().value

    def wait(
        self,
        timeout: float | None = None,
        poll_interval: float = 2.0,
    ):
        from ray.job_submission import JobStatus

        terminal = {
            JobStatus.SUCCEEDED,
            JobStatus.FAILED,
            JobStatus.STOPPED,
        }
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            current = self.status()
            if current in terminal:
                return current
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Job {self.job_id} did not finish within {timeout} seconds"
                )
            time.sleep(poll_interval)

    def logs(self) -> str:
        return self._client.job_client.get_job_logs(self.job_id)

    def manifest(self) -> dict[str, Any]:
        return self._client.s3.get_manifest(self.job_id)

    def fetch(
        self,
        local_dir: str | Path,
        *,
        verify: bool = True,
    ) -> Path:
        target = Path(local_dir)
        self._client.s3.download_job(
            self.job_id,
            target,
            include=default_download_artifacts(),
            verify=verify,
        )
        return target

    def cleanup(
        self,
        *,
        delete_s3: bool = True,
        delete_remote: bool = True,
    ) -> None:
        from ray.job_submission import JobStatus

        if self.status() in {JobStatus.PENDING, JobStatus.RUNNING}:
            raise RuntimeError(
                f"Job {self.job_id} is still running; cancel it before cleanup"
            )
        s3_error: Exception | None = None
        try:
            if delete_s3:
                self._client.s3.delete_job(self.job_id)
        except Exception as error:  # noqa: BLE001
            s3_error = error
        finally:
            if delete_remote:
                self._client.cleanup_remote(self.job_id, self.remote_job_dir)
        if s3_error is not None:
            raise s3_error

    def cancel(self) -> bool:
        return self._client.job_client.stop_job(self.job_id)


class RayTranscriptionClient:
    """Submit one-file transcription jobs to a remote Ray cluster.

    S3 credentials stay in this process. Jobs receive only short-lived
    presigned URLs for the staged input and the artifact keys they may write.

    Example::

        client = RayTranscriptionClient("http://localhost:8265")
        handle = client.submit(TranscriptionRequest(
            input_path="/data/inputs/meeting.mp3",
        ))
        handle.wait()
        handle.fetch("./outputs/meeting")
        handle.cleanup()
    """

    def __init__(
        self,
        address: str = "http://localhost:8265",
        *,
        remote_root: str = "/data/transcription",
        s3: S3ArtifactStore | None = None,
        runtime_env: dict[str, Any] | None = None,
        python_executable: str = "python",
        venv_python: str | Path | None = None,
        code_dir: str | Path | None = None,
        hf_token: str | None = None,
        cleanup_timeout: float = 120.0,
    ) -> None:
        self.address = address.rstrip("/")
        self.remote_root = remote_root.rstrip("/")
        self.s3 = s3 or S3ArtifactStore.from_env()
        self.runtime_env = runtime_env or {}
        self.python_executable = (
            str(venv_python) if venv_python is not None else python_executable
        )
        self.worker_python = (
            str(venv_python) if venv_python is not None else None
        )
        self.hf_token = hf_token if hf_token is not None else load_hf_token()
        if not self.hf_token:
            logger.warning(
                "HF_TOKEN is not set locally; the cluster job may fail to load "
                "gated models. Set HF_TOKEN or pass hf_token=..."
            )
        if code_dir is not None:
            self.code_dir = Path(code_dir).expanduser()
        else:
            self.code_dir = _detect_source_dir()
        self.cleanup_timeout = cleanup_timeout
        self._job_client = None

    def _runtime_env(
        self,
        runtime_env: dict[str, Any] | None = None,
        *,
        include_hf_token: bool = True,
    ) -> dict[str, Any] | None:
        env = dict(self.runtime_env)
        if self.code_dir is not None:
            env.setdefault("working_dir", str(self.code_dir.resolve()))
        if self.worker_python:
            env.setdefault("py_executable", self.worker_python)
            env_vars = dict(env.get("env_vars", {}))
            env_vars.setdefault("PYTHONPYCACHEPREFIX", "/tmp/pycache")
            env_vars.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
            env["env_vars"] = env_vars
        if include_hf_token and self.hf_token:
            env_vars = dict(env.get("env_vars", {}))
            env_vars.setdefault("HF_TOKEN", self.hf_token)
            env["env_vars"] = env_vars
        if runtime_env:
            for key, value in runtime_env.items():
                if key == "env_vars":
                    env_vars = dict(env.get("env_vars", {}))
                    env_vars.update(value)
                    env["env_vars"] = env_vars
                else:
                    env[key] = value
        return env or None

    @property
    def job_client(self):
        if self._job_client is None:
            try:
                from ray.job_submission import JobSubmissionClient
            except ImportError as error:  # pragma: no cover - dependency check
                raise RuntimeError(
                    "ray is required to submit jobs. Install the project dependencies."
                ) from error
            self._job_client = JobSubmissionClient(self.address)
        return self._job_client

    def submit(
        self,
        request: TranscriptionRequest,
        *,
        runtime_env: dict[str, Any] | None = None,
    ) -> JobHandle:
        # Fail early if the client cannot fetch results later.
        _ = self.s3
        job_id = uuid.uuid4().hex
        job_dir = f"{self.remote_root}/jobs/{job_id}"
        submitted = replace(request, job_id=job_id, job_dir=job_dir)

        # A path that exists on this machine is a local upload. Otherwise it is
        # assumed to be a cluster-side path visible under the shared filesystem.
        local_input = Path(submitted.input_path).expanduser()
        staged_input = False
        try:
            if local_input.exists():
                if not local_input.is_file():
                    raise ValueError(f"Input path is not a file: {local_input}")
                logger.info("Staging local input %s to S3", local_input)
                uploaded = self.s3.upload_input(job_id, local_input)
                staged_input = True
                submitted = replace(
                    submitted,
                    input_path=str(local_input.resolve()),
                    input_s3_key=uploaded["key"],
                    input_s3_url=self.s3.presign_get(uploaded["key"]),
                    input_name=uploaded["filename"],
                    input_sha256=uploaded["sha256"],
                    input_size=uploaded["size"],
                )
            output_urls = self.s3.presign_uploads(
                job_id,
                default_download_artifacts(),
            )
        except Exception:
            if staged_input:
                try:
                    self.s3.delete_job(job_id)
                except Exception:
                    logger.exception(
                        "Could not clean up staged input after presign failure"
                    )
            raise

        submitted = replace(
            submitted,
            output_s3_urls=output_urls,
            s3_bucket=self.s3.config.bucket,
            s3_prefix=self.s3.config.prefix,
            s3_verify_tls=self.s3.config.verify,
        )

        payload = base64.b64encode(
            json.dumps(submitted.to_dict(), ensure_ascii=False).encode("utf-8")
        ).decode("ascii")
        entrypoint = (
            f"{shlex.quote(self.python_executable)} "
            f"-m transcription_pipeline.job --request-b64 {payload}"
        )
        try:
            self.job_client.submit_job(
                entrypoint=entrypoint,
                submission_id=job_id,
                runtime_env=self._runtime_env(runtime_env),
                metadata={
                    "job_id": job_id,
                    "input_path": submitted.input_path,
                    "job_dir": job_dir,
                },
            )
        except Exception:
            if submitted.input_s3_key:
                try:
                    self.s3.delete_job(job_id)
                except Exception:  # noqa: BLE001
                    logger.exception("Could not clean up staged input after submit failure")
            raise
        return JobHandle(self, submitted)

    def cleanup_remote(
        self,
        job_id: str,
        job_dir: str,
        *,
        timeout: float | None = None,
    ) -> bool:
        """Ask the cluster to delete a job directory.

        This is needed because ``/data`` is not mounted on the client. It is
        idempotent: deleting a missing directory succeeds.
        """
        from ray.job_submission import JobStatus

        submission_id = f"cleanup-{uuid.uuid4().hex[:16]}"
        entrypoint = (
            f"{shlex.quote(self.python_executable)} "
            f"-m transcription_pipeline.job "
            f"--cleanup-dir {shlex.quote(job_dir)} "
            f"--remote-root {shlex.quote(self.remote_root)}"
        )
        self.job_client.submit_job(
            entrypoint=entrypoint,
            submission_id=submission_id,
            runtime_env=self._runtime_env(include_hf_token=False),
            metadata={"cleanup_for": job_id},
        )
        deadline = time.monotonic() + (timeout or self.cleanup_timeout)
        while time.monotonic() < deadline:
            status = self.job_client.get_job_status(submission_id)
            if status == JobStatus.SUCCEEDED:
                return True
            if status in {JobStatus.FAILED, JobStatus.STOPPED}:
                logger.warning(
                    "Remote cleanup job %s ended with %s",
                    submission_id,
                    status.value,
                )
                return False
            time.sleep(1.0)
        logger.warning("Remote cleanup job %s timed out", submission_id)
        return False

    def run(
        self,
        request: TranscriptionRequest,
        local_dir: str | Path,
        *,
        timeout: float | None = None,
        cleanup: bool = True,
        delete_s3: bool = True,
        cleanup_on_failure: bool = True,
    ) -> Path:
        handle = self.submit(request)
        try:
            status = handle.wait(timeout=timeout)
        except Exception:
            if cleanup_on_failure:
                try:
                    handle.cleanup(
                        delete_s3=delete_s3,
                        delete_remote=not request.keep_remote,
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("Cleanup after failure also failed")
            raise

        from ray.job_submission import JobStatus

        if status != JobStatus.SUCCEEDED:
            try:
                logs = handle.logs()
            except Exception:  # noqa: BLE001
                logs = "<job logs unavailable>"
            if cleanup_on_failure:
                try:
                    handle.cleanup(
                        delete_s3=delete_s3,
                        delete_remote=not request.keep_remote,
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("Cleanup after failure also failed")
            raise RuntimeError(
                f"Transcription job {handle.job_id} ended with {status.value}. "
                f"Logs:\n{logs[-4000:]}"
            )

        target = handle.fetch(local_dir)
        if cleanup:
            handle.cleanup(
                delete_s3=delete_s3,
                delete_remote=not request.keep_remote,
            )
        return target
