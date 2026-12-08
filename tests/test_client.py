from __future__ import annotations

from pathlib import Path

from transcription_pipeline.client import RayTranscriptionClient
from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.s3 import S3ArtifactStore, S3Config


class FakeJobClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def submit_job(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["submission_id"]


class FakeStore:
    def __init__(self) -> None:
        self.uploaded: tuple[str, Path] | None = None

    def upload_input(self, job_id: str, path: Path) -> dict:
        self.uploaded = (job_id, path)
        return {
            "key": f"transcription/jobs/{job_id}/input/{path.name}",
            "filename": path.name,
            "sha256": "abc123",
            "size": path.stat().st_size,
        }


def test_submit_uses_generated_job_directory_and_serialized_request() -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        remote_root="/data/transcription/",
        s3=object(),
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    handle = client.submit(
        TranscriptionRequest(input_path="/data/meeting.mp3", language="English")
    )

    assert handle.job_id
    assert handle.remote_job_dir == f"/data/transcription/jobs/{handle.job_id}"
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["submission_id"] == handle.job_id
    assert "transcription_pipeline.job" in call["entrypoint"]
    assert call["metadata"]["input_path"] == "/data/meeting.mp3"
    assert call["runtime_env"]["env_vars"]["HF_TOKEN"] == "hf_secret"
    assert "hf_secret" not in call["entrypoint"]


def test_local_input_is_staged_through_s3(tmp_path: Path) -> None:
    source = tmp_path / "meeting.mp3"
    source.write_bytes(b"audio")
    store = FakeStore()
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=store,
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    handle = client.submit(TranscriptionRequest(input_path=str(source)))

    assert store.uploaded is not None
    assert store.uploaded[0] == handle.job_id
    assert handle.request.input_path == str(source.resolve())
    assert handle.request.input_s3_key.endswith("/input/meeting.mp3")
    assert handle.request.input_name == "meeting.mp3"
    assert handle.request.input_sha256 == "abc123"


def test_remote_input_is_not_staged(tmp_path: Path) -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=object(),
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    handle = client.submit(
        TranscriptionRequest(input_path="/data/inputs/meeting.mp3")
    )

    assert handle.request.input_s3_key is None
    assert handle.request.input_path == "/data/inputs/meeting.mp3"


def test_venv_python_is_used_for_driver_and_workers() -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=object(),
        hf_token="hf_secret",
        code_dir=None,
        venv_python="/data/venvs/transcription/bin/python",
    )
    fake = FakeJobClient()
    client._job_client = fake

    client.submit(TranscriptionRequest(input_path="/data/meeting.mp3"))

    call = fake.calls[0]
    assert call["entrypoint"].startswith(
        "/data/venvs/transcription/bin/python -m transcription_pipeline.job"
    )
    assert call["runtime_env"]["py_executable"] == (
        "/data/venvs/transcription/bin/python"
    )


def test_per_job_runtime_env_keeps_hf_token() -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=object(),
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    client.submit(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        runtime_env={"env_vars": {"CUSTOM_FLAG": "1"}},
    )

    env_vars = fake.calls[0]["runtime_env"]["env_vars"]
    assert env_vars == {"HF_TOKEN": "hf_secret", "CUSTOM_FLAG": "1"}


def test_s3_config_is_forwarded_to_remote_job() -> None:
    store = S3ArtifactStore(
        S3Config(
            bucket="my-bucket",
            prefix="my-prefix",
            endpoint_url="https://s3.example.com",
            region="us-east-1",
            access_key_id="access",
            secret_access_key="secret",
            session_token="token",
            verify=False,
        )
    )
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=store,
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    client.submit(TranscriptionRequest(input_path="/data/meeting.mp3"))

    env_vars = fake.calls[0]["runtime_env"]["env_vars"]
    assert env_vars["TRANSCRIPTION_S3_BUCKET"] == "my-bucket"
    assert env_vars["TRANSCRIPTION_S3_PREFIX"] == "my-prefix"
    assert env_vars["TRANSCRIPTION_S3_ENDPOINT_URL"] == "https://s3.example.com"
    assert env_vars["TRANSCRIPTION_S3_VERIFY"] == "false"
    assert env_vars["AWS_DEFAULT_REGION"] == "us-east-1"
    assert env_vars["AWS_ACCESS_KEY_ID"] == "access"
    assert env_vars["AWS_SECRET_ACCESS_KEY"] == "secret"
    assert env_vars["AWS_SESSION_TOKEN"] == "token"


def test_per_job_env_overrides_forwarded_s3_config() -> None:
    store = S3ArtifactStore(S3Config(bucket="my-bucket"))
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=store,
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    client.submit(
        TranscriptionRequest(input_path="/data/meeting.mp3"),
        runtime_env={"env_vars": {"TRANSCRIPTION_S3_BUCKET": "other-bucket"}},
    )

    env_vars = fake.calls[0]["runtime_env"]["env_vars"]
    assert env_vars["TRANSCRIPTION_S3_BUCKET"] == "other-bucket"
    assert "AWS_ACCESS_KEY_ID" not in env_vars
