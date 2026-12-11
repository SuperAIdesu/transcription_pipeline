from __future__ import annotations

from pathlib import Path

from transcription_pipeline.client import RayTranscriptionClient
from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.s3 import S3Config


class FakeJobClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def submit_job(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["submission_id"]


class FakeStore:
    def __init__(self) -> None:
        self.uploaded: tuple[str, Path] | None = None
        self.presigned_input: str | None = None
        self.presigned_outputs: tuple[str, set[str], int] | None = None
        self.deleted: list[str] = []
        self.config = S3Config(
            bucket="test-bucket",
            prefix="transcription",
            access_key_id="access",
            secret_access_key="secret",
            session_token="token",
            verify=False,
            presign_ttl=600,
        )

    def upload_input(self, job_id: str, path: Path) -> dict:
        self.uploaded = (job_id, path)
        return {
            "key": f"transcription/jobs/{job_id}/input/{path.name}",
            "filename": path.name,
            "sha256": "abc123",
            "size": path.stat().st_size,
        }

    def presign_get(self, key: str, *, expires_in: int | None = None) -> str:
        self.presigned_input = key
        return f"https://s3.example.test/{key}?get&expires={expires_in}"

    def presign_uploads(
        self,
        job_id: str,
        relative_paths,
        *,
        expires_in: int | None = None,
    ) -> dict[str, str]:
        paths = set(relative_paths)
        self.presigned_outputs = (job_id, paths, expires_in or self.config.presign_ttl)
        urls = {
            path: f"https://s3.example.test/{job_id}/{path}?put" for path in paths
        }
        urls["_artifacts.json"] = (
            f"https://s3.example.test/{job_id}/_artifacts.json?put"
        )
        return urls

    def delete_job(self, job_id: str) -> None:
        self.deleted.append(job_id)


def test_submit_uses_generated_job_directory_and_serialized_request() -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        remote_root="/data/transcription/",
        s3=FakeStore(),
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
    assert handle.request.input_s3_url is None
    assert handle.request.output_s3_urls["_artifacts.json"].endswith("_artifacts.json?put")
    assert handle.request.s3_bucket == "test-bucket"
    assert handle.request.s3_prefix == "transcription"
    assert handle.request.s3_verify_tls is False
    assert "AWS_ACCESS_KEY_ID" not in call["runtime_env"]["env_vars"]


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
    assert handle.request.input_s3_url is not None
    assert handle.request.input_s3_url.startswith("https://s3.example.test/")
    assert store.presigned_input == handle.request.input_s3_key
    assert handle.request.input_name == "meeting.mp3"
    assert handle.request.input_sha256 == "abc123"
    assert store.presigned_outputs is not None
    assert store.presigned_outputs[0] == handle.job_id
    assert "transcript.json" in store.presigned_outputs[1]
    assert store.presigned_outputs[2] == 600


def test_remote_input_is_not_staged(tmp_path: Path) -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=FakeStore(),
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    handle = client.submit(
        TranscriptionRequest(input_path="/data/inputs/meeting.mp3")
    )

    assert handle.request.input_s3_key is None
    assert handle.request.input_s3_url is None
    assert handle.request.input_path == "/data/inputs/meeting.mp3"
    assert handle.request.output_s3_urls


def test_venv_python_is_used_for_driver_and_workers() -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=FakeStore(),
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
        s3=FakeStore(),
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


def test_s3_credentials_are_not_forwarded_to_remote_job() -> None:
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=FakeStore(),
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    client.submit(TranscriptionRequest(input_path="/data/meeting.mp3"))

    env_vars = fake.calls[0]["runtime_env"]["env_vars"]
    assert env_vars == {"HF_TOKEN": "hf_secret"}


def test_presign_failure_deletes_staged_input(tmp_path: Path) -> None:
    source = tmp_path / "meeting.mp3"
    source.write_bytes(b"audio")
    store = FakeStore()

    def fail(*args, **kwargs):
        raise RuntimeError("presign failed")

    store.presign_uploads = fail
    client = RayTranscriptionClient(
        "http://localhost:8265",
        s3=store,
        hf_token="hf_secret",
        code_dir=None,
    )
    fake = FakeJobClient()
    client._job_client = fake

    try:
        client.submit(TranscriptionRequest(input_path=str(source)))
    except RuntimeError as error:
        assert "presign failed" in str(error)
    else:  # pragma: no cover
        raise AssertionError("presign failure was not raised")
    assert store.deleted == [store.uploaded[0]]
