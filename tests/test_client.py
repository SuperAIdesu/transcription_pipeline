from __future__ import annotations

from transcription_pipeline.client import RayTranscriptionClient
from transcription_pipeline.config import TranscriptionRequest


class FakeJobClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def submit_job(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["submission_id"]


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
