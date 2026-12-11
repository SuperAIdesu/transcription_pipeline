from __future__ import annotations

import pytest

from transcription_pipeline.config import TranscriptionRequest


def test_request_round_trips_through_dict() -> None:
    request = TranscriptionRequest(
        input_path="/data/meeting.mp3",
        language="en",
        hotwords=("Nvidia", "Blackwell"),
        formats=("json", "srt"),
        batch_size=4,
        input_s3_url="https://s3.example.test/input?get",
        output_s3_urls={
            "transcript.json": "https://s3.example.test/transcript?put",
        },
        s3_bucket="bucket",
        s3_prefix="transcription",
    )
    restored = TranscriptionRequest.from_dict(request.to_dict())
    assert restored == request


def test_request_public_config_omits_job_metadata() -> None:
    request = TranscriptionRequest(
        input_path="/data/meeting.mp3",
        job_id="job-1",
        job_dir="/data/transcription/jobs/job-1",
        keep_remote=True,
    )
    config = request.public_config()
    assert "job_id" not in config
    assert "job_dir" not in config
    assert "keep_remote" not in config
    assert config["input_path"] == "/data/meeting.mp3"


def test_request_public_config_omits_presigned_urls() -> None:
    request = TranscriptionRequest(
        input_path="/data/meeting.mp3",
        input_s3_url="https://s3.example.test/input?get",
        output_s3_urls={
            "transcript.json": "https://s3.example.test/transcript?put",
        },
        s3_bucket="bucket",
        s3_prefix="transcription",
    )
    config = request.public_config()
    assert "input_s3_url" not in config
    assert "output_s3_urls" not in config
    assert "s3_bucket" not in config
    assert "s3_prefix" not in config


def test_request_validates_worker_count_and_gpu_memory() -> None:
    with pytest.raises(ValueError):
        TranscriptionRequest(input_path="a.wav", max_gpu_workers=0)
    with pytest.raises(ValueError):
        TranscriptionRequest(input_path="a.wav", gpu_memory_utilization=1.5)
    with pytest.raises(ValueError):
        TranscriptionRequest(input_path="a.wav", min_turn_s=-0.1)


def test_request_rejects_unknown_formats() -> None:
    with pytest.raises(ValueError):
        TranscriptionRequest(input_path="a.wav", formats=("json", "pdf"))
