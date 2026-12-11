from __future__ import annotations

import json
from pathlib import Path

from transcription_pipeline import job
from transcription_pipeline.config import TranscriptionRequest
from transcription_pipeline.models import (
    ChunkResult,
    DiarizationResult,
    SpeakerTurn,
    SpeechRegion,
    Word,
)


class FakeTask:
    def __init__(self, value):
        self.value = value

    def remote(self, *args, **kwargs):
        return self.value


class FakeUpload:
    def __init__(self) -> None:
        self.uploaded: dict | None = None

    def __call__(self, request, run_dir):
        files = sorted(
            str(path.relative_to(run_dir))
            for path in run_dir.rglob("*")
            if path.is_file()
        )
        self.uploaded = {"job_id": request.job_id, "artifacts": files}
        return self.uploaded


def test_run_writes_outputs_and_uploads(tmp_path: Path, monkeypatch) -> None:
    job_id = "job-123"
    job_dir = tmp_path / "jobs" / job_id
    request = TranscriptionRequest(
        input_path="/data/input.wav",
        job_id=job_id,
        job_dir=str(job_dir),
        keep_remote=True,
        formats=("json", "txt", "srt", "vtt", "rttm"),
        output_s3_urls={"_artifacts.json": "https://s3.example.test/artifacts"},
    )

    diarization = DiarizationResult(
        speakers=("SPEAKER_00",),
        turns=(SpeakerTurn(0.0, 2.0, "SPEAKER_00"),),
        exclusive_turns=(SpeakerTurn(0.0, 2.0, "SPEAKER_00"),),
        speech_regions=(SpeechRegion(0.0, 2.0),),
        coverage=1.0,
    ).to_dict()
    chunk = {
        "id": "chunk-000001",
        "start": 0.0,
        "end": 2.0,
        "speaker": "SPEAKER_00",
        "duration": 2.0,
        "audio_path": str(job_dir / "work" / "chunks" / "chunk-000001.wav"),
    }
    result = ChunkResult(
        chunk_id="chunk-000001",
        language="English",
        text="hello",
        words=(Word("hello", 0.1, 0.5),),
        alignment="word",
    )

    monkeypatch.setattr(job.ray, "get", lambda value: value)
    monkeypatch.setattr(
        job,
        "prepare_audio",
        FakeTask(
            {
                "canonical_path": str(job_dir / "work" / "audio" / "16k_mono.wav"),
                "duration": 2.0,
                "sha256": "abc",
            }
        ),
    )
    monkeypatch.setattr(job, "diarize", FakeTask(diarization))
    monkeypatch.setattr(job, "chunk_audio", FakeTask([chunk]))
    monkeypatch.setattr(job, "_transcribe_chunks", lambda chunks, req: [result])
    fake_upload = FakeUpload()
    monkeypatch.setattr(job, "upload_artifacts", fake_upload)

    upload = job.run(request)

    assert upload["job_id"] == job_id
    assert (job_dir / "run" / "transcript.json").exists()
    assert (job_dir / "run" / "transcript.txt").exists()
    assert (job_dir / "run" / "transcript.srt").exists()
    assert (job_dir / "run" / "transcript.vtt").exists()
    assert (job_dir / "run" / "alignment.jsonl").exists()
    assert (job_dir / "run" / "asr.jsonl").exists()
    assert (job_dir / "run" / "manifest.json").exists()
    assert fake_upload.uploaded is not None
    assert "transcript.json" in fake_upload.uploaded["artifacts"]


def test_run_removes_remote_job_directory(tmp_path: Path, monkeypatch) -> None:
    job_id = "job-clean"
    job_dir = tmp_path / "jobs" / job_id
    request = TranscriptionRequest(
        input_path="/data/input.wav",
        job_id=job_id,
        job_dir=str(job_dir),
        formats=("json",),
        output_s3_urls={"_artifacts.json": "https://s3.example.test/artifacts"},
    )

    diarization = DiarizationResult(
        speakers=("SPEAKER_00",),
        turns=(),
        exclusive_turns=(),
        speech_regions=(SpeechRegion(0.0, 1.0),),
        coverage=1.0,
    ).to_dict()
    chunk = {
        "id": "chunk-000001",
        "start": 0.0,
        "end": 1.0,
        "speaker": "SPEAKER_00",
        "duration": 1.0,
        "audio_path": str(job_dir / "work" / "chunks" / "chunk-000001.wav"),
    }
    result = ChunkResult(chunk_id="chunk-000001", text="hello", alignment="segment")

    monkeypatch.setattr(job.ray, "get", lambda value: value)
    monkeypatch.setattr(
        job,
        "prepare_audio",
        FakeTask(
            {
                "canonical_path": str(job_dir / "work" / "audio.wav"),
                "duration": 1.0,
                "sha256": "abc",
            }
        ),
    )
    monkeypatch.setattr(job, "diarize", FakeTask(diarization))
    monkeypatch.setattr(job, "chunk_audio", FakeTask([chunk]))
    monkeypatch.setattr(job, "_transcribe_chunks", lambda chunks, req: [result])
    monkeypatch.setattr(job, "upload_artifacts", FakeUpload())

    job.run(request)

    assert not job_dir.exists()


def test_upload_artifacts_uses_presigned_urls_and_writes_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    job_id = "job-upload"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "transcript.json").write_text('{"hello": "world"}')
    (run_dir / "manifest.json").write_text('{"status": "succeeded"}')

    request = TranscriptionRequest(
        input_path="/data/input.wav",
        job_id=job_id,
        job_dir=str(tmp_path / "jobs" / job_id),
        output_s3_urls={
            "transcript.json": "https://s3.example.test/transcript",
            "manifest.json": "https://s3.example.test/manifest",
            "transcript.srt": "https://s3.example.test/srt",
            "_artifacts.json": "https://s3.example.test/artifacts",
        },
        s3_bucket="bucket",
        s3_prefix="transcription",
        s3_verify_tls=False,
    )

    file_calls: list[tuple[str, str, dict]] = []
    byte_calls: list[tuple[str, bytes, dict]] = []

    def fake_put_file(url, path, **kwargs):
        file_calls.append((url, path.name, kwargs))

    def fake_put_bytes(url, data, **kwargs):
        byte_calls.append((url, data, kwargs))

    monkeypatch.setattr(job, "put_file", fake_put_file)
    monkeypatch.setattr(job, "put_bytes", fake_put_bytes)

    manifest = job.upload_artifacts(request, run_dir)

    assert [name for _, name, _ in file_calls] == ["manifest.json", "transcript.json"]
    assert all(call[2]["verify_tls"] is False for call in file_calls)
    assert [item["path"] for item in manifest["artifacts"]] == [
        "manifest.json",
        "transcript.json",
    ]
    assert manifest["bucket"] == "bucket"
    assert manifest["prefix"] == f"transcription/jobs/{job_id}"
    assert manifest["artifacts"][1]["key"] == (
        f"transcription/jobs/{job_id}/transcript.json"
    )

    assert len(byte_calls) == 1
    url, body, kwargs = byte_calls[0]
    assert url == "https://s3.example.test/artifacts"
    assert kwargs == {
        "verify_tls": False,
        "content_type": "application/json",
        "if_none_match": True,
    }
    assert json.loads(body)["artifacts"] == manifest["artifacts"]


def test_upload_artifacts_rejects_unpresigned_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "transcript.json").write_text("{}")
    (run_dir / "surprise.txt").write_text("unexpected")
    request = TranscriptionRequest(
        input_path="/data/input.wav",
        job_id="job-1",
        job_dir=str(tmp_path / "jobs" / "job-1"),
        output_s3_urls={
            "transcript.json": "https://s3.example.test/transcript",
            "_artifacts.json": "https://s3.example.test/artifacts",
        },
    )

    monkeypatch.setattr(job, "put_file", lambda *args, **kwargs: None)
    monkeypatch.setattr(job, "put_bytes", lambda *args, **kwargs: None)

    try:
        job.upload_artifacts(request, run_dir)
    except RuntimeError as error:
        assert "surprise.txt" in str(error)
    else:  # pragma: no cover
        raise AssertionError("unpresigned artifact was not rejected")


def test_upload_artifacts_rejects_paths_outside_run_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (tmp_path / "escape.txt").write_text("secret")
    request = TranscriptionRequest(
        input_path="/data/input.wav",
        job_id="job-1",
        job_dir=str(tmp_path / "jobs" / "job-1"),
        output_s3_urls={
            "../escape.txt": "https://s3.example.test/escape",
            "_artifacts.json": "https://s3.example.test/artifacts",
        },
    )

    monkeypatch.setattr(job, "put_file", lambda *args, **kwargs: None)
    monkeypatch.setattr(job, "put_bytes", lambda *args, **kwargs: None)

    try:
        job.upload_artifacts(request, run_dir)
    except RuntimeError as error:
        assert "outside the run directory" in str(error)
    else:  # pragma: no cover
        raise AssertionError("path traversal was not rejected")
