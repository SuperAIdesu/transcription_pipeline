from __future__ import annotations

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


class FakeStore:
    def __init__(self) -> None:
        self.uploaded: dict | None = None

    def upload_run(self, job_id, run_dir):
        files = sorted(
            str(path.relative_to(run_dir))
            for path in run_dir.rglob("*")
            if path.is_file()
        )
        self.uploaded = {"job_id": job_id, "artifacts": files}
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
    store = FakeStore()
    monkeypatch.setattr(
        job.S3ArtifactStore,
        "from_env",
        classmethod(lambda cls: store),
    )

    upload = job.run(request)

    assert upload["job_id"] == job_id
    assert (job_dir / "run" / "transcript.json").exists()
    assert (job_dir / "run" / "transcript.txt").exists()
    assert (job_dir / "run" / "transcript.srt").exists()
    assert (job_dir / "run" / "transcript.vtt").exists()
    assert (job_dir / "run" / "alignment.jsonl").exists()
    assert (job_dir / "run" / "asr.jsonl").exists()
    assert (job_dir / "run" / "manifest.json").exists()
    assert "transcript.json" in store.uploaded["artifacts"]


def test_run_removes_remote_job_directory(tmp_path: Path, monkeypatch) -> None:
    job_id = "job-clean"
    job_dir = tmp_path / "jobs" / job_id
    request = TranscriptionRequest(
        input_path="/data/input.wav",
        job_id=job_id,
        job_dir=str(job_dir),
        formats=("json",),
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
    monkeypatch.setattr(
        job.S3ArtifactStore,
        "from_env",
        classmethod(lambda cls: FakeStore()),
    )

    job.run(request)

    assert not job_dir.exists()
