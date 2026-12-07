from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from transcription_pipeline.s3 import S3ArtifactStore, S3Config


class _Paginator:
    def __init__(self, store: FakeS3) -> None:
        self._store = store

    def paginate(self, *, Bucket: str, Prefix: str):
        keys = sorted(key for key in self._store.objects if key.startswith(Prefix))
        yield {"Contents": [{"Key": key} for key in keys]}


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_file(self, filename: str, bucket: str, key: str, ExtraArgs=None) -> None:
        self.objects[key] = Path(filename).read_bytes()

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
        self.objects[Key] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[Key])}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[key])

    def get_paginator(self, name: str):
        assert name == "list_objects_v2"
        return _Paginator(self)

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> None:
        for item in Delete["Objects"]:
            self.objects.pop(item["Key"], None)


def _store() -> tuple[S3ArtifactStore, FakeS3]:
    store = S3ArtifactStore(S3Config(bucket="test-bucket", prefix="transcription"))
    fake = FakeS3()
    store._client_instance = fake
    return store, fake


def test_upload_download_and_delete_job(tmp_path: Path) -> None:
    store, fake = _store()
    run_dir = tmp_path / "run"
    (run_dir / "audio").mkdir(parents=True)
    (run_dir / "transcript.json").write_text('{"hello": "world"}')
    (run_dir / "transcript.txt").write_text("hello world\n")
    (run_dir / "audio" / "16k_mono.wav").write_bytes(b"not-downloaded")

    manifest = store.upload_run("job-1", run_dir)
    assert manifest["job_id"] == "job-1"
    assert len(manifest["artifacts"]) == 3
    assert "transcription/jobs/job-1/_artifacts.json" in fake.objects

    destination = tmp_path / "downloaded"
    downloaded = store.download_job(
        "job-1",
        destination,
        include={"transcript.json", "transcript.txt"},
    )
    assert {item["path"] for item in downloaded["artifacts"]} == {
        "transcript.json",
        "transcript.txt",
    }
    assert (destination / "transcript.json").read_text() == '{"hello": "world"}'
    assert not (destination / "audio" / "16k_mono.wav").exists()

    store.delete_job("job-1")
    assert not any(key.startswith("transcription/jobs/job-1/") for key in fake.objects)


def test_upload_and_download_input(tmp_path: Path) -> None:
    store, fake = _store()
    source = tmp_path / "meeting.mp3"
    source.write_bytes(b"local-audio")

    uploaded = store.upload_input("job-input", source)
    assert uploaded["filename"] == "meeting.mp3"
    assert uploaded["key"] == "transcription/jobs/job-input/input/meeting.mp3"
    assert uploaded["sha256"]

    destination = tmp_path / "staged" / "meeting.mp3"
    store.download_key(uploaded["key"], destination)
    assert destination.read_bytes() == b"local-audio"


def test_download_verifies_checksum(tmp_path: Path) -> None:
    store, fake = _store()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "transcript.txt").write_text("hello")
    store.upload_run("job-2", run_dir)

    fake.objects["transcription/jobs/job-2/transcript.txt"] = b"tampered"
    try:
        store.download_job("job-2", tmp_path / "out")
    except RuntimeError as error:
        assert "Checksum mismatch" in str(error)
    else:  # pragma: no cover
        raise AssertionError("checksum mismatch was not detected")
