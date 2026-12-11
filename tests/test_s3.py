from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest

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
        self.presigned: list[dict[str, Any]] = []

    def generate_presigned_url(
        self,
        client_method: str,
        *,
        Params: dict[str, Any],
        ExpiresIn: int,
    ) -> str:
        self.presigned.append(
            {
                "method": client_method,
                "params": dict(Params),
                "expires_in": ExpiresIn,
            }
        )
        suffix = "&if-none-match=*" if Params.get("IfNoneMatch") else ""
        return (
            f"https://s3.example.test/{Params['Bucket']}/{Params['Key']}"
            f"?expires={ExpiresIn}{suffix}"
        )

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


def test_presigns_input_and_output_objects() -> None:
    store = S3ArtifactStore(
        S3Config(bucket="test-bucket", prefix="transcription", presign_ttl=900)
    )
    fake = FakeS3()
    store._client_instance = fake

    input_url = store.presign_get("transcription/jobs/job-1/input/meeting.mp3")
    assert input_url.startswith(
        "https://s3.example.test/test-bucket/transcription/jobs/job-1/input/"
    )
    assert "expires=900" in input_url
    assert fake.presigned[-1]["method"] == "get_object"
    assert fake.presigned[-1]["params"] == {
        "Bucket": "test-bucket",
        "Key": "transcription/jobs/job-1/input/meeting.mp3",
    }

    urls = store.presign_uploads("job-1", {"transcript.json", "manifest.json"})
    assert set(urls) == {"transcript.json", "manifest.json", "_artifacts.json"}
    assert all("expires=900" in url for url in urls.values())

    by_key = {
        call["params"]["Key"]: call for call in fake.presigned if call["method"] == "put_object"
    }
    assert by_key["transcription/jobs/job-1/_artifacts.json"]["params"][
        "IfNoneMatch"
    ] == "*"
    assert "IfNoneMatch" not in by_key[
        "transcription/jobs/job-1/transcript.json"
    ]["params"]


def test_presign_ttl_is_read_from_env(monkeypatch) -> None:
    monkeypatch.setenv("TRANSCRIPTION_S3_BUCKET", "bucket")
    monkeypatch.setenv("TRANSCRIPTION_S3_PRESIGN_TTL", "120")
    assert S3Config.from_env().presign_ttl == 120

    monkeypatch.setenv("TRANSCRIPTION_S3_PRESIGN_TTL", "9999999")
    with pytest.raises(RuntimeError, match="TRANSCRIPTION_S3_PRESIGN_TTL"):
        S3Config.from_env()


def test_presigning_forces_sigv4_in_us_east_1() -> None:
    store = S3ArtifactStore(
        S3Config(
            bucket="bucket",
            endpoint_url="https://example.r2.cloudflarestorage.com",
            region="us-east-1",
            access_key_id="access",
            secret_access_key="secret",
        )
    )

    url = store.presign_put("bucket/key", if_none_match=True)
    query = unquote(urlsplit(url).query)

    assert "X-Amz-Algorithm=AWS4-HMAC-SHA256" in query
    assert "if-none-match" in query
