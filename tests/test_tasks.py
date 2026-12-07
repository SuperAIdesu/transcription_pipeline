from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from transcription_pipeline import s3, tasks


class FakeS3Store:
    def download_key(self, key: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"audio")
        return destination


def test_resolve_input_source_downloads_and_verifies(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        s3.S3ArtifactStore,
        "from_env",
        classmethod(lambda cls: FakeS3Store()),
    )
    expected = hashlib.sha256(b"audio").hexdigest()

    source = tasks.resolve_input_source(
        "/local/meeting.mp3",
        str(tmp_path),
        input_s3_key="transcription/jobs/job/input/meeting.mp3",
        input_name="meeting.mp3",
        expected_sha256=expected,
    )

    assert source == tmp_path / "input" / "meeting.mp3"
    assert source.read_bytes() == b"audio"


def test_resolve_input_source_rejects_checksum_mismatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        s3.S3ArtifactStore,
        "from_env",
        classmethod(lambda cls: FakeS3Store()),
    )

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        tasks.resolve_input_source(
            "/local/meeting.mp3",
            str(tmp_path),
            input_s3_key="transcription/jobs/job/input/meeting.mp3",
            input_name="meeting.mp3",
            expected_sha256="wrong",
        )
