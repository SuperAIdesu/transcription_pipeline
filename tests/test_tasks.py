from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from transcription_pipeline import tasks


def test_resolve_input_source_downloads_and_verifies(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_download(url: str, destination: Path, *, verify_tls: bool = True) -> Path:
        assert url == "https://s3.example.test/job/input/meeting.mp3"
        assert verify_tls is False
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"audio")
        return destination

    monkeypatch.setattr(tasks, "download_file", fake_download)
    expected = hashlib.sha256(b"audio").hexdigest()

    source = tasks.resolve_input_source(
        "/local/meeting.mp3",
        str(tmp_path),
        input_url="https://s3.example.test/job/input/meeting.mp3",
        input_name="meeting.mp3",
        expected_sha256=expected,
        verify_tls=False,
    )

    assert source == tmp_path / "input" / "meeting.mp3"
    assert source.read_bytes() == b"audio"


def test_resolve_input_source_rejects_checksum_mismatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def fake_download(url: str, destination: Path, *, verify_tls: bool = True) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"audio")
        return destination

    monkeypatch.setattr(tasks, "download_file", fake_download)

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        tasks.resolve_input_source(
            "/local/meeting.mp3",
            str(tmp_path),
            input_url="https://s3.example.test/job/input/meeting.mp3",
            input_name="meeting.mp3",
            expected_sha256="wrong",
        )
