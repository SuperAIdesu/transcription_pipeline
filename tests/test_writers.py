from __future__ import annotations

from pathlib import Path

from transcription_pipeline.models import SpeakerTurn, Utterance
from transcription_pipeline.writers import (
    srt_timestamp,
    vtt_timestamp,
    write_rttm,
    write_srt,
    write_txt,
    write_vtt,
)


def _utterance() -> Utterance:
    return Utterance(
        id="utt-000001",
        speaker="SPEAKER_00",
        start=1.234,
        end=3.456,
        text="Hello there",
        language="English",
        words=(),
        chunk_ids=("chunk-000001",),
    )


def test_timestamp_formatting() -> None:
    assert srt_timestamp(3661.234) == "01:01:01,234"
    assert vtt_timestamp(3661.234) == "01:01:01.234"


def test_write_text_formats(tmp_path: Path) -> None:
    utterances = (_utterance(),)
    write_txt(tmp_path / "out.txt", utterances)
    write_srt(tmp_path / "out.srt", utterances)
    write_vtt(tmp_path / "out.vtt", utterances)

    assert "[00:00:01 - 00:00:03] SPEAKER_00: Hello there" in (
        tmp_path / "out.txt"
    ).read_text()
    assert "00:00:01,234 --> 00:00:03,456" in (tmp_path / "out.srt").read_text()
    assert (tmp_path / "out.vtt").read_text().startswith("WEBVTT")


def test_write_rttm(tmp_path: Path) -> None:
    turns = (SpeakerTurn(0.5, 2.0, "SPEAKER_00"),)
    write_rttm(tmp_path / "out.rttm", "sample", turns)
    assert (
        (tmp_path / "out.rttm").read_text().strip()
        == "SPEAKER sample 1 0.500 1.500 <NA> <NA> SPEAKER_00 <NA> <NA>"
    )
