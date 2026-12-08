from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from transcription_pipeline.gui.transcript import (
    TranscriptError,
    artifact_path,
    available_artifacts,
    build_artifacts_zip,
    collect_speakers,
    display_speaker,
    filter_utterances,
    format_clock,
    format_duration,
    load_run,
    manifest_summary,
    normalize_utterances,
    render_transcript_srt,
    render_transcript_txt,
    render_transcript_vtt,
    speaker_badge_class,
)
from transcription_pipeline.models import Utterance
from transcription_pipeline.writers import write_srt, write_txt, write_vtt


def _write_run(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    transcript = {
        "schema_version": 1,
        "source": {"path": "/data/inputs/meeting.mp3", "duration": 125.4},
        "speakers": ["SPEAKER_00", "SPEAKER_01"],
        "utterances": [
            {
                "id": "u1",
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": 4.5,
                "text": "Hello world",
                "language": "English",
                "words": [
                    {"text": "Hello", "start": 0.1, "end": 0.4},
                    {"text": "world", "start": 0.5, "end": 0.9},
                ],
            },
            {
                "id": "u2",
                "speaker": "SPEAKER_01",
                "start": 5.0,
                "end": 9.0,
                "text": "Goodbye now",
                "language": "English",
                "words": [],
            },
        ],
    }
    manifest = {
        "job_id": "abc",
        "source": {"path": "/data/inputs/meeting.mp3", "duration": 125.4},
        "speakers": ["SPEAKER_00", "SPEAKER_01"],
        "utterance_count": 2,
        "chunk_count": 3,
    }
    (root / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "transcript.txt").write_text("text", encoding="utf-8")
    (root / "diarization.json").write_text("{}", encoding="utf-8")


def test_load_run_and_summary(tmp_path: Path) -> None:
    _write_run(tmp_path)
    loaded = load_run(tmp_path)
    assert loaded.manifest["chunk_count"] == 3
    assert loaded.speakers == ["SPEAKER_00", "SPEAKER_01"]
    assert len(loaded.utterances) == 2
    assert "transcript.json" in loaded.artifacts

    summary = manifest_summary(loaded)
    assert summary["duration"] == 125.4
    assert summary["speakers"] == 2
    assert summary["utterances"] == 2
    assert summary["chunks"] == 3
    assert summary["languages"] == ["English"]
    assert summary["source"] == "/data/inputs/meeting.mp3"


def test_load_run_requires_transcript(tmp_path: Path) -> None:
    with pytest.raises(TranscriptError, match="transcript.json"):
        load_run(tmp_path)


def test_normalize_and_filter_utterances() -> None:
    rows = normalize_utterances(
        {
            "utterances": [
                {
                    "speaker": "A",
                    "start": "1.0",
                    "end": "2.0",
                    "text": "alpha beta",
                    "words": [{"text": "alpha", "start": 1.1, "end": 1.4}],
                },
                {
                    "speaker": "B",
                    "start": 3,
                    "end": 4,
                    "text": "gamma",
                },
            ]
        }
    )
    assert rows[0]["duration"] == 1.0
    assert filter_utterances(rows, query="alpha") == [rows[0]]
    assert filter_utterances(rows, query="GAMMA") == [rows[1]]
    assert filter_utterances(rows, speaker="B") == [rows[1]]
    assert filter_utterances(rows, speaker="All speakers") == rows


def test_collect_speakers_falls_back_to_utterances() -> None:
    transcript = {
        "utterances": [
            {"speaker": "X", "start": 0, "end": 1},
            {"speaker": "Y", "start": 1, "end": 2},
        ]
    }
    assert collect_speakers(transcript) == ["X", "Y"]


def test_time_formatting() -> None:
    assert format_clock(0) == "00:00"
    assert format_clock(65) == "01:05"
    assert format_clock(3665) == "01:01:05"
    assert format_duration(0) == "0s"
    assert format_duration(65) == "1m 05s"
    assert format_duration(3665) == "1h 01m"
    assert format_duration(None) == "0s"


def test_speaker_badge_is_stable() -> None:
    speakers = ["B", "A"]
    assert speaker_badge_class("A", speakers) == speaker_badge_class(
        "A", list(reversed(speakers))
    )
    assert speaker_badge_class("A", speakers) != speaker_badge_class("B", speakers)


def test_artifacts_are_safe(tmp_path: Path) -> None:
    _write_run(tmp_path)
    names = [name for name, _, _ in available_artifacts(tmp_path)]
    assert "transcript.json" in names
    assert "transcript.txt" in names
    assert artifact_path(tmp_path, "transcript.json") is not None
    assert artifact_path(tmp_path, "../secret.txt") is None
    assert artifact_path(tmp_path, "missing.txt") is None


def _rows() -> list[dict[str, object]]:
    return [
        {
            "speaker": "SPEAKER_00",
            "start": 1.234,
            "end": 3.456,
            "text": "Hello there",
            "language": "English",
            "words": [],
        },
        {
            "speaker": "SPEAKER_01",
            "start": 5.0,
            "end": 7.25,
            "text": "Second line",
            "language": "English",
            "words": [],
        },
    ]


def _models(rows: list[dict[str, object]]) -> list[Utterance]:
    return [
        Utterance(
            id=f"u{index}",
            speaker=str(row["speaker"]),
            start=float(row["start"]),
            end=float(row["end"]),
            text=str(row["text"]),
            language=str(row["language"]),
            words=(),
            chunk_ids=(),
        )
        for index, row in enumerate(rows)
    ]


def test_display_speaker_applies_renames() -> None:
    names = {"SPEAKER_00": "Alice"}
    assert display_speaker("SPEAKER_00", names) == "Alice"
    assert display_speaker("SPEAKER_01", names) == "SPEAKER_01"
    assert display_speaker("SPEAKER_00", None) == "SPEAKER_00"
    assert display_speaker("SPEAKER_00", {}) == "SPEAKER_00"
    assert display_speaker("SPEAKER_00", {"SPEAKER_00": "   "}) == "SPEAKER_00"


def test_render_transcript_matches_writers(tmp_path: Path) -> None:
    rows = _rows()
    utterances = _models(rows)
    write_txt(tmp_path / "a.txt", utterances)
    write_srt(tmp_path / "a.srt", utterances)
    write_vtt(tmp_path / "a.vtt", utterances)

    assert render_transcript_txt(rows) == (tmp_path / "a.txt").read_text(
        encoding="utf-8"
    )
    assert render_transcript_srt(rows) == (tmp_path / "a.srt").read_text(
        encoding="utf-8"
    )
    assert render_transcript_vtt(rows) == (tmp_path / "a.vtt").read_text(
        encoding="utf-8"
    )


def test_render_transcript_golden_shapes() -> None:
    rows = _rows()
    assert render_transcript_txt(rows) == (
        "[00:00:01 - 00:00:03] SPEAKER_00: Hello there\n"
        "[00:00:05 - 00:00:07] SPEAKER_01: Second line\n"
    )
    assert render_transcript_srt(rows) == (
        "1\n00:00:01,234 --> 00:00:03,456\nSPEAKER_00: Hello there\n\n"
        "2\n00:00:05,000 --> 00:00:07,250\nSPEAKER_01: Second line\n"
    )
    assert render_transcript_vtt(rows) == (
        "WEBVTT\n\n"
        "00:00:01.234 --> 00:00:03.456\nSPEAKER_00: Hello there\n\n"
        "00:00:05.000 --> 00:00:07.250\nSPEAKER_01: Second line\n"
    )
    assert render_transcript_txt([]) == ""
    assert render_transcript_srt([]) == ""
    assert render_transcript_vtt([]) == "WEBVTT\n"


def test_render_transcript_with_renames() -> None:
    rows = _rows()
    names = {"SPEAKER_00": "Alice"}
    txt = render_transcript_txt(rows, names)
    assert "Alice: Hello there" in txt
    assert "SPEAKER_00" not in txt
    assert "SPEAKER_01: Second line" in txt
    srt = render_transcript_srt(rows, names)
    assert "Alice: Hello there" in srt
    assert "SPEAKER_00: " not in srt
    vtt = render_transcript_vtt(rows, names)
    assert "Alice: Hello there" in vtt
    assert "SPEAKER_00: " not in vtt


def test_build_artifacts_zip(tmp_path: Path) -> None:
    _write_run(tmp_path)
    loaded = load_run(tmp_path)
    rows = loaded.utterances
    names = {"SPEAKER_00": "Alice"}
    data = build_artifacts_zip(
        tmp_path,
        [
            "transcript.txt",
            "transcript.srt",
            "transcript.vtt",
            "manifest.json",
            "diarization.json",
        ],
        rows,
        names,
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert set(archive.namelist()) == {
            "transcript.txt",
            "transcript.srt",
            "transcript.vtt",
            "manifest.json",
            "diarization.json",
        }
        txt = archive.read("transcript.txt").decode("utf-8")
        assert txt == render_transcript_txt(rows, names)
        assert "Alice: Hello world" in txt
        assert "SPEAKER_00" not in txt
        assert "SPEAKER_01: Goodbye now" in txt
        srt = archive.read("transcript.srt").decode("utf-8")
        assert "Alice: Hello world" in srt
        vtt = archive.read("transcript.vtt").decode("utf-8")
        assert vtt.startswith("WEBVTT")
        assert archive.read("manifest.json") == (tmp_path / "manifest.json").read_bytes()
        assert (
            archive.read("diarization.json")
            == (tmp_path / "diarization.json").read_bytes()
        )


def test_build_artifacts_zip_skips_unavailable_entries(tmp_path: Path) -> None:
    _write_run(tmp_path)
    loaded = load_run(tmp_path)
    data = build_artifacts_zip(
        tmp_path, ["asr.jsonl", "not-an-artifact", "transcript.srt"], loaded.utterances
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ["transcript.srt"]
