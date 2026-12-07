from __future__ import annotations

from transcription_pipeline.gui.stages import (
    STAGES,
    error_summary,
    is_active_status,
    is_terminal_status,
    parse_stage,
    stage_index,
    status_badge_classes,
    status_label,
    strip_ansi,
    tail_lines,
)


def test_stage_markers_advance() -> None:
    logs = "\n".join(
        [
            "INFO preparing audio: /data/meeting.mp3",
            "INFO running diarization (duration 90.0s)",
            "INFO building chunks",
            "INFO transcribing 4 chunks with 2 GPU actor(s), batch_size=8",
            "INFO uploading 9 artifacts to S3",
            "INFO removing cluster job directory",
        ]
    )
    assert parse_stage(logs, "RUNNING") == "Complete"


def test_partial_stage() -> None:
    logs = "INFO preparing audio\nINFO running diarization"
    assert parse_stage(logs, "RUNNING") == "Diarizing"


def test_status_overrides_logs() -> None:
    logs = "INFO preparing audio"
    assert parse_stage(logs, "SUCCEEDED") == "Complete"
    assert parse_stage(logs, "FAILED") == "Failed"
    assert parse_stage(logs, "STOPPED") == "Stopped"
    assert parse_stage(logs, "PENDING") == "Queued"
    assert parse_stage(logs, "SUBMITTING") == "Submitting"


def test_status_helpers() -> None:
    assert is_active_status("running") is True
    assert is_active_status("SUCCEEDED") is False
    assert is_terminal_status("succeeded") is True
    assert is_terminal_status("RUNNING") is False
    assert status_label("SUCCEEDED") == "Completed"
    assert status_label("PENDING") == "Queued"
    assert "badge-success" in status_badge_classes("SUCCEEDED")
    assert "badge-error" in status_badge_classes("FAILED")


def test_stage_index_and_order() -> None:
    assert stage_index("Preparing") == 0
    assert stage_index("Downloading") < stage_index("Complete")
    assert stage_index("unknown") == -1
    assert STAGES[-1] == "Complete"


def test_strip_ansi_and_tail() -> None:
    text = "\x1b[31mred\x1b[0m\nsecond\nthird"
    assert strip_ansi(text) == "red\nsecond\nthird"
    assert tail_lines("a\nb\nc", max_lines=2) == "b\nc"
    assert tail_lines("a\nb", max_lines=10) == "a\nb"


def test_error_summary_prefers_error_lines() -> None:
    logs = "\n".join(
        [
            "INFO preparing audio",
            "Traceback (most recent call last):",
            '  File "job.py", line 1',
            "RuntimeError: diarization produced no speech regions",
        ]
    )
    summary = error_summary(logs)
    assert summary is not None
    assert "Traceback" in summary
    assert "RuntimeError" in summary


def test_error_summary_falls_back_to_tail() -> None:
    assert error_summary("line one\nline two\n") == "line one\nline two"
    assert error_summary("") is None
