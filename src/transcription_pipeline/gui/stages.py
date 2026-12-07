from __future__ import annotations

import re
from collections.abc import Iterable

STAGES = (
    "Preparing",
    "Diarizing",
    "Chunking",
    "Transcribing",
    "Uploading",
    "Downloading",
    "Complete",
)

_ACTIVE_STATUSES = {"SUBMITTING", "PENDING", "RUNNING", "CANCELLING", "UNKNOWN"}
_TERMINAL_STATUSES = {"SUCCEEDED", "FAILED", "STOPPED", "LOCAL"}

_STATUS_LABELS = {
    "SUBMITTING": "Submitting",
    "PENDING": "Queued",
    "RUNNING": "Running",
    "CANCELLING": "Cancelling",
    "SUCCEEDED": "Completed",
    "FAILED": "Failed",
    "STOPPED": "Stopped",
    "UNKNOWN": "Unknown",
    "LOCAL": "Local results",
}

_STATUS_CLASSES = {
    "SUBMITTING": "badge-info",
    "PENDING": "badge-warning",
    "RUNNING": "badge-info",
    "CANCELLING": "badge-warning",
    "SUCCEEDED": "badge-success",
    "FAILED": "badge-error",
    "STOPPED": "badge-neutral",
    "UNKNOWN": "badge-warning",
    "LOCAL": "badge-neutral",
}

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def normalize_status(status: str | None) -> str:
    if status is None:
        return "UNKNOWN"
    return str(status).strip().upper() or "UNKNOWN"


def is_terminal_status(status: str | None) -> bool:
    return normalize_status(status) in _TERMINAL_STATUSES


def is_active_status(status: str | None) -> bool:
    return normalize_status(status) in _ACTIVE_STATUSES


def status_label(status: str | None) -> str:
    normalized = normalize_status(status)
    return _STATUS_LABELS.get(normalized, normalized.title())


def status_badge_classes(status: str | None) -> str:
    normalized = normalize_status(status)
    return _STATUS_CLASSES.get(normalized, "badge-neutral")


def stage_index(stage: str | None) -> int:
    try:
        return STAGES.index(stage or "")
    except ValueError:
        return -1


def strip_ansi(text: str) -> str:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return _ANSI.sub("", normalized)


def tail_lines(text: str, max_lines: int = 500) -> str:
    lines = (text or "").splitlines()
    if max_lines > 0 and len(lines) > max_lines:
        lines = lines[-max_lines:]
    return "\n".join(lines)


def parse_stage(logs: str, status: str | None = None) -> str:
    """Infer the current pipeline stage from the Ray job log."""
    normalized = normalize_status(status)
    if normalized == "SUCCEEDED":
        return "Complete"
    if normalized == "FAILED":
        return "Failed"
    if normalized == "STOPPED":
        return "Stopped"
    if normalized == "PENDING":
        return "Queued"
    if normalized == "SUBMITTING":
        return "Submitting"

    current = "Preparing"
    for line in (logs or "").splitlines():
        lowered = line.casefold()
        if "preparing audio" in lowered:
            current = "Preparing"
        elif "running diarization" in lowered:
            current = "Diarizing"
        elif "building chunks" in lowered:
            current = "Chunking"
        elif "transcribing" in lowered and "chunk" in lowered:
            current = "Transcribing"
        elif "uploading" in lowered and "artifact" in lowered:
            current = "Uploading"
        elif "removing cluster job directory" in lowered:
            current = "Complete"
    return current


def error_summary(logs: str, max_lines: int = 6) -> str | None:
    """Return a short, human-readable summary of the tail of an error log."""
    interesting: list[str] = []
    for line in (logs or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.casefold()
        if (
            "error" in lowered
            or "exception" in lowered
            or "traceback" in lowered
            or lowered.startswith("runtimeerror")
        ):
            interesting.append(stripped)
    if not interesting:
        tail = [line.strip() for line in (logs or "").splitlines() if line.strip()]
        return "\n".join(tail[-max_lines:]) or None
    return "\n".join(interesting[-max_lines:])


def previous_stage(stage: str) -> str | None:
    index = stage_index(stage)
    if index <= 0:
        return None
    return STAGES[index - 1]


def iter_stages() -> Iterable[str]:
    return iter(STAGES)
