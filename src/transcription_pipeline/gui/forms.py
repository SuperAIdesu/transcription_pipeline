from __future__ import annotations

import os
import shutil
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

from ..config import BACKENDS, OUTPUT_FORMATS, TranscriptionRequest
from ..hotwords import parse_hotwords


class GuiError(RuntimeError):
    """Base class for errors that should be shown to the GUI user."""


class OutputDirNotEmpty(GuiError):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"The output directory is not empty: {path}. "
            "Confirm that it can be replaced before submitting."
        )


def request_defaults() -> dict[str, Any]:
    """Return the defaults declared by the core request dataclass."""
    return {
        field.name: field.default
        for field in fields(TranscriptionRequest)
        if field.default is not MISSING
    }


_REQUEST_DEFAULTS = request_defaults()


def default_backend() -> str:
    """Return the initial backend, overridable via ``TRANSCRIPTION_BACKEND``."""
    value = (os.getenv("TRANSCRIPTION_BACKEND") or "").strip().lower()
    if value in BACKENDS:
        return value
    default = _REQUEST_DEFAULTS.get("backend", "remote")
    return default if default in BACKENDS else "remote"


def default_output_dir(input_path: str) -> Path:
    stem = Path(input_path).stem or "transcription"
    return (Path.cwd() / "runs" / stem).resolve()


def resolve_output_dir(value: str | Path | None, input_path: str) -> Path:
    raw = str(value or "").strip()
    target = Path(raw).expanduser() if raw else default_output_dir(input_path)
    if not target.is_absolute():
        target = Path.cwd() / target
    target = target.resolve()
    if target.exists() and not target.is_dir():
        raise GuiError(f"The output path exists but is not a directory: {target}")
    return target


def is_nonempty_dir(path: Path) -> bool:
    path = path.expanduser()
    if not path.exists():
        return False
    if not path.is_dir():
        raise GuiError(f"The output path exists but is not a directory: {path}")
    try:
        next(path.iterdir())
    except StopIteration:
        return False
    return True


def safe_remove_dir(path: Path) -> None:
    """Remove an output directory after protecting obviously dangerous paths."""
    target = path.expanduser().resolve()
    cwd = Path.cwd().resolve()
    home = Path.home().resolve()
    if target == Path(target.anchor):
        raise GuiError(f"Refusing to remove the filesystem root: {target}")
    if target == home:
        raise GuiError(f"Refusing to remove the home directory: {target}")
    if target == cwd or cwd.is_relative_to(target):
        raise GuiError(
            f"Refusing to remove a directory containing the current directory: {target}"
        )
    if target.name in {"", ".", ".."}:
        raise GuiError(f"Refusing to remove an invalid directory: {target}")
    if target.exists():
        if not target.is_dir():
            raise GuiError(f"The output path exists but is not a directory: {target}")
        shutil.rmtree(target)


@dataclass(slots=True)
class JobDraft:
    """The editable subset of a transcription request used by the GUI form."""

    input_path: str
    output_dir: str = ""
    backend: str = _REQUEST_DEFAULTS["backend"]
    language: str | None = None
    start: float | None = None
    duration: float | None = None
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    hotwords: tuple[str, ...] = ()
    formats: tuple[str, ...] = OUTPUT_FORMATS
    align: bool = _REQUEST_DEFAULTS["align"]
    fail_fast: bool = _REQUEST_DEFAULTS["fail_fast"]
    diarization_model: str = _REQUEST_DEFAULTS["diarization_model"]
    asr_model: str = _REQUEST_DEFAULTS["asr_model"]
    aligner_model: str = _REQUEST_DEFAULTS["aligner_model"]
    max_chunk_s: float = _REQUEST_DEFAULTS["max_chunk_s"]
    min_speech_s: float = _REQUEST_DEFAULTS["min_speech_s"]
    merge_speech_gap_s: float = _REQUEST_DEFAULTS["merge_speech_gap_s"]
    min_turn_s: float = _REQUEST_DEFAULTS["min_turn_s"]
    min_chunk_s: float = _REQUEST_DEFAULTS["min_chunk_s"]
    pad_s: float = _REQUEST_DEFAULTS["pad_s"]
    merge_chunk_gap_s: float = _REQUEST_DEFAULTS["merge_chunk_gap_s"]
    utterance_gap_s: float = _REQUEST_DEFAULTS["utterance_gap_s"]
    max_utterance_s: float = _REQUEST_DEFAULTS["max_utterance_s"]
    batch_size: int = _REQUEST_DEFAULTS["batch_size"]
    max_new_tokens: int = _REQUEST_DEFAULTS["max_new_tokens"]
    gpu_memory_utilization: float = _REQUEST_DEFAULTS["gpu_memory_utilization"]
    max_gpu_workers: int = _REQUEST_DEFAULTS["max_gpu_workers"]

    def requested_formats(self) -> tuple[str, ...]:
        formats = tuple(dict.fromkeys(("json", *(self.formats or ()))))
        invalid = [value for value in formats if value not in OUTPUT_FORMATS]
        if invalid:
            raise GuiError(f"Unsupported format(s): {', '.join(invalid)}")
        return formats

    def to_request(self) -> TranscriptionRequest:
        input_path = (self.input_path or "").strip()
        if not input_path:
            raise GuiError("An input path is required (local file or cluster path).")
        backend = (self.backend or "").strip().lower()
        if backend not in BACKENDS:
            raise GuiError(
                f"Unsupported backend {self.backend!r}; "
                f"expected one of {', '.join(BACKENDS)}."
            )
        if self.num_speakers is not None and (
            self.min_speakers is not None or self.max_speakers is not None
        ):
            raise GuiError(
                "Use either an exact speaker count or a min/max range, not both."
            )
        language = (self.language or "").strip() or None
        models = {
            "Diarization model": self.diarization_model.strip(),
            "ASR model": self.asr_model.strip(),
            "Aligner model": self.aligner_model.strip(),
        }
        missing = [name for name, value in models.items() if not value]
        if missing:
            raise GuiError(f"{', '.join(missing)} cannot be empty.")
        return TranscriptionRequest(
            input_path=input_path,
            backend=backend,
            language=language,
            start=self.start,
            duration=self.duration,
            num_speakers=self.num_speakers,
            min_speakers=self.min_speakers,
            max_speakers=self.max_speakers,
            hotwords=parse_hotwords(self.hotwords),
            formats=self.requested_formats(),
            align=self.align,
            fail_fast=self.fail_fast,
            diarization_model=models["Diarization model"],
            asr_model=models["ASR model"],
            aligner_model=models["Aligner model"],
            max_chunk_s=self.max_chunk_s,
            min_speech_s=self.min_speech_s,
            merge_speech_gap_s=self.merge_speech_gap_s,
            min_turn_s=self.min_turn_s,
            min_chunk_s=self.min_chunk_s,
            pad_s=self.pad_s,
            merge_chunk_gap_s=self.merge_chunk_gap_s,
            utterance_gap_s=self.utterance_gap_s,
            max_utterance_s=self.max_utterance_s,
            batch_size=self.batch_size,
            max_new_tokens=self.max_new_tokens,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_gpu_workers=self.max_gpu_workers,
        )

    def resolve_output_dir(self) -> Path:
        request = self.to_request()
        return resolve_output_dir(self.output_dir, request.input_path)
