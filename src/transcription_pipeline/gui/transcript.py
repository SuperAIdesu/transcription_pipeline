from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..writers import srt_timestamp, vtt_timestamp
from .forms import GuiError

DOWNLOADABLE_ARTIFACTS = {
    "manifest.json": "Manifest",
    "diarization.json": "Diarization JSON",
    "diarization.rttm": "RTTM",
    "chunks.jsonl": "Chunks",
    "asr.jsonl": "ASR",
    "alignment.jsonl": "Alignment",
    "transcript.json": "Transcript JSON",
    "transcript.txt": "Plain text",
    "transcript.srt": "SRT subtitles",
    "transcript.vtt": "VTT subtitles",
}

_SPEAKER_CLASSES = (
    "badge-primary",
    "badge-secondary",
    "badge-accent",
    "badge-info",
    "badge-success",
    "badge-warning",
    "badge-error",
    "badge-neutral",
)


class TranscriptError(GuiError):
    """Raised when local job artifacts cannot be read."""


@dataclass(slots=True)
class LoadedRun:
    output_dir: Path
    manifest: dict[str, Any]
    transcript: dict[str, Any]
    diarization: dict[str, Any] | None
    artifacts: tuple[str, ...] = ()

    @property
    def utterances(self) -> list[dict[str, Any]]:
        return normalize_utterances(self.transcript)

    @property
    def speakers(self) -> list[str]:
        return collect_speakers(self.transcript)


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise TranscriptError(f"Could not read {path.name}: {error}") from error


def load_run(output_dir: str | Path, *, require_transcript: bool = True) -> LoadedRun:
    output_dir = Path(output_dir).expanduser().resolve()
    if not output_dir.is_dir():
        raise TranscriptError(f"Output directory does not exist: {output_dir}")
    transcript_path = output_dir / "transcript.json"
    if require_transcript and not transcript_path.is_file():
        raise TranscriptError(
            f"transcript.json was not found in {output_dir}. "
            "The run may not have included the JSON output format."
        )
    transcript = _read_json(transcript_path, {})
    manifest = _read_json(output_dir / "manifest.json", {})
    diarization = _read_json(output_dir / "diarization.json", None)
    if not isinstance(transcript, dict):
        raise TranscriptError("transcript.json does not contain a JSON object.")
    if not isinstance(manifest, dict):
        manifest = {}
    if diarization is not None and not isinstance(diarization, dict):
        diarization = None
    artifacts = tuple(
        sorted(
            path.name
            for path in output_dir.iterdir()
            if path.is_file() and not path.name.startswith(".")
        )
    )
    return LoadedRun(
        output_dir=output_dir,
        manifest=manifest,
        transcript=transcript,
        diarization=diarization,
        artifacts=artifacts,
    )


def normalize_utterances(transcript: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate((transcript or {}).get("utterances", [])):
        if not isinstance(raw, dict):
            continue
        try:
            start = float(raw.get("start", 0.0))
            end = float(raw.get("end", start))
        except (TypeError, ValueError):
            continue
        words = []
        for word in raw.get("words", []):
            if not isinstance(word, dict):
                continue
            try:
                words.append(
                    {
                        "text": str(word.get("text", "")),
                        "start": float(word.get("start", start)),
                        "end": float(word.get("end", end)),
                    }
                )
            except (TypeError, ValueError):
                continue
        rows.append(
            {
                "id": str(raw.get("id", index)),
                "speaker": str(raw.get("speaker", "SPEAKER")),
                "start": start,
                "end": end,
                "duration": max(0.0, end - start),
                "text": str(raw.get("text", "")),
                "language": str(raw.get("language", "")),
                "words": words,
            }
        )
    return rows


def collect_speakers(transcript: dict[str, Any] | None) -> list[str]:
    declared = [
        str(value)
        for value in (transcript or {}).get("speakers", [])
        if str(value).strip()
    ]
    if declared:
        return list(dict.fromkeys(declared))
    seen: dict[str, None] = {}
    for utterance in normalize_utterances(transcript):
        seen.setdefault(utterance["speaker"], None)
    return list(seen)


def filter_utterances(
    utterances: Iterable[dict[str, Any]],
    *,
    query: str = "",
    speaker: str | None = None,
) -> list[dict[str, Any]]:
    needle = (query or "").strip().casefold()
    rows: list[dict[str, Any]] = []
    for utterance in utterances:
        if (
            speaker
            and speaker != "All speakers"
            and utterance.get("speaker") != speaker
        ):
            continue
        if needle:
            haystack = " ".join(
                [
                    str(utterance.get("speaker", "")),
                    str(utterance.get("text", "")),
                    " ".join(
                        str(word.get("text", "")) for word in utterance.get("words", [])
                    ),
                ]
            ).casefold()
            if needle not in haystack:
                continue
        rows.append(utterance)
    return rows


def speaker_badge_class(speaker: str, speakers: Iterable[str]) -> str:
    ordered = sorted({str(value) for value in speakers})
    try:
        index = ordered.index(str(speaker))
    except ValueError:
        index = 0
    return _SPEAKER_CLASSES[index % len(_SPEAKER_CLASSES)]


def format_clock(seconds: float | None) -> str:
    try:
        total = max(0, round(float(seconds or 0.0)))
    except (TypeError, ValueError):
        total = 0
    hours, remainder = divmod(total, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
    return f"{minutes:02d}:{seconds_part:02d}"


def format_duration(seconds: float | None) -> str:
    try:
        total = max(0, round(float(seconds or 0.0)))
    except (TypeError, ValueError):
        total = 0
    hours, remainder = divmod(total, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds_part:02d}s"
    return f"{seconds_part}s"


def source_duration(loaded: LoadedRun) -> float | None:
    for source in (
        loaded.manifest.get("source"),
        loaded.transcript.get("source"),
    ):
        if isinstance(source, dict):
            try:
                return float(source["duration"])
            except (KeyError, TypeError, ValueError):
                continue
    return None


def artifact_path(output_dir: str | Path, name: str) -> Path | None:
    if not name or Path(name).name != name:
        return None
    if name not in DOWNLOADABLE_ARTIFACTS:
        return None
    base = Path(output_dir).expanduser().resolve()
    candidate = (base / name).resolve()
    if not candidate.is_relative_to(base):
        return None
    if not candidate.is_file():
        return None
    return candidate


def available_artifacts(output_dir: str | Path) -> list[tuple[str, str, Path]]:
    base = Path(output_dir).expanduser().resolve()
    result: list[tuple[str, str, Path]] = []
    for name, label in DOWNLOADABLE_ARTIFACTS.items():
        path = artifact_path(base, name)
        if path is not None:
            result.append((name, label, path))
    return result


def manifest_summary(loaded: LoadedRun) -> dict[str, Any]:
    utterances = loaded.utterances
    speakers = loaded.speakers
    duration = source_duration(loaded)
    languages = sorted(
        {
            str(utterance.get("language", "")).strip()
            for utterance in utterances
            if str(utterance.get("language", "")).strip()
        }
    )
    return {
        "duration": duration,
        "utterances": len(utterances),
        "speakers": len(speakers),
        "chunks": loaded.manifest.get("chunk_count"),
        "languages": languages,
        "source": (
            loaded.manifest.get("source", {}).get("path")
            if isinstance(loaded.manifest.get("source"), dict)
            else None
        ),
    }


def display_speaker(speaker: str, names: Mapping[str, str] | None = None) -> str:
    """Return the display label for a speaker id, applying display-level renames."""
    speaker = str(speaker)
    if names:
        renamed = str(names.get(speaker, "") or "").strip()
        if renamed:
            return renamed
    return speaker


def _utterance_speaker(
    utterance: Mapping[str, Any], names: Mapping[str, str] | None
) -> str:
    return display_speaker(str(utterance.get("speaker", "")), names)


def _utterance_start(utterance: Mapping[str, Any]) -> float:
    try:
        return float(utterance.get("start", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _utterance_end(utterance: Mapping[str, Any]) -> float:
    try:
        return float(utterance.get("end", 0.0))
    except (TypeError, ValueError):
        return 0.0


def render_transcript_txt(
    utterances: Iterable[Mapping[str, Any]],
    names: Mapping[str, str] | None = None,
) -> str:
    """Render utterances as plain text, mirroring writers.write_txt exactly."""
    lines = [
        f"[{vtt_timestamp(_utterance_start(utterance))[:-4]} - "
        f"{vtt_timestamp(_utterance_end(utterance))[:-4]}] "
        f"{_utterance_speaker(utterance, names)}: {utterance.get('text', '')}"
        for utterance in utterances
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def render_transcript_srt(
    utterances: Iterable[Mapping[str, Any]],
    names: Mapping[str, str] | None = None,
) -> str:
    """Render utterances as SRT subtitles, mirroring writers.write_srt exactly."""
    blocks: list[str] = []
    for index, utterance in enumerate(utterances, start=1):
        blocks.append(
            f"{index}\n"
            f"{srt_timestamp(_utterance_start(utterance))} --> "
            f"{srt_timestamp(_utterance_end(utterance))}\n"
            f"{_utterance_speaker(utterance, names)}: {utterance.get('text', '')}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_transcript_vtt(
    utterances: Iterable[Mapping[str, Any]],
    names: Mapping[str, str] | None = None,
) -> str:
    """Render utterances as WebVTT cues, mirroring writers.write_vtt exactly."""
    blocks = ["WEBVTT"]
    for utterance in utterances:
        blocks.append(
            f"{vtt_timestamp(_utterance_start(utterance))} --> "
            f"{vtt_timestamp(_utterance_end(utterance))}\n"
            f"{_utterance_speaker(utterance, names)}: {utterance.get('text', '')}"
        )
    return "\n\n".join(blocks) + "\n"


_TEXT_ARTIFACT_RENDERERS = {
    "transcript.txt": render_transcript_txt,
    "transcript.srt": render_transcript_srt,
    "transcript.vtt": render_transcript_vtt,
}


def build_artifacts_zip(
    output_dir: str | Path,
    selected_names: Iterable[str],
    utterances: Iterable[Mapping[str, Any]],
    names: Mapping[str, str] | None = None,
) -> bytes:
    """Build an in-memory zip of the selected artifacts.

    Text formats (txt/srt/vtt) are re-rendered from the utterances with the
    display-level speaker renames applied; every other artifact is read from
    disk byte-identically. Unknown or missing artifacts are skipped.
    """
    base = Path(output_dir).expanduser().resolve()
    rows = list(utterances)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        seen: set[str] = set()
        for name in selected_names:
            if name in seen or name not in DOWNLOADABLE_ARTIFACTS:
                continue
            seen.add(name)
            renderer = _TEXT_ARTIFACT_RENDERERS.get(name)
            if renderer is not None:
                archive.writestr(name, renderer(rows, names))
                continue
            path = artifact_path(base, name)
            if path is None:
                continue
            archive.write(path, arcname=name)
    return buffer.getvalue()
