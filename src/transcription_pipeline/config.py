from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .hotwords import build_hotword_context

SCHEMA_VERSION = 1

LANGUAGE_ALIASES = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
}


def load_hf_token(explicit: str | None = None) -> str | None:
    load_dotenv()
    return explicit or os.getenv("HF_TOKEN")


def normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    value = language.strip()
    if not value:
        return None
    alias = LANGUAGE_ALIASES.get(value.lower())
    if alias is not None:
        return alias
    return value[:1].upper() + value[1:].lower()


def resolve_device(device: str) -> str:
    if device == "auto":
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0"
    return device


@dataclass(frozen=True, slots=True)
class Settings:
    input_path: Path
    output_dir: Path
    start: float | None = None
    duration: float | None = None
    device: str = "auto"
    hf_token: str | None = None
    diarization_model: str = "pyannote/speaker-diarization-community-1"
    asr_model: str = "Qwen/Qwen3-ASR-1.7B"
    aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    language: str | None = None
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    max_chunk_s: float = 30.0
    min_speech_s: float = 0.2
    merge_speech_gap_s: float = 0.25
    min_chunk_s: float = 0.3
    pad_s: float = 0.15
    merge_chunk_gap_s: float = 0.25
    utterance_gap_s: float = 0.8
    max_utterance_s: float = 60.0
    batch_size: int = 8
    max_new_tokens: int = 512
    hotwords: tuple[str, ...] = ()
    align: bool = True
    resume: bool = False
    force: bool = False
    fail_fast: bool = False
    log_level: str = "INFO"
    formats: tuple[str, ...] = ("json", "txt", "srt", "vtt", "rttm")

    def __post_init__(self) -> None:
        if self.start is not None and self.start < 0:
            raise ValueError("start must be >= 0")
        if self.duration is not None and self.duration <= 0:
            raise ValueError("duration must be > 0")
        if self.num_speakers is not None and self.num_speakers < 1:
            raise ValueError("num_speakers must be >= 1")
        if self.min_speakers is not None and self.min_speakers < 1:
            raise ValueError("min_speakers must be >= 1")
        if self.max_speakers is not None and self.max_speakers < 1:
            raise ValueError("max_speakers must be >= 1")
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise ValueError("min_speakers must be <= max_speakers")
        if self.max_chunk_s <= 0:
            raise ValueError("max_chunk_s must be > 0")
        if self.min_chunk_s < 0:
            raise ValueError("min_chunk_s must be >= 0")
        if self.min_chunk_s > self.max_chunk_s:
            raise ValueError("min_chunk_s must be <= max_chunk_s")
        if self.utterance_gap_s < 0:
            raise ValueError("utterance_gap_s must be >= 0")
        if self.max_utterance_s <= 0:
            raise ValueError("max_utterance_s must be > 0")
        if self.min_speech_s < 0:
            raise ValueError("min_speech_s must be >= 0")
        if self.pad_s < 0:
            raise ValueError("pad_s must be >= 0")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")

    def hotword_context(self) -> str:
        return build_hotword_context(self.hotwords)

    def public_config(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("hf_token", None)
        data["input_path"] = str(self.input_path)
        data["output_dir"] = str(self.output_dir)
        data["formats"] = list(self.formats)
        data["hotwords"] = list(self.hotwords)
        return data

    def stage_config(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "start": self.start,
            "duration": self.duration,
            "diarization_model": self.diarization_model,
            "asr_model": self.asr_model,
            "aligner_model": self.aligner_model,
            "language": normalize_language(self.language),
            "num_speakers": self.num_speakers,
            "min_speakers": self.min_speakers,
            "max_speakers": self.max_speakers,
            "max_chunk_s": self.max_chunk_s,
            "min_speech_s": self.min_speech_s,
            "merge_speech_gap_s": self.merge_speech_gap_s,
            "min_chunk_s": self.min_chunk_s,
            "pad_s": self.pad_s,
            "merge_chunk_gap_s": self.merge_chunk_gap_s,
            "utterance_gap_s": self.utterance_gap_s,
            "max_utterance_s": self.max_utterance_s,
            "max_new_tokens": self.max_new_tokens,
            "align": self.align,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.stage_config(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
