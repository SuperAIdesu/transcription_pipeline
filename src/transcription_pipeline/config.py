from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .hotwords import build_hotword_context

SCHEMA_VERSION = 1

OUTPUT_FORMATS = ("json", "txt", "srt", "vtt", "rttm")

# Where the ASR model runs: "remote" executes the job on the Ray cluster
# (GPU actors via Ray Data), "local" runs the whole pipeline in-process on
# the local GPU (vLLM, e.g. AMD Strix Halo / ROCm).
BACKENDS = ("remote", "local")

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


@dataclass(frozen=True, slots=True)
class TranscriptionRequest:
    """Everything needed to run one transcription job on the cluster.

    The client fills in ``job_id`` and ``job_dir`` when it submits the job.
    The request is serialized to JSON and passed to the Ray job entrypoint;
    it must never contain the Hugging Face or S3 secrets. Presigned URLs are
    scoped capabilities rather than credentials, and are kept out of the
    public config written into transcripts and manifests.
    """

    input_path: str
    job_id: str = ""
    job_dir: str = ""
    backend: str = "remote"
    keep_remote: bool = False
    input_s3_key: str | None = None
    input_s3_url: str | None = None
    input_name: str | None = None
    input_sha256: str | None = None
    input_size: int | None = None
    output_s3_urls: dict[str, str] = field(default_factory=dict)
    s3_bucket: str | None = None
    s3_prefix: str | None = None
    s3_verify_tls: bool = True
    start: float | None = None
    duration: float | None = None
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
    min_turn_s: float = 0.4
    min_chunk_s: float = 0.8
    pad_s: float = 0.15
    merge_chunk_gap_s: float = 0.8
    utterance_gap_s: float = 0.8
    max_utterance_s: float = 60.0
    batch_size: int = 8
    max_new_tokens: int = 1024
    gpu_memory_utilization: float = 0.65
    max_gpu_workers: int = 4
    hotwords: tuple[str, ...] = ()
    align: bool = True
    fail_fast: bool = False
    formats: tuple[str, ...] = OUTPUT_FORMATS

    def __post_init__(self) -> None:
        if not self.input_path:
            raise ValueError("input_path is required")
        object.__setattr__(self, "input_path", str(self.input_path))
        object.__setattr__(self, "job_dir", str(self.job_dir))
        if self.backend not in BACKENDS:
            raise ValueError(
                f"backend must be one of {', '.join(BACKENDS)}, "
                f"got {self.backend!r}"
            )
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
        if self.min_turn_s < 0:
            raise ValueError("min_turn_s must be >= 0")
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
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.max_gpu_workers < 1:
            raise ValueError("max_gpu_workers must be >= 1")
        if not self.formats:
            raise ValueError("At least one output format is required")
        invalid_formats = [
            value for value in self.formats if value not in OUTPUT_FORMATS
        ]
        if invalid_formats:
            raise ValueError(
                f"Unsupported format(s): {', '.join(invalid_formats)}"
            )

    @property
    def run_dir(self) -> Path:
        return Path(self.job_dir) / "run"

    @property
    def work_dir(self) -> Path:
        return Path(self.job_dir) / "work"

    def hotword_context(self) -> str:
        return build_hotword_context(self.hotwords)

    def public_config(self) -> dict[str, Any]:
        data = self.to_dict()
        for key in (
            "job_id",
            "job_dir",
            "keep_remote",
            "input_s3_url",
            "output_s3_urls",
            "s3_bucket",
            "s3_prefix",
            "s3_verify_tls",
        ):
            data.pop(key, None)
        data["input_path"] = str(self.input_path)
        return data

    def fingerprint(self) -> str:
        payload = {
            key: value
            for key, value in self.public_config().items()
            if key != "input_path"
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hotwords"] = list(self.hotwords)
        data["formats"] = list(self.formats)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptionRequest:
        known = {field.name for field in fields(cls)}
        values = {key: value for key, value in data.items() if key in known}
        values["hotwords"] = tuple(values.get("hotwords", ()))
        values["formats"] = tuple(values.get("formats", OUTPUT_FORMATS))
        values["output_s3_urls"] = dict(values.get("output_s3_urls") or {})
        return cls(**values)
