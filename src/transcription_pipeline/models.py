from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class SpeechRegion:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, float]:
        return {"start": round(self.start, 3), "end": round(self.end, 3)}


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpeakerTurn:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            speaker=str(data["speaker"]),
        )


@dataclass(frozen=True, slots=True)
class DiarizationResult:
    speakers: tuple[str, ...]
    turns: tuple[SpeakerTurn, ...]
    exclusive_turns: tuple[SpeakerTurn, ...]
    speech_regions: tuple[SpeechRegion, ...]
    coverage: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "speakers": list(self.speakers),
            "turns": [turn.to_dict() for turn in self.turns],
            "exclusive_turns": [turn.to_dict() for turn in self.exclusive_turns],
            "speech_regions": [region.to_dict() for region in self.speech_regions],
            "coverage": round(self.coverage, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiarizationResult:
        return cls(
            speakers=tuple(str(speaker) for speaker in data.get("speakers", [])),
            turns=tuple(SpeakerTurn.from_dict(turn) for turn in data.get("turns", [])),
            exclusive_turns=tuple(
                SpeakerTurn.from_dict(turn) for turn in data.get("exclusive_turns", [])
            ),
            speech_regions=tuple(
                SpeechRegion(start=float(region["start"]), end=float(region["end"]))
                for region in data.get("speech_regions", [])
            ),
            coverage=float(data.get("coverage", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    start: float
    end: float
    speaker: str
    audio_path: Path

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self, relative_to: Path | None = None) -> dict[str, Any]:
        audio_path = self.audio_path
        if relative_to is not None:
            try:
                audio_path = audio_path.relative_to(relative_to)
            except ValueError:
                pass
        return {
            "id": self.id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
            "duration": round(self.duration, 3),
            "audio_path": str(audio_path),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path | None = None) -> Chunk:
        path = Path(str(data["audio_path"]))
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
        return cls(
            id=str(data["id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            speaker=str(data["speaker"]),
            audio_path=path,
        )


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Word:
        return cls(
            text=str(data["text"]),
            start=float(data["start"]),
            end=float(data["end"]),
        )


@dataclass(slots=True)
class ChunkResult:
    chunk_id: str
    language: str = ""
    text: str = ""
    words: tuple[Word, ...] = ()
    alignment: str = "none"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "language": self.language,
            "text": self.text,
            "words": [word.to_dict() for word in self.words],
            "alignment": self.alignment,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkResult:
        return cls(
            chunk_id=str(data["chunk_id"]),
            language=str(data.get("language", "")),
            text=str(data.get("text", "")),
            words=tuple(Word.from_dict(word) for word in data.get("words", [])),
            alignment=str(data.get("alignment", "none")),
            error=data.get("error"),
        )


@dataclass(frozen=True, slots=True)
class Utterance:
    id: str
    speaker: str
    start: float
    end: float
    text: str
    language: str
    words: tuple[Word, ...]
    chunk_ids: tuple[str, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "speaker": self.speaker,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "text": self.text,
            "language": self.language,
            "words": [word.to_dict() for word in self.words],
            "chunk_ids": list(self.chunk_ids),
        }


@dataclass(frozen=True, slots=True)
class Transcript:
    schema_version: int
    source: dict[str, Any]
    config: dict[str, Any]
    speakers: tuple[str, ...]
    utterances: tuple[Utterance, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "config": self.config,
            "speakers": list(self.speakers),
            "utterances": [utterance.to_dict() for utterance in self.utterances],
        }
