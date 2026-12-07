from __future__ import annotations

from pathlib import Path

from tests.helpers import write_tone
from transcription_pipeline.config import Settings
from transcription_pipeline.models import (
    ChunkResult,
    DiarizationResult,
    SpeakerTurn,
    SpeechRegion,
    Word,
)
from transcription_pipeline.pipeline import TranscriptionPipeline


class FakeDiarizer:
    def __init__(self) -> None:
        self.closed = False

    def diarize(self, audio_path, duration, **kwargs) -> DiarizationResult:
        turns = (
            SpeakerTurn(0.0, 4.0, "SPEAKER_00"),
            SpeakerTurn(4.0, 8.0, "SPEAKER_01"),
        )
        return DiarizationResult(
            speakers=("SPEAKER_00", "SPEAKER_01"),
            turns=turns,
            exclusive_turns=turns,
            speech_regions=(SpeechRegion(0.0, 8.0),),
            coverage=1.0,
        )

    def close(self) -> None:
        self.closed = True


class FakeASR:
    def __init__(self) -> None:
        self.contexts: list[str] = []

    def transcribe(self, chunks, language, context="") -> list[ChunkResult]:
        self.contexts.append(context)
        return [
            ChunkResult(
                chunk_id=chunk.id,
                language="English",
                text=f"text {chunk.id}",
                alignment="segment",
            )
            for chunk in chunks
        ]

    def close(self) -> None:
        pass


class FakeAligner:
    def align(self, chunk, result) -> ChunkResult:
        return ChunkResult(
            chunk_id=result.chunk_id,
            language=result.language,
            text=result.text,
            words=(Word(text=result.text, start=chunk.start, end=chunk.end),),
            alignment="word",
        )

    def close(self) -> None:
        pass


class UnusedDiarizer(FakeDiarizer):
    def diarize(self, *args, **kwargs):
        raise AssertionError("diarizer should not run on resume")


class UnusedASR(FakeASR):
    def transcribe(self, *args, **kwargs):
        raise AssertionError("asr should not run on resume")


class UnusedAligner(FakeAligner):
    def align(self, *args, **kwargs):
        raise AssertionError("aligner should not run on resume")


def _settings(tmp_path: Path, tone: Path, *, resume: bool = False) -> Settings:
    return Settings(
        input_path=tone,
        output_dir=tmp_path / "run",
        device="cpu",
        max_chunk_s=3.0,
        min_chunk_s=0.2,
        min_speech_s=0.1,
        merge_speech_gap_s=0.1,
        pad_s=0.0,
        resume=resume,
    )


def test_pipeline_writes_artifacts_and_resumes(tmp_path: Path) -> None:
    tone = write_tone(tmp_path / "tone.wav", duration=8.0)
    settings = _settings(tmp_path, tone)
    transcript = TranscriptionPipeline(
        settings,
        diarizer=FakeDiarizer(),
        asr=FakeASR(),
        aligner=FakeAligner(),
    ).run()

    output = settings.output_dir
    assert len(transcript.utterances) == 2
    assert transcript.utterances[0].text.startswith("text chunk-")
    assert transcript.utterances[0].words
    for name in (
        "manifest.json",
        "diarization.json",
        "diarization.rttm",
        "chunks.jsonl",
        "asr.jsonl",
        "alignment.jsonl",
        "transcript.json",
        "transcript.txt",
        "transcript.srt",
        "transcript.vtt",
    ):
        assert (output / name).exists(), name

    resumed = TranscriptionPipeline(
        _settings(tmp_path, tone, resume=True),
        diarizer=UnusedDiarizer(),
        asr=UnusedASR(),
        aligner=UnusedAligner(),
    ).run()
    assert len(resumed.utterances) == 2


def test_pipeline_no_align_skips_aligner(tmp_path: Path) -> None:
    tone = write_tone(tmp_path / "tone.wav", duration=4.0)
    settings = Settings(
        input_path=tone,
        output_dir=tmp_path / "run-no-align",
        device="cpu",
        max_chunk_s=3.0,
        min_chunk_s=0.2,
        min_speech_s=0.1,
        merge_speech_gap_s=0.1,
        pad_s=0.0,
        align=False,
    )
    transcript = TranscriptionPipeline(
        settings,
        diarizer=FakeDiarizer(),
        asr=FakeASR(),
        aligner=UnusedAligner(),
    ).run()
    assert transcript.utterances
    assert all(not utterance.words for utterance in transcript.utterances)


def test_pipeline_relative_output_dir_resumes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_tone(Path("tone.wav"), duration=4.0)
    settings = Settings(
        input_path=Path("tone.wav"),
        output_dir=Path("run"),
        device="cpu",
        max_chunk_s=30.0,
        min_chunk_s=0.2,
        min_speech_s=0.1,
        merge_speech_gap_s=0.1,
        pad_s=0.0,
    )
    TranscriptionPipeline(
        settings,
        diarizer=FakeDiarizer(),
        asr=FakeASR(),
        aligner=FakeAligner(),
    ).run()

    import json

    rows = [
        json.loads(line)
        for line in (Path("run") / "chunks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert rows[0]["audio_path"].startswith("chunks/")

    resumed = TranscriptionPipeline(
        Settings(
            input_path=Path("tone.wav"),
            output_dir=Path("run"),
            device="cpu",
            max_chunk_s=30.0,
            min_chunk_s=0.2,
            min_speech_s=0.1,
            merge_speech_gap_s=0.1,
            pad_s=0.0,
            resume=True,
        ),
        diarizer=UnusedDiarizer(),
        asr=UnusedASR(),
        aligner=UnusedAligner(),
    ).run()
    assert resumed.utterances


def test_pipeline_passes_hotword_context(tmp_path: Path) -> None:
    tone = write_tone(tmp_path / "tone.wav", duration=4.0)
    asr = FakeASR()
    settings = Settings(
        input_path=tone,
        output_dir=tmp_path / "run-hotwords",
        device="cpu",
        max_chunk_s=30.0,
        min_chunk_s=0.2,
        min_speech_s=0.1,
        merge_speech_gap_s=0.1,
        pad_s=0.0,
        hotwords=("Nvidia", "Blackwell"),
    )
    TranscriptionPipeline(
        settings,
        diarizer=FakeDiarizer(),
        asr=asr,
        aligner=FakeAligner(),
    ).run()
    assert asr.contexts == ["Vocabulary: Nvidia, Blackwell"]


def test_pipeline_changed_hotwords_reruns_asr_only(tmp_path: Path) -> None:
    tone = write_tone(tmp_path / "tone.wav", duration=4.0)
    base = {
        "input_path": tone,
        "output_dir": tmp_path / "run-hotword-resume",
        "device": "cpu",
        "max_chunk_s": 30.0,
        "min_chunk_s": 0.2,
        "min_speech_s": 0.1,
        "merge_speech_gap_s": 0.1,
        "pad_s": 0.0,
    }
    TranscriptionPipeline(
        Settings(**base, hotwords=("Nvidia",)),
        diarizer=FakeDiarizer(),
        asr=FakeASR(),
        aligner=FakeAligner(),
    ).run()

    asr = FakeASR()
    TranscriptionPipeline(
        Settings(**base, hotwords=("Nvidia", "Blackwell"), resume=True),
        diarizer=UnusedDiarizer(),
        asr=asr,
        aligner=FakeAligner(),
    ).run()
    assert asr.contexts == ["Vocabulary: Nvidia, Blackwell"]
