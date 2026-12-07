from __future__ import annotations

from pathlib import Path

from transcription_pipeline.assembly import assemble, smart_join
from transcription_pipeline.models import Chunk, ChunkResult, Word


def _chunk(identifier: str, start: float, end: float, speaker: str) -> Chunk:
    return Chunk(
        id=identifier,
        start=start,
        end=end,
        speaker=speaker,
        audio_path=Path(f"{identifier}.wav"),
    )


def test_assemble_merges_same_speaker_and_splits_on_gap() -> None:
    chunks = (
        _chunk("c1", 0.0, 2.0, "SPEAKER_00"),
        _chunk("c2", 2.0, 4.0, "SPEAKER_00"),
        _chunk("c3", 4.5, 6.0, "SPEAKER_01"),
        _chunk("c4", 9.0, 10.0, "SPEAKER_01"),
    )
    results = (
        ChunkResult(
            chunk_id="c1",
            language="English",
            text="Hello",
            words=(Word("Hello", 0.0, 1.0),),
            alignment="word",
        ),
        ChunkResult(
            chunk_id="c2",
            language="English",
            text="world",
            words=(Word("world", 2.0, 3.0),),
            alignment="word",
        ),
        ChunkResult(chunk_id="c3", language="Chinese", text="你好", alignment="segment"),
        ChunkResult(chunk_id="c4", language="Chinese", text="再见", alignment="segment"),
    )

    utterances = assemble(chunks, results, utterance_gap_s=0.8, max_utterance_s=60.0)

    assert len(utterances) == 3
    assert utterances[0].text == "Hello world"
    assert utterances[0].speaker == "SPEAKER_00"
    assert len(utterances[0].words) == 2
    assert utterances[1].text == "你好"
    assert utterances[1].language == "Chinese"
    assert utterances[2].start == 9.0


def test_assemble_joins_cjk_without_space() -> None:
    chunks = (
        _chunk("c1", 0.0, 1.0, "SPEAKER_00"),
        _chunk("c2", 1.0, 2.0, "SPEAKER_00"),
    )
    results = (
        ChunkResult(chunk_id="c1", language="Chinese", text="你", alignment="segment"),
        ChunkResult(chunk_id="c2", language="Chinese", text="好", alignment="segment"),
    )
    utterances = assemble(chunks, results, utterance_gap_s=0.8, max_utterance_s=60.0)
    assert utterances[0].text == "你好"


def test_smart_join_respects_punctuation_and_cjk() -> None:
    assert smart_join("Hello", "world") == "Hello world"
    assert smart_join("Hello", ",") == "Hello,"
    assert smart_join("你", "好") == "你好"
