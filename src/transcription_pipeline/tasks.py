from __future__ import annotations

import os
from pathlib import Path

import ray

from .artifacts import write_json, write_jsonl
from .audio import canonicalize, probe_duration, source_sha256
from .chunking import build_chunks
from .models import DiarizationResult


@ray.remote(num_cpus=1)
def prepare_audio(
    input_path: str,
    work_dir: str,
    start: float | None,
    duration: float | None,
) -> dict:
    source = Path(input_path)
    canonical = Path(work_dir) / "audio" / "16k_mono.wav"
    canonicalize(source, canonical, start=start, duration=duration)
    duration_s = probe_duration(canonical)
    return {
        "canonical_path": str(canonical),
        "duration": duration_s,
        "sha256": source_sha256(source),
    }


@ray.remote(num_gpus=1)
def diarize(
    canonical_path: str,
    duration: float,
    run_dir: str,
    *,
    model_id: str,
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
    min_speech_s: float,
    merge_speech_gap_s: float,
) -> dict:
    from .stages.diarization import PyannoteDiarizer

    diarizer = PyannoteDiarizer(
        model_id,
        os.getenv("HF_TOKEN"),
        "cuda:0",
    )
    try:
        result = diarizer.diarize(
            Path(canonical_path),
            duration,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            min_speech_s=min_speech_s,
            merge_speech_gap_s=merge_speech_gap_s,
        )
    finally:
        diarizer.close()

    if not result.speech_regions:
        raise RuntimeError(
            "Diarization produced no speech regions. "
            "Check the audio and model access."
        )

    run_path = Path(run_dir)
    write_json(run_path / "diarization.json", result.to_dict())
    return result.to_dict()


@ray.remote(num_cpus=1)
def chunk_audio(
    canonical_path: str,
    duration: float,
    diarization: dict,
    run_dir: str,
    work_dir: str,
    *,
    max_chunk_s: float,
    min_chunk_s: float,
    pad_s: float,
    merge_chunk_gap_s: float,
) -> list[dict]:
    run_path = Path(run_dir)
    job_dir = run_path.parent
    chunks_dir = Path(work_dir) / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    result = DiarizationResult.from_dict(diarization)
    chunks = build_chunks(
        speech_regions=result.speech_regions,
        speaker_turns=result.exclusive_turns,
        audio_path=Path(canonical_path),
        duration=duration,
        chunks_dir=chunks_dir,
        max_chunk_s=max_chunk_s,
        min_chunk_s=min_chunk_s,
        pad_s=pad_s,
        merge_chunk_gap_s=merge_chunk_gap_s,
    )
    if not chunks:
        raise RuntimeError("Chunking produced no chunks.")

    write_jsonl(
        run_path / "chunks.jsonl",
        [chunk.to_dict(relative_to=job_dir) for chunk in chunks],
    )
    return [chunk.to_dict() for chunk in chunks]
