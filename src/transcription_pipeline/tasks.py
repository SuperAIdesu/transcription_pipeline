from __future__ import annotations

import os
from pathlib import Path

import ray

from .artifacts import write_json, write_jsonl
from .asr import detect_platform
from .audio import canonicalize, probe_duration, source_sha256
from .chunking import build_chunks
from .models import DiarizationResult
from .transfer import download_file


def resolve_input_source(
    input_path: str,
    work_dir: str,
    *,
    input_url: str | None,
    input_name: str | None,
    expected_sha256: str | None,
    verify_tls: bool = True,
) -> Path:
    """Return a locally readable input path.

    Local client files are staged under the job's S3 prefix and downloaded
    through a presigned URL here. Cluster-side paths are returned unchanged.
    """
    source = Path(input_path)
    if input_url:
        name = Path(input_name or source.name or "input").name
        target = Path(work_dir) / "input" / name
        source = download_file(input_url, target, verify_tls=verify_tls)
    if expected_sha256:
        actual = source_sha256(source)
        if actual != expected_sha256:
            raise RuntimeError(
                f"Staged input checksum mismatch for {source}: "
                f"expected {expected_sha256}, got {actual}"
            )
    return source


def prepare_audio_impl(
    input_path: str,
    work_dir: str,
    start: float | None,
    duration: float | None,
    *,
    input_url: str | None = None,
    input_name: str | None = None,
    expected_sha256: str | None = None,
    verify_tls: bool = True,
) -> dict:
    source = resolve_input_source(
        input_path,
        work_dir,
        input_url=input_url,
        input_name=input_name,
        expected_sha256=expected_sha256,
        verify_tls=verify_tls,
    )
    canonical = Path(work_dir) / "audio" / "16k_mono.wav"
    canonicalize(source, canonical, start=start, duration=duration)
    duration_s = probe_duration(canonical)
    return {
        "canonical_path": str(canonical),
        "duration": duration_s,
        "sha256": source_sha256(source),
        "staged_path": str(source),
    }


def diarize_impl(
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

    # Prefer an accelerator when one is visible. On the Ray cluster the actor
    # always holds a GPU (num_gpus=1), so this resolves to "cuda:0" exactly as
    # before; the local backend transparently falls back to CPU-only hosts.
    device = "cpu" if detect_platform() == "cpu" else "cuda:0"
    diarizer = PyannoteDiarizer(
        model_id,
        os.getenv("HF_TOKEN"),
        device,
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


def chunk_audio_impl(
    canonical_path: str,
    duration: float,
    diarization: dict,
    run_dir: str,
    work_dir: str,
    *,
    max_chunk_s: float,
    min_turn_s: float,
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
        speaker_turns=result.exclusive_turns,
        audio_path=Path(canonical_path),
        duration=duration,
        chunks_dir=chunks_dir,
        max_chunk_s=max_chunk_s,
        min_turn_s=min_turn_s,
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


# Remote aliases keep ``prepare_audio.remote(...)`` call sites unchanged while
# exposing plain implementations for the local (non-Ray) runner.
prepare_audio = ray.remote(num_cpus=1)(prepare_audio_impl)
diarize = ray.remote(num_gpus=1)(diarize_impl)
chunk_audio = ray.remote(num_cpus=1)(chunk_audio_impl)
