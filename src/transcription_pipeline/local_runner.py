"""Fully local pipeline execution (no Ray, no S3).

Runs the same stages and writes the same artifacts as
:func:`transcription_pipeline.job.run`, but every stage executes in-process:
audio preparation and chunking on the CPU, diarization on the local
accelerator (falling back to CPU), and ASR through
:func:`transcription_pipeline.asr.build_asr_backend` on the local GPU.

The request's input is read directly from ``request.input_path``; nothing is
downloaded from or uploaded to S3.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

from .artifacts import utc_now, write_json
from .asr import build_asr_backend
from .config import SCHEMA_VERSION, TranscriptionRequest, normalize_language
from .job import _finalize_outputs, _write_manifest
from .models import Chunk, ChunkResult
from .tasks import chunk_audio_impl, diarize_impl, prepare_audio_impl

logger = logging.getLogger(__name__)

_LOG_INTERVAL = 100


def _require_local_deps() -> None:
    """Fail fast when the optional ``local`` dependencies are missing.

    An environment synced without the ``local`` extra would otherwise run
    audio preparation and diarization first and only then crash deep inside
    pyannote with a confusing GPU kernel error (for example a partial ROCm
    install without the per-architecture device packages). Checking here turns
    that into the actionable installation hint before any stage runs.
    """
    if importlib.util.find_spec("vllm") is None:
        raise ImportError(
            "The local backend requires the optional 'local' dependencies. "
            "Install them with `uv sync --extra local` (when running the GUI, "
            "use `uv sync --extra gui --extra local`)."
        )


def _transcribe_chunks_local(
    chunks: list[Chunk],
    request: TranscriptionRequest,
) -> list[ChunkResult]:
    """Transcribe chunks in order on the local backend.

    Mirrors ``job._transcribe_chunks`` semantics: one backend instance, batches
    of ``request.batch_size`` in chunk order, results keyed by chunk id (so a
    backend may return them out of order), a synthetic "missing ASR result"
    error for absent chunks, and the same ``fail_fast`` failure check.
    """
    if not chunks:
        return []

    backend = build_asr_backend(request)
    language = normalize_language(request.language)
    context = request.hotword_context()

    by_id: dict[str, ChunkResult] = {}
    try:
        for start in range(0, len(chunks), request.batch_size):
            batch = chunks[start : start + request.batch_size]
            if start == 0 or start % (request.batch_size * _LOG_INTERVAL) == 0:
                logger.info(
                    "Transcribing chunks %d-%d of %d with local ASR",
                    start + 1,
                    start + len(batch),
                    len(chunks),
                )
            for result in backend.transcribe(batch, language, context):
                by_id[result.chunk_id] = result
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    results: list[ChunkResult] = []
    for chunk in chunks:
        result = by_id.get(
            chunk.id,
            ChunkResult(chunk_id=chunk.id, error="missing ASR result"),
        )
        results.append(result)

    if request.fail_fast:
        failed = [result for result in results if result.error and not result.text]
        if failed:
            raise RuntimeError(
                f"ASR/alignment failed for {len(failed)} chunk(s); "
                f"first error: {failed[0].error}"
            )
    return results


def run_local(request: TranscriptionRequest) -> Path:
    """Run one transcription job entirely on this machine.

    Returns the run directory containing the final artifacts.
    """
    _require_local_deps()

    if not request.job_id:
        raise ValueError("job_id is required")
    if not request.job_dir:
        raise ValueError("job_dir is required")

    job_dir = Path(request.job_dir)
    run_dir = request.run_dir
    work_dir = request.work_dir

    job_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    created_at = utc_now()
    job_record = {
        "schema_version": SCHEMA_VERSION,
        "job_id": request.job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "running",
        "backend": request.backend,
        "input_path": request.input_path,
        "job_dir": request.job_dir,
        "config": request.public_config(),
    }
    write_json(job_dir / "job.json", job_record)

    try:
        logger.info("Preparing audio: %s", request.input_path)
        prepared = prepare_audio_impl(
            request.input_path,
            str(work_dir),
            request.start,
            request.duration,
            input_url=None,
            input_name=None,
            expected_sha256=request.input_sha256,
            verify_tls=request.s3_verify_tls,
        )
        duration = float(prepared["duration"])
        canonical_path = str(prepared["canonical_path"])

        logger.info("Running diarization (duration %.1fs)", duration)
        diarization = diarize_impl(
            canonical_path,
            duration,
            str(run_dir),
            model_id=request.diarization_model,
            num_speakers=request.num_speakers,
            min_speakers=request.min_speakers,
            max_speakers=request.max_speakers,
            min_speech_s=request.min_speech_s,
            merge_speech_gap_s=request.merge_speech_gap_s,
        )
        logger.info(
            "Diarization found %d speakers, coverage %.1f%%",
            len(diarization.get("speakers", [])),
            float(diarization.get("coverage", 0.0)) * 100,
        )

        logger.info("Building chunks")
        chunk_rows = chunk_audio_impl(
            canonical_path,
            duration,
            diarization,
            str(run_dir),
            str(work_dir),
            max_chunk_s=request.max_chunk_s,
            min_turn_s=request.min_turn_s,
            min_chunk_s=request.min_chunk_s,
            pad_s=request.pad_s,
            merge_chunk_gap_s=request.merge_chunk_gap_s,
        )
        logger.info("Built %d chunks", len(chunk_rows))

        chunks = [Chunk.from_dict(row) for row in chunk_rows]
        results = _transcribe_chunks_local(chunks, request)

        chunks, utterances, transcript = _finalize_outputs(
            run_dir,
            request,
            prepared,
            duration,
            diarization,
            chunk_rows,
            results,
        )
        _write_manifest(
            run_dir,
            request,
            created_at,
            transcript,
            utterances,
            len(chunks),
        )

        job_record.update(
            {
                "updated_at": utc_now(),
                "status": "succeeded",
                "artifacts": sum(
                    1 for path in run_dir.rglob("*") if path.is_file()
                ),
                "output_dir": str(run_dir),
            }
        )
        write_json(job_dir / "job.json", job_record)
        return run_dir
    except Exception as error:
        job_record.update(
            {
                "updated_at": utc_now(),
                "status": "failed",
                "error": f"{type(error).__name__}: {error}"[:2000],
            }
        )
        write_json(job_dir / "job.json", job_record)
        raise
