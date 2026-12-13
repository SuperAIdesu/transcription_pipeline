from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import mimetypes
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import ray

from .artifacts import utc_now, write_json, write_jsonl
from .assembly import assemble
from .config import SCHEMA_VERSION, TranscriptionRequest, normalize_language
from .models import Chunk, ChunkResult, SpeakerTurn, Transcript, Utterance, Word
from .stages.vllm import ASRAlignerActor
from .tasks import chunk_audio, diarize, prepare_audio
from .transfer import put_bytes, put_file, sha256_file
from .writers import write_rttm, write_srt, write_txt, write_vtt

logger = logging.getLogger(__name__)


def _as_result(row: dict) -> ChunkResult:
    words = tuple(
        Word.from_dict(word)
        for word in json.loads(row.get("words_json") or "[]")
    )
    return ChunkResult(
        chunk_id=str(row["chunk_id"]),
        language=str(row.get("language", "")),
        text=str(row.get("text", "")),
        words=words,
        alignment=str(row.get("alignment", "none")),
        error=row.get("error") or None,
    )


def _transcribe_chunks(
    chunks: list[dict],
    request: TranscriptionRequest,
) -> list[ChunkResult]:
    if not chunks:
        return []

    rows = [
        {
            "chunk_id": item["id"],
            "start": item["start"],
            "end": item["end"],
            "speaker": item["speaker"],
            "audio_path": item["audio_path"],
        }
        for item in chunks
    ]

    num_actors = min(
        request.max_gpu_workers,
        max(1, math.ceil(len(rows) / request.batch_size)),
    )
    logger.info(
        "Transcribing %d chunks with %d GPU actor(s), batch_size=%d",
        len(rows),
        num_actors,
        request.batch_size,
    )

    dataset = ray.data.from_items(rows, override_num_blocks=num_actors)
    output = dataset.map_batches(
        ASRAlignerActor,
        batch_size=request.batch_size,
        batch_format="pandas",
        num_gpus=1,
        compute=ray.data.ActorPoolStrategy(size=num_actors),
        fn_constructor_kwargs={
            "asr_model": request.asr_model,
            "aligner_model": request.aligner_model,
            "language": normalize_language(request.language),
            "context": request.hotword_context(),
            "batch_size": request.batch_size,
            "max_new_tokens": request.max_new_tokens,
            "align": request.align,
            "gpu_memory_utilization": request.gpu_memory_utilization,
        },
        udf_modifying_row_count=False,
    ).take_all()

    by_id = {str(row["chunk_id"]): _as_result(row) for row in output}
    results: list[ChunkResult] = []
    for item in chunks:
        result = by_id.get(
            str(item["id"]),
            ChunkResult(
                chunk_id=str(item["id"]),
                error="missing ASR result",
            ),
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


def _write_outputs(
    run_dir: Path,
    transcript: Transcript,
    utterances,
    diarization: dict,
    request: TranscriptionRequest,
) -> None:
    formats = set(request.formats)
    if "json" in formats:
        write_json(run_dir / "transcript.json", transcript.to_dict())
    if "txt" in formats:
        write_txt(run_dir / "transcript.txt", utterances)
    if "srt" in formats:
        write_srt(run_dir / "transcript.srt", utterances)
    if "vtt" in formats:
        write_vtt(run_dir / "transcript.vtt", utterances)
    if "rttm" in formats:
        write_rttm(
            run_dir / "diarization.rttm",
            uri=Path(request.input_path).stem,
            turns=tuple(
                SpeakerTurn.from_dict(turn)
                for turn in diarization.get("turns", [])
            ),
        )


def _write_asr_results(
    run_dir: Path,
    results: list[ChunkResult],
) -> None:
    """Write the per-chunk ASR and alignment artifacts shared by both runners."""
    write_jsonl(
        run_dir / "asr.jsonl",
        [
            replace(
                result,
                words=(),
                alignment="segment" if result.text else "none",
            ).to_dict()
            for result in results
        ],
    )
    write_jsonl(
        run_dir / "alignment.jsonl",
        [result.to_dict() for result in results],
    )


def _build_transcript(
    request: TranscriptionRequest,
    prepared: dict,
    duration: float,
    diarization: dict,
    utterances: list[Utterance],
) -> Transcript:
    source = {
        "path": request.input_path,
        "sha256": prepared["sha256"],
        "duration": round(duration, 3),
        "clip_start": request.start,
        "clip_duration": request.duration,
    }
    if request.input_s3_key:
        source["staged_s3_key"] = request.input_s3_key
        source["staged_name"] = request.input_name
    return Transcript(
        schema_version=SCHEMA_VERSION,
        source=source,
        config=request.public_config(),
        speakers=tuple(str(item) for item in diarization.get("speakers", [])),
        utterances=tuple(utterances),
    )


def _finalize_outputs(
    run_dir: Path,
    request: TranscriptionRequest,
    prepared: dict,
    duration: float,
    diarization: dict,
    chunk_rows: list[dict],
    results: list[ChunkResult],
) -> tuple[list[Chunk], list[Utterance], Transcript]:
    """Turn ASR results into the run artifacts.

    This is the post-ASR tail shared by the remote Ray job and the local
    runner: ASR/alignment JSONL, utterance assembly, transcript construction
    and per-format output writing.
    """
    chunks = [Chunk.from_dict(row) for row in chunk_rows]
    _write_asr_results(run_dir, results)
    utterances = assemble(
        chunks,
        results,
        utterance_gap_s=request.utterance_gap_s,
        max_utterance_s=request.max_utterance_s,
    )
    transcript = _build_transcript(
        request,
        prepared,
        duration,
        diarization,
        utterances,
    )
    _write_outputs(run_dir, transcript, utterances, diarization, request)
    return chunks, utterances, transcript


def _write_manifest(
    run_dir: Path,
    request: TranscriptionRequest,
    created_at: str,
    transcript: Transcript,
    utterances: list[Utterance],
    chunk_count: int,
) -> dict:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "job_id": request.job_id,
        "created_at": created_at,
        "updated_at": utc_now(),
        "status": "succeeded",
        "source": transcript.source,
        "config": transcript.config,
        "speakers": list(transcript.speakers),
        "utterance_count": len(utterances),
        "chunk_count": chunk_count,
    }
    write_json(run_dir / "manifest.json", manifest)
    return manifest


def upload_artifacts(request: TranscriptionRequest, run_dir: Path) -> dict:
    """Upload the run directory through the request's presigned PUT URLs."""
    urls = dict(request.output_s3_urls)
    if not urls:
        raise RuntimeError("The job request has no presigned output URLs")
    manifest_url = urls.pop("_artifacts.json", None)
    if not manifest_url:
        raise RuntimeError("The job request has no presigned manifest URL")

    unexpected = sorted(
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file() and path.relative_to(run_dir).as_posix() not in urls
    )
    if unexpected:
        raise RuntimeError(
            "No presigned output URL for artifact(s): " + ", ".join(unexpected)
        )

    prefix = (request.s3_prefix or "").strip("/")
    job_prefix = f"{prefix}/jobs/{request.job_id}" if prefix else f"jobs/{request.job_id}"

    run_root = run_dir.resolve()
    artifacts: list[dict] = []
    for relative in sorted(urls):
        path = (run_dir / relative).resolve()
        if not path.is_relative_to(run_root):
            raise RuntimeError(
                f"Refusing to upload an artifact outside the run directory: {relative}"
            )
        if not path.is_file():
            continue
        sha256, size = sha256_file(path)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        put_file(
            urls[relative],
            path,
            verify_tls=request.s3_verify_tls,
            content_type=content_type,
        )
        artifacts.append(
            {
                "path": relative,
                "key": f"{job_prefix}/{relative}",
                "sha256": sha256,
                "size": size,
                "content_type": content_type,
            }
        )

    manifest = {
        "job_id": request.job_id,
        "bucket": request.s3_bucket or "",
        "prefix": job_prefix,
        "uploaded_at": utc_now(),
        "artifacts": artifacts,
    }
    body = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    put_bytes(
        manifest_url,
        body,
        verify_tls=request.s3_verify_tls,
        content_type="application/json",
        if_none_match=True,
    )
    logger.info("Uploaded %d artifacts through presigned URLs", len(artifacts))
    return manifest


def run(request: TranscriptionRequest) -> dict:
    """Run one transcription job on the cluster and upload its artifacts."""
    job_dir = Path(request.job_dir)
    run_dir = request.run_dir
    work_dir = request.work_dir
    if not request.job_id:
        raise ValueError("job_id is required")
    if not request.job_dir:
        raise ValueError("job_dir is required")
    if job_dir.name != request.job_id or job_dir.parent.name != "jobs":
        raise ValueError(
            "job_dir must use the <remote-root>/jobs/<job_id> layout"
        )
    if "_artifacts.json" not in request.output_s3_urls:
        raise ValueError(
            "job request is missing presigned output URLs; submit it with "
            "RayTranscriptionClient"
        )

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
        "input_path": request.input_path,
        "job_dir": request.job_dir,
        "config": request.public_config(),
    }
    write_json(job_dir / "job.json", job_record)

    try:
        logger.info("Preparing audio: %s", request.input_path)
        prepared = ray.get(
            prepare_audio.remote(
                request.input_path,
                str(work_dir),
                request.start,
                request.duration,
                input_url=request.input_s3_url,
                input_name=request.input_name,
                expected_sha256=request.input_sha256,
                verify_tls=request.s3_verify_tls,
            )
        )
        duration = float(prepared["duration"])
        canonical_path = str(prepared["canonical_path"])

        logger.info("Running diarization (duration %.1fs)", duration)
        diarization = ray.get(
            diarize.remote(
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
        )
        logger.info(
            "Diarization found %d speakers, coverage %.1f%%",
            len(diarization.get("speakers", [])),
            float(diarization.get("coverage", 0.0)) * 100,
        )

        logger.info("Building chunks")
        chunk_rows = ray.get(
            chunk_audio.remote(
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
        )
        logger.info("Built %d chunks", len(chunk_rows))

        results = _transcribe_chunks(chunk_rows, request)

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

        upload = upload_artifacts(request, run_dir)

        job_record.update(
            {
                "updated_at": utc_now(),
                "status": "succeeded",
                "artifacts": len(upload.get("artifacts", [])),
            }
        )
        write_json(job_dir / "job.json", job_record)

        if not request.keep_remote:
            logger.info("Removing cluster job directory %s", job_dir)
            shutil.rmtree(job_dir, ignore_errors=True)
        return upload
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


def cleanup(job_dir: str, remote_root: str) -> None:
    target = Path(job_dir).resolve()
    root = Path(remote_root).resolve()
    if (
        target == root
        or target.parent.name != "jobs"
        or not target.is_relative_to(root)
    ):
        raise ValueError(
            f"Refusing to delete {target}; expected <root>/jobs/<job_id> inside {root}"
        )
    shutil.rmtree(target, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="transcription-pipeline-job")
    parser.add_argument("--request-b64")
    parser.add_argument("--cleanup-dir")
    parser.add_argument("--remote-root", default="/data/transcription")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.cleanup_dir:
        cleanup(args.cleanup_dir, args.remote_root)
        return 0

    if not args.request_b64:
        parser.error("--request-b64 is required unless --cleanup-dir is used")

    request = TranscriptionRequest.from_dict(
        json.loads(base64.b64decode(args.request_b64).decode("utf-8"))
    )

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    try:
        run(request)
    except Exception:
        logger.exception("Transcription job failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
