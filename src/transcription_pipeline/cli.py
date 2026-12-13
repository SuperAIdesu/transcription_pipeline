from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

from .client import RayTranscriptionClient
from .config import BACKENDS, OUTPUT_FORMATS, TranscriptionRequest
from .hotwords import parse_hotwords
from .local_client import LocalTranscriptionClient

logger = logging.getLogger(__name__)

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _formats(value: str) -> tuple[str, ...]:
    parts = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    invalid = [part for part in parts if part not in OUTPUT_FORMATS]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Unsupported format(s): {', '.join(invalid)}. "
            f"Choose from {', '.join(OUTPUT_FORMATS)}"
        )
    if not parts:
        raise argparse.ArgumentTypeError("At least one output format is required")
    return parts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcription-pipeline",
        description=(
            "Submit speaker-aware transcription jobs to a remote Ray cluster "
            "(backend=remote) or run them in-process on the local GPU "
            "(backend=local)."
        ),
    )
    parser.add_argument(
        "audio",
        type=str,
        help="Local audio file or cluster-side path under the shared FS",
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default=os.getenv("TRANSCRIPTION_BACKEND", "remote"),
        help=(
            "Execution backend: 'remote' runs on the Ray cluster, 'local' runs "
            "in-process on this machine (no Ray, no S3) "
            "(default: TRANSCRIPTION_BACKEND or remote)"
        ),
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Local directory for downloaded outputs (default: runs/<audio-stem>)",
    )
    parser.add_argument(
        "--ray-address",
        default=None,
        help=(
            "Ray dashboard address, remote backend only "
            "(default: TRANSCRIPTION_RAY_ADDRESS or localhost:8265)"
        ),
    )
    parser.add_argument(
        "--remote-root",
        default=None,
        help=(
            "Cluster scratch root, remote backend only "
            "(default: TRANSCRIPTION_REMOTE_ROOT or /data/transcription)"
        ),
    )
    parser.add_argument("--start", type=float, help="Start offset in seconds")
    parser.add_argument("--duration", type=float, help="Clip duration in seconds")
    parser.add_argument("--language", help="Force ASR language, e.g. English or en")
    parser.add_argument(
        "--hotwords",
        action="append",
        default=[],
        help="Comma-separated hotwords; repeatable",
    )
    parser.add_argument("--num-speakers", type=int)
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument(
        "--diarization-model",
        default="pyannote/speaker-diarization-community-1",
    )
    parser.add_argument("--asr-model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--aligner-model", default="Qwen/Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--max-chunk-s", type=float, default=30.0)
    parser.add_argument("--min-speech-s", type=float, default=0.2)
    parser.add_argument("--merge-speech-gap-s", type=float, default=0.25)
    parser.add_argument("--min-turn-s", type=float, default=0.4)
    parser.add_argument("--min-chunk-s", type=float, default=0.8)
    parser.add_argument("--pad-s", type=float, default=0.15)
    parser.add_argument("--merge-chunk-gap-s", type=float, default=0.8)
    parser.add_argument("--utterance-gap-s", type=float, default=0.8)
    parser.add_argument("--max-utterance-s", type=float, default=60.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--max-gpu-workers", type=int, default=4)
    parser.add_argument("--no-align", action="store_false", dest="align")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--formats", type=_formats, default=OUTPUT_FORMATS)
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Submit and print the job ID (remote backend only)",
    )
    parser.add_argument("--keep-remote", action="store_true", help="Do not delete /data job files")
    parser.add_argument("--keep-s3", action="store_true", help="Do not delete S3 artifacts")
    parser.add_argument(
        "--keep-failed",
        action="store_true",
        help="Keep remote/S3 files when a job fails",
    )
    parser.add_argument(
        "--code-dir",
        type=Path,
        help=(
            "Local package directory to ship via Ray runtime_env (e.g. src); "
            "remote backend only"
        ),
    )
    parser.add_argument(
        "--venv-python",
        default=None,
        help=(
            "Shared /data venv Python used by the driver and Ray workers; "
            "remote backend only (default: TRANSCRIPTION_VENV_PYTHON)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="Job timeout in seconds (remote backend only)",
    )
    parser.add_argument("--force", action="store_true", help="Replace the local output directory")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--log-level", choices=LOG_LEVELS, default="INFO")
    parser.add_argument("--version", action="version", version="transcription-pipeline 0.1.0")
    parser.set_defaults(align=True)
    return parser


def _local_output(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir.expanduser()
    return Path("runs") / Path(args.audio).stem


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.start is not None and args.start < 0:
        parser.error("--start must be >= 0")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be > 0")
    if args.backend == "local" and args.no_wait:
        parser.error(
            "--no-wait is not supported with --backend local; "
            "local runs execute synchronously"
        )

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.backend == "local":
        unused = [
            flag
            for flag, value in (
                ("--ray-address", args.ray_address),
                ("--remote-root", args.remote_root),
                ("--venv-python", args.venv_python),
                ("--code-dir", args.code_dir),
            )
            if value is not None
        ]
        if unused:
            logger.warning(
                "%s ignored with --backend local (no Ray, no S3)",
                ", ".join(unused),
            )

    ray_address = args.ray_address or os.getenv(
        "TRANSCRIPTION_RAY_ADDRESS", "http://localhost:8265"
    )
    remote_root = args.remote_root or os.getenv(
        "TRANSCRIPTION_REMOTE_ROOT", "/data/transcription"
    )
    venv_python = (
        args.venv_python
        if args.venv_python is not None
        else os.getenv("TRANSCRIPTION_VENV_PYTHON")
    )

    try:
        request = TranscriptionRequest(
            input_path=str(Path(args.audio).expanduser()),
            backend=args.backend,
            start=args.start,
            duration=args.duration,
            diarization_model=args.diarization_model,
            asr_model=args.asr_model,
            aligner_model=args.aligner_model,
            language=args.language,
            num_speakers=args.num_speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            max_chunk_s=args.max_chunk_s,
            min_speech_s=args.min_speech_s,
            merge_speech_gap_s=args.merge_speech_gap_s,
            min_turn_s=args.min_turn_s,
            min_chunk_s=args.min_chunk_s,
            pad_s=args.pad_s,
            merge_chunk_gap_s=args.merge_chunk_gap_s,
            utterance_gap_s=args.utterance_gap_s,
            max_utterance_s=args.max_utterance_s,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_gpu_workers=args.max_gpu_workers,
            hotwords=parse_hotwords(args.hotwords),
            align=args.align,
            fail_fast=args.fail_fast,
            formats=args.formats,
            keep_remote=args.keep_remote,
        )
    except ValueError as error:
        parser.error(str(error))

    output_dir = _local_output(args)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.force:
            parser.error(
                f"Local output directory is not empty: {output_dir}. "
                "Use --force to replace it."
            )
        shutil.rmtree(output_dir)

    try:
        if args.backend == "local":
            client = LocalTranscriptionClient()
        else:
            client = RayTranscriptionClient(
                ray_address,
                remote_root=remote_root,
                code_dir=args.code_dir,
                venv_python=venv_python,
            )
        handle = client.submit(request)

        if args.no_wait:
            payload = {
                "job_id": handle.job_id,
                "remote_job_dir": handle.remote_job_dir,
                "output_dir": str(output_dir),
            }
            print(json.dumps(payload) if args.json else handle.job_id)
            return 0

        if args.backend == "local":
            status_value = handle.status_value()
            succeeded = status_value == "SUCCEEDED"
        else:
            from ray.job_submission import JobStatus

            status = handle.wait(timeout=args.timeout)
            status_value = status.value
            succeeded = status == JobStatus.SUCCEEDED

        if not succeeded:
            try:
                logs = handle.logs()
            except Exception:  # noqa: BLE001
                logs = "<job logs unavailable>"
            logger.error("Job %s ended with %s", handle.job_id, status_value)
            print(logs, file=sys.stderr)
            if not args.keep_failed:
                try:
                    handle.cleanup(
                        delete_s3=not args.keep_s3,
                        delete_remote=not args.keep_remote,
                    )
                except Exception:
                    logger.exception("Cleanup after failure also failed")
            return 1

        handle.fetch(output_dir)
        handle.cleanup(
            delete_s3=not args.keep_s3,
            delete_remote=not args.keep_remote,
        )
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as error:
        logger.exception("Transcription failed")
        if args.json:
            print(json.dumps({"error": str(error)}))
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "job_id": handle.job_id,
                    "output_dir": str(output_dir),
                    "status": "succeeded",
                }
            )
        )
    else:
        print(output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
