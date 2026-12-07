from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Settings, load_hf_token
from .hotwords import parse_hotwords

logger = logging.getLogger(__name__)

FORMATS = ("json", "txt", "srt", "vtt", "rttm")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _formats(value: str) -> tuple[str, ...]:
    parts = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    invalid = [part for part in parts if part not in FORMATS]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Unsupported format(s): {', '.join(invalid)}. Choose from {', '.join(FORMATS)}"
        )
    if not parts:
        raise argparse.ArgumentTypeError("At least one output format is required")
    return parts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcription-pipeline",
        description="Speaker-aware transcription with pyannote and Qwen.",
    )
    parser.add_argument("audio", type=Path, help="Input audio file")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Run directory (default: runs/<audio-stem>)",
    )
    parser.add_argument("--start", type=float, help="Start offset in seconds")
    parser.add_argument("--duration", type=float, help="Clip duration in seconds")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--hf-token", help="Hugging Face token (default: HF_TOKEN or .env)")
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
    parser.add_argument("--min-chunk-s", type=float, default=0.3)
    parser.add_argument("--pad-s", type=float, default=0.15)
    parser.add_argument("--merge-chunk-gap-s", type=float, default=0.25)
    parser.add_argument("--utterance-gap-s", type=float, default=0.8)
    parser.add_argument("--max-utterance-s", type=float, default=60.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--no-align", action="store_false", dest="align")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--formats", type=_formats, default=FORMATS)
    parser.add_argument("--log-level", choices=LOG_LEVELS, default="INFO")
    parser.add_argument("--version", action="version", version="transcription-pipeline 0.1.0")
    parser.set_defaults(align=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.start is not None and args.start < 0:
        parser.error("--start must be >= 0")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be > 0")
    if args.device not in {"auto", "cpu", "cuda"} and not args.device.startswith("cuda:"):
        parser.error("--device must be auto, cpu, cuda, or cuda:N")

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    input_path = args.audio.expanduser().resolve()
    if not input_path.exists():
        parser.error(f"Input audio not found: {input_path}")

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path("runs") / input_path.stem
    output_dir = output_dir.expanduser()
    hotwords = parse_hotwords(args.hotwords)

    try:
        settings = Settings(
            input_path=input_path,
            output_dir=output_dir,
            start=args.start,
            duration=args.duration,
            device=args.device,
            hf_token=load_hf_token(args.hf_token),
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
            min_chunk_s=args.min_chunk_s,
            pad_s=args.pad_s,
            merge_chunk_gap_s=args.merge_chunk_gap_s,
            utterance_gap_s=args.utterance_gap_s,
            max_utterance_s=args.max_utterance_s,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            hotwords=hotwords,
            align=args.align,
            resume=args.resume,
            force=args.force,
            fail_fast=args.fail_fast,
            log_level=args.log_level,
            formats=args.formats,
        )
    except ValueError as error:
        parser.error(str(error))

    from .pipeline import TranscriptionPipeline

    try:
        TranscriptionPipeline(settings).run()
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception:
        logger.exception("Transcription failed")
        return 1

    print(output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
