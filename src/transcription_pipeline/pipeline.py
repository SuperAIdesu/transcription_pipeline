from __future__ import annotations

import logging
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path

from .artifacts import read_json, read_jsonl, utc_now, write_json, write_jsonl
from .assembly import assemble
from .audio import canonicalize, probe_duration, source_sha256
from .chunking import build_chunks
from .config import SCHEMA_VERSION, Settings, normalize_language, resolve_device
from .models import (
    Chunk,
    ChunkResult,
    DiarizationResult,
    Transcript,
)
from .writers import write_rttm, write_srt, write_txt, write_vtt

logger = logging.getLogger(__name__)


def _batches(items: Sequence[Chunk], size: int) -> Iterator[Sequence[Chunk]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]


class TranscriptionPipeline:
    def __init__(
        self,
        settings: Settings,
        *,
        diarizer=None,
        asr=None,
        aligner=None,
    ) -> None:
        self.settings = settings
        self._diarizer = diarizer
        self._asr = asr
        self._aligner = aligner
        self._device = resolve_device(settings.device)

    def run(self) -> Transcript:
        settings = self.settings
        if not settings.input_path.exists():
            raise FileNotFoundError(f"Input audio not found: {settings.input_path}")

        output_dir = settings.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "manifest.json"
        manifest = self._prepare_manifest(manifest_path)

        canonical_path = output_dir / "audio" / "16k_mono.wav"
        if settings.force or not canonical_path.exists():
            canonicalize(
                settings.input_path,
                canonical_path,
                start=settings.start,
                duration=settings.duration,
            )
        duration = probe_duration(canonical_path)
        manifest["source"] = {
            "path": str(settings.input_path),
            "sha256": source_sha256(settings.input_path),
            "duration": round(duration, 3),
            "clip_start": settings.start,
            "clip_duration": settings.duration,
        }
        self._save_manifest(manifest, manifest_path)

        diarization = self._run_diarization(output_dir, canonical_path, duration)
        manifest["stages"]["diarization"] = "done"
        self._save_manifest(manifest, manifest_path)

        chunks = self._run_chunking(output_dir, canonical_path, duration, diarization)
        manifest["stages"]["chunking"] = "done"
        self._save_manifest(manifest, manifest_path)

        asr_results = self._run_asr(output_dir, chunks)
        manifest["stages"]["asr"] = "done"
        self._save_manifest(manifest, manifest_path)

        aligned_results = self._run_alignment(output_dir, chunks, asr_results)
        manifest["stages"]["alignment"] = "done"
        self._save_manifest(manifest, manifest_path)

        utterances = assemble(
            chunks,
            aligned_results,
            utterance_gap_s=settings.utterance_gap_s,
            max_utterance_s=settings.max_utterance_s,
        )
        transcript = Transcript(
            schema_version=SCHEMA_VERSION,
            source=manifest["source"],
            config=settings.public_config(),
            speakers=diarization.speakers,
            utterances=tuple(utterances),
        )
        self._write_outputs(output_dir, transcript, utterances, diarization)
        manifest["stages"]["assembly"] = "done"
        self._save_manifest(manifest, manifest_path)
        logger.info("Wrote transcript with %d utterances", len(utterances))
        return transcript

    def _prepare_manifest(self, manifest_path: Path) -> dict:
        settings = self.settings
        output_dir = settings.output_dir
        fingerprint = settings.fingerprint()

        if settings.force:
            self._clean_outputs(output_dir)

        existing_manifest = None
        if manifest_path.exists():
            existing_manifest = read_json(manifest_path)

        if existing_manifest is not None and not settings.resume:
            raise RuntimeError(
                f"Output directory already contains a run: {output_dir}. "
                "Use --resume to continue it or --force to overwrite it."
            )

        if (
            existing_manifest is not None
            and settings.resume
            and existing_manifest.get("fingerprint") != fingerprint
        ):
            raise RuntimeError(
                "The existing run was created with different settings. "
                "Use --force or choose a new output directory."
            )

        if existing_manifest is None:
            if (
                output_dir.exists()
                and any(output_dir.iterdir())
                and not (settings.resume or settings.force)
            ):
                raise RuntimeError(
                    f"Output directory is not empty: {output_dir}. "
                    "Use --resume or --force."
                )
            return {
                "schema_version": SCHEMA_VERSION,
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "fingerprint": fingerprint,
                "config": settings.public_config(),
                "source": {},
                "stages": {
                    "diarization": "pending",
                    "chunking": "pending",
                    "asr": "pending",
                    "alignment": "pending",
                    "assembly": "pending",
                },
            }

        if existing_manifest.get("source") and settings.resume:
            new_hash = source_sha256(settings.input_path)
            if existing_manifest["source"].get("sha256") != new_hash:
                raise RuntimeError(
                    "The input file changed since the previous run. "
                    "Use --force or choose a new output directory."
                )

        if existing_manifest is not None and settings.resume:
            previous_hotwords = tuple(
                existing_manifest.get("config", {}).get("hotwords", [])
            )
            if previous_hotwords != settings.hotwords:
                logger.info("Hotwords changed; ASR and alignment will rerun")
                for name in (
                    "asr.jsonl",
                    "alignment.jsonl",
                    "transcript.json",
                    "transcript.txt",
                    "transcript.srt",
                    "transcript.vtt",
                ):
                    (output_dir / name).unlink(missing_ok=True)

        existing_manifest["config"] = settings.public_config()
        return existing_manifest

    def _save_manifest(self, manifest: dict, path: Path) -> None:
        manifest["updated_at"] = utc_now()
        write_json(path, manifest)

    def _clean_outputs(self, output_dir: Path) -> None:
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
            (output_dir / name).unlink(missing_ok=True)
        shutil.rmtree(output_dir / "chunks", ignore_errors=True)
        shutil.rmtree(output_dir / "audio", ignore_errors=True)

    def _run_diarization(
        self,
        output_dir: Path,
        canonical_path: Path,
        duration: float,
    ) -> DiarizationResult:
        path = output_dir / "diarization.json"
        if self.settings.resume and path.exists():
            logger.info("Reusing %s", path)
            result = DiarizationResult.from_dict(read_json(path))
        else:
            diarizer = self._diarizer
            if diarizer is None:
                from .stages.diarization import PyannoteDiarizer

                diarizer = PyannoteDiarizer(
                    self.settings.diarization_model,
                    self.settings.hf_token,
                    self._device,
                )
            try:
                result = diarizer.diarize(
                    canonical_path,
                    duration,
                    num_speakers=self.settings.num_speakers,
                    min_speakers=self.settings.min_speakers,
                    max_speakers=self.settings.max_speakers,
                    min_speech_s=self.settings.min_speech_s,
                    merge_speech_gap_s=self.settings.merge_speech_gap_s,
                )
            finally:
                diarizer.close()
                if self._diarizer is diarizer:
                    self._diarizer = None
            write_json(path, result.to_dict())
            write_rttm(
                output_dir / "diarization.rttm",
                uri=self.settings.input_path.stem,
                turns=result.turns,
            )

        if not result.speech_regions:
            raise RuntimeError(
                "Diarization produced no speech regions. Check the audio and model access."
            )
        logger.info("Speech coverage: %.1f%%", result.coverage * 100)
        return result

    def _run_chunking(
        self,
        output_dir: Path,
        canonical_path: Path,
        duration: float,
        diarization: DiarizationResult,
    ) -> list[Chunk]:
        path = output_dir / "chunks.jsonl"
        if self.settings.resume and path.exists():
            chunks = [
                Chunk.from_dict(row, base_dir=output_dir)
                for row in read_jsonl(path)
            ]
            if chunks and all(chunk.audio_path.exists() for chunk in chunks):
                logger.info("Reusing %d chunks", len(chunks))
                return chunks

        chunks_dir = (output_dir / "chunks").resolve()
        shutil.rmtree(chunks_dir, ignore_errors=True)
        for name in ("asr.jsonl", "alignment.jsonl"):
            (output_dir / name).unlink(missing_ok=True)
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunks = build_chunks(
            speech_regions=diarization.speech_regions,
            speaker_turns=diarization.exclusive_turns,
            audio_path=canonical_path,
            duration=duration,
            chunks_dir=chunks_dir,
            max_chunk_s=self.settings.max_chunk_s,
            min_chunk_s=self.settings.min_chunk_s,
            pad_s=self.settings.pad_s,
            merge_chunk_gap_s=self.settings.merge_chunk_gap_s,
        )
        if not chunks:
            raise RuntimeError("Chunking produced no chunks.")
        write_jsonl(path, [chunk.to_dict(relative_to=output_dir.resolve()) for chunk in chunks])
        logger.info("Wrote %d chunks", len(chunks))
        return chunks

    def _run_asr(self, output_dir: Path, chunks: Sequence[Chunk]) -> list[ChunkResult]:
        path = output_dir / "asr.jsonl"
        results = self._load_results(path) if self.settings.resume else {}
        pending = [
            chunk
            for chunk in chunks
            if chunk.id not in results or results[chunk.id].error
        ]
        if pending:
            asr = self._asr
            if asr is None:
                from .stages.asr import QwenASR

                asr = QwenASR(
                    self.settings.asr_model,
                    self._device,
                    self.settings.batch_size,
                    self.settings.max_new_tokens,
                )
            try:
                language = normalize_language(self.settings.language)
                context = self.settings.hotword_context()
                if context:
                    logger.info("ASR context: %s", context)
                total_batches = (len(pending) + self.settings.batch_size - 1) // self.settings.batch_size
                for index, batch in enumerate(
                    _batches(pending, self.settings.batch_size),
                    start=1,
                ):
                    logger.info("ASR batch %d/%d", index, total_batches)
                    batch_results = asr.transcribe(batch, language, context)
                    by_id = {result.chunk_id: result for result in batch_results}
                    for chunk in batch:
                        results[chunk.id] = by_id.get(
                            chunk.id,
                            ChunkResult(
                                chunk_id=chunk.id,
                                error="missing ASR result",
                            ),
                        )
                    self._write_results(path, chunks, results)
                    if self.settings.fail_fast:
                        failed = [results[chunk.id] for chunk in batch if results[chunk.id].error]
                        if failed:
                            raise RuntimeError(
                                f"ASR failed for {len(failed)} chunks; "
                                f"first error: {failed[0].error}"
                            )
            finally:
                asr.close()
                if self._asr is asr:
                    self._asr = None
        else:
            logger.info("Reusing ASR results for %d chunks", len(chunks))
        self._write_results(path, chunks, results)
        return [results[chunk.id] for chunk in chunks]

    def _run_alignment(
        self,
        output_dir: Path,
        chunks: Sequence[Chunk],
        results: Sequence[ChunkResult],
    ) -> list[ChunkResult]:
        path = output_dir / "alignment.jsonl"
        allowed = {}
        if self.settings.align:
            allowed = self._load_results(path) if self.settings.resume else {}

        by_id = {result.chunk_id: result for result in results}
        for chunk in chunks:
            current = by_id[chunk.id]
            if current.alignment == "word" and current.words:
                continue
            if current.error and not current.text:
                continue
            if not self.settings.align or not current.text:
                current.alignment = "segment" if current.text else "none"
                allowed[chunk.id] = current
                continue
            if chunk.id in allowed:
                stored = allowed[chunk.id]
                if stored.alignment == "word" or (
                    stored.alignment == "segment" and not stored.error
                ):
                    by_id[chunk.id] = stored
                    continue

        pending = (
            [
                chunk
                for chunk in chunks
                if by_id[chunk.id].text
                and by_id[chunk.id].alignment != "word"
                and not (by_id[chunk.id].error and not by_id[chunk.id].text)
            ]
            if self.settings.align
            else []
        )

        if pending:
            aligner = self._aligner
            if aligner is None:
                from .stages.alignment import QwenAligner

                aligner = QwenAligner(
                    self.settings.aligner_model,
                    self._device,
                )
            try:
                for index, chunk in enumerate(pending, start=1):
                    logger.info("Aligning chunk %d/%d", index, len(pending))
                    by_id[chunk.id] = aligner.align(chunk, by_id[chunk.id])
                    allowed[chunk.id] = by_id[chunk.id]
                    write_jsonl(
                        path,
                        [
                            allowed[item.id].to_dict()
                            for item in chunks
                            if item.id in allowed
                        ],
                    )
            finally:
                aligner.close()
                if self._aligner is aligner:
                    self._aligner = None
        else:
            logger.info("No alignment work pending")

        for chunk in chunks:
            allowed.setdefault(chunk.id, by_id[chunk.id])
        write_jsonl(path, [allowed[chunk.id].to_dict() for chunk in chunks])
        return [allowed[chunk.id] for chunk in chunks]

    def _load_results(self, path: Path) -> dict[str, ChunkResult]:
        if not path.exists():
            return {}
        return {
            row["chunk_id"]: ChunkResult.from_dict(row)
            for row in read_jsonl(path)
        }

    def _write_results(
        self,
        path: Path,
        chunks: Sequence[Chunk],
        results: dict[str, ChunkResult],
    ) -> None:
        write_jsonl(
            path,
            [results[chunk.id].to_dict() for chunk in chunks if chunk.id in results],
        )

    def _write_outputs(
        self,
        output_dir: Path,
        transcript: Transcript,
        utterances,
        diarization: DiarizationResult,
    ) -> None:
        formats = set(self.settings.formats)
        if "json" in formats:
            write_json(output_dir / "transcript.json", transcript.to_dict())
        if "txt" in formats:
            write_txt(output_dir / "transcript.txt", utterances)
        if "srt" in formats:
            write_srt(output_dir / "transcript.srt", utterances)
        if "vtt" in formats:
            write_vtt(output_dir / "transcript.vtt", utterances)
        if "rttm" in formats:
            write_rttm(
                output_dir / "diarization.rttm",
                uri=self.settings.input_path.stem,
                turns=diarization.turns,
            )
