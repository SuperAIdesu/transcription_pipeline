from __future__ import annotations

import gc
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..models import Chunk, ChunkResult, Word

if TYPE_CHECKING:
    from ..asr import ASRBackend

    # Structural assertion: QwenVLLMTranscribeAligner satisfies ASRBackend.
    _asr_backend_type: type[ASRBackend]

logger = logging.getLogger(__name__)


def _timestamp_words(chunk: Chunk, output) -> tuple[Word, ...]:
    items = getattr(output, "time_stamps", None) or ()
    words: list[Word] = []
    for item in items:
        start = max(chunk.start, chunk.start + float(item.start_time))
        end = min(chunk.end, chunk.start + float(item.end_time))
        if end <= start:
            continue
        words.append(
            Word(
                text=str(item.text),
                start=round(start, 3),
                end=round(end, 3),
            )
        )
    return tuple(words)


_native_qwen3_asr_registered = False


def _use_native_qwen3_asr() -> None:
    """Let the fork's native Qwen3-ASR model serve the ASR architecture.

    qwen-asr 0.0.6 registers its own vLLM plugin classes on import, but they
    target the official vLLM 0.14 processor API; the vllm-pascal fork is
    based on a newer vLLM whose multimodal API moved
    BaseMultiModalProcessor._get_data_parser to
    BaseProcessingInfo.build_data_parser (v0.16), so the plugin's processor
    is rejected with a ValueError during engine init. The fork ships the
    same model natively in vllm.model_executor.models.qwen3_asr and it is
    the implementation validated on Pascal, so re-register it using the
    same public ModelRegistry.register_model API that qwen-asr uses.

    Official vLLM (CUDA or ROCm) registers Qwen3ASRForConditionalGeneration
    natively, so when the fork-only module is absent this is a no-op.

    Must run before the first vLLM engine resolves the architecture:
    vLLM caches the architecture lookup per model config.
    """
    global _native_qwen3_asr_registered
    if _native_qwen3_asr_registered:
        return
    try:
        from vllm.model_executor.models.qwen3_asr import (
            Qwen3ASRForConditionalGeneration,
        )
    except ImportError:
        logger.debug(
            "fork module not available; assuming official vLLM native "
            "Qwen3-ASR registration"
        )
        return
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Qwen3ASRForConditionalGeneration", Qwen3ASRForConditionalGeneration
    )
    _native_qwen3_asr_registered = True


class QwenVLLMTranscribeAligner:
    """Combined Qwen3-ASR + forced-aligner backend using vLLM.

    One instance occupies one GPU. Load it once per Ray actor and reuse it for
    every batch handled by that actor.
    """

    def __init__(
        self,
        model_id: str,
        aligner_model_id: str,
        *,
        batch_size: int,
        max_new_tokens: int,
        align: bool,
        gpu_memory_utilization: float,
    ) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        from ..asr import detect_platform

        _use_native_qwen3_asr()
        self._torch = torch
        self._align = align
        self._device = "cuda:0"
        platform = detect_platform()

        if platform == "rocm":
            # Strix Halo (gfx1151) needs a leaner kernel/attention stack than
            # the CUDA fleet: AITER only ships kernels for gfx942/gfx950, and
            # gfx1151 has no flash-attention support. setdefault keeps these
            # overridable for users who know their hardware.
            os.environ.setdefault("VLLM_ROCM_USE_AITER", "0")
            os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")

        kwargs = {
            "model": model_id,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_inference_batch_size": max(1, batch_size),
            "max_new_tokens": max_new_tokens,
            # vllm-pascal P40-validated engine settings. The same constraints
            # apply on ROCm/Strix Halo: enforce_eager is required because the
            # APU has no CUDA-graph support, and the memory caps fit its
            # unified-memory budget. enforce_eager is also required on the
            # fork: its compat shim skips registering the
            # flashinfer_rotary_embedding custom op on torch 2.10, but the
            # compilation passes import it unconditionally, which kills
            # EngineCore during model load unless compilation is disabled.
            "enforce_eager": True,
            "async_scheduling": False,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
            "max_num_seqs": 1,
            # The model config advertises max_seq_len=65536; with chunked
            # prefill disabled the engine then profiles a full-length
            # forward (~10 GiB peak) and demands KV for one max-length
            # request (7 GiB). The fleet's smallest cards are 11 GB
            # (GTX 1080 Ti), so cap the context at the fork's validated
            # 4096: pipeline chunks are <= 30 s of audio (~750 tokens)
            # plus <= max_new_tokens, i.e. <= ~2k tokens worst case.
            "max_model_len": 4096,
            # The engine profiles the encoder cache with the largest batch
            # of audio items the per-prompt limit allows (168 x 30 s at the
            # model's default unlimited audio limit). That profiling pass
            # alone peaks around 10 GiB and leaves a negative KV-cache
            # budget on 24 GB P40s. The pipeline always sends exactly one
            # audio per prompt (qwen-asr emits one waveform per request),
            # so a per-prompt limit of 1 is exact and collapses the
            # profiling batch to a single item.
            "limit_mm_per_prompt": {"audio": 1},
        }
        if align:
            dtype = (
                torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            kwargs["forced_aligner"] = aligner_model_id
            kwargs["forced_aligner_kwargs"] = {
                "dtype": dtype,
                "device_map": "cuda:0",
            }

        logger.info(
            "Loading combined Qwen3-ASR backend %s%s on cuda:0 (platform=%s)",
            model_id,
            " with forced aligner" if align else "",
            platform,
        )
        self._model = Qwen3ASRModel.LLM(**kwargs)

    def transcribe(
        self,
        chunks: Sequence[Chunk],
        language: str | None,
        context: str = "",
    ) -> list[ChunkResult]:
        if not chunks:
            return []

        languages = [language] * len(chunks) if language else None
        try:
            outputs = self._model.transcribe(
                audio=[str(chunk.audio_path) for chunk in chunks],
                language=languages,
                context=context,
                return_time_stamps=self._align,
            )
            return [
                self._to_result(chunk, output)
                for chunk, output in zip(chunks, outputs)
            ]
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "Batch ASR/alignment failed, retrying chunks individually: %s",
                error,
            )
            return [
                self._transcribe_one(
                    chunk,
                    language,
                    context,
                    fallback_error=error,
                )
                for chunk in chunks
            ]

    def _transcribe_one(
        self,
        chunk: Chunk,
        language: str | None,
        context: str,
        fallback_error: Exception | None = None,
    ) -> ChunkResult:
        try:
            output = self._model.transcribe(
                audio=[str(chunk.audio_path)],
                language=[language] if language else None,
                context=context,
                return_time_stamps=self._align,
            )[0]
            return self._to_result(chunk, output)
        except Exception as error:  # noqa: BLE001
            if self._align:
                try:
                    output = self._model.transcribe(
                        audio=[str(chunk.audio_path)],
                        language=[language] if language else None,
                        context=context,
                        return_time_stamps=False,
                    )[0]
                    result = self._to_result(chunk, output)
                    return replace(
                        result,
                        alignment="segment" if result.text else "none",
                        error=f"alignment: {error}"[:500],
                    )
                except Exception as second_error:  # noqa: BLE001
                    error = second_error

            cause = fallback_error or error
            logger.error("ASR/alignment failed for %s: %s", chunk.id, cause)
            return ChunkResult(
                chunk_id=chunk.id,
                alignment="none",
                error=str(cause)[:500],
            )

    @staticmethod
    def _to_result(chunk: Chunk, output) -> ChunkResult:
        text = (getattr(output, "text", "") or "").strip()
        language = getattr(output, "language", "") or ""
        words = _timestamp_words(chunk, output)
        if words:
            alignment = "word"
        elif text:
            alignment = "segment"
        else:
            alignment = "none"
        return ChunkResult(
            chunk_id=chunk.id,
            language=language,
            text=text,
            words=words,
            alignment=alignment,
        )

    def close(self) -> None:
        self._model = None
        gc.collect()
        try:
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


class ASRAlignerActor:
    """Ray Data callable class for one GPU worker.

    Ray constructs this class once per actor, so the vLLM engine and the forced
    aligner stay loaded across batches.
    """

    def __init__(
        self,
        *,
        asr_model: str,
        aligner_model: str,
        language: str | None,
        context: str,
        batch_size: int,
        max_new_tokens: int,
        align: bool,
        gpu_memory_utilization: float,
    ) -> None:
        self._backend = QwenVLLMTranscribeAligner(
            asr_model,
            aligner_model,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            align=align,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self._language = language
        self._context = context

    def __call__(self, batch):
        records = batch.to_dict("records")
        chunks = [
            Chunk(
                id=str(row["chunk_id"]),
                start=float(row["start"]),
                end=float(row["end"]),
                speaker=str(row["speaker"]),
                audio_path=Path(str(row["audio_path"])),
            )
            for row in records
        ]
        results = self._backend.transcribe(
            chunks,
            self._language,
            self._context,
        )
        rows = []
        for result in results:
            rows.append(
                {
                    "chunk_id": result.chunk_id,
                    "language": result.language,
                    "text": result.text,
                    "words_json": json.dumps(
                        [word.to_dict() for word in result.words],
                        ensure_ascii=False,
                    ),
                    "alignment": result.alignment,
                    "error": result.error or "",
                }
            )
        import pandas as pd

        return pd.DataFrame(rows)

    def close(self) -> None:
        self._backend.close()
