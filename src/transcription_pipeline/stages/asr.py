from __future__ import annotations

import gc
import logging
from collections.abc import Sequence

from ..models import Chunk, ChunkResult

logger = logging.getLogger(__name__)


class QwenASR:
    def __init__(
        self,
        model_id: str,
        device: str,
        batch_size: int,
        max_new_tokens: int,
    ) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        self._torch = torch
        self._device = device
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        inference_batch_size = min(batch_size, 2) if not device.startswith("cuda") else batch_size
        logger.info("Loading ASR model %s on %s", model_id, device)
        logger.info("ASR inference batch size: %d", inference_batch_size)
        self._model = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device,
            max_inference_batch_size=inference_batch_size,
            max_new_tokens=max_new_tokens,
        )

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
            )
        except Exception as error:  # noqa: BLE001
            logger.warning("Batch ASR failed, retrying chunks individually: %s", error)
            return [
                self._transcribe_one(chunk, language, context, fallback_error=error)
                for chunk in chunks
            ]

        results: list[ChunkResult] = []
        for chunk, output in zip(chunks, outputs):
            text = (output.text or "").strip()
            results.append(
                ChunkResult(
                    chunk_id=chunk.id,
                    language=output.language or "",
                    text=text,
                    alignment="segment" if text else "none",
                )
            )
        return results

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
            )[0]
            text = (output.text or "").strip()
            return ChunkResult(
                chunk_id=chunk.id,
                language=output.language or "",
                text=text,
                alignment="segment" if text else "none",
            )
        except Exception as error:  # noqa: BLE001
            logger.error("ASR failed for %s: %s", chunk.id, error)
            cause = fallback_error or error
            return ChunkResult(
                chunk_id=chunk.id,
                alignment="none",
                error=str(cause)[:500],
            )

    def close(self) -> None:
        self._model = None
        gc.collect()
        if self._device.startswith("cuda"):
            self._torch.cuda.empty_cache()
