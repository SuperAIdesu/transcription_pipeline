from __future__ import annotations

import gc
import logging
from dataclasses import replace

from ..models import Chunk, ChunkResult, Word

logger = logging.getLogger(__name__)

SUPPORTED_ALIGNMENT_LANGUAGES = frozenset(
    {
        "Chinese",
        "English",
        "Cantonese",
        "French",
        "German",
        "Italian",
        "Japanese",
        "Korean",
        "Portuguese",
        "Russian",
        "Spanish",
    }
)


def primary_alignment_language(language: str) -> str | None:
    for candidate in language.split(","):
        value = candidate.strip()
        if value in SUPPORTED_ALIGNMENT_LANGUAGES:
            return value
    return None


class QwenAligner:
    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from qwen_asr import Qwen3ForcedAligner

        self._torch = torch
        self._device = device
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        logger.info("Loading alignment model %s on %s", model_id, device)
        self._model = Qwen3ForcedAligner.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device,
        )

    def align(self, chunk: Chunk, result: ChunkResult) -> ChunkResult:
        if not result.text.strip():
            return replace(result, alignment="none")

        language = primary_alignment_language(result.language)
        if language is None:
            return replace(result, alignment="segment")

        try:
            aligned = self._model.align(
                audio=str(chunk.audio_path),
                text=result.text,
                language=language,
            )
            items = aligned[0] if aligned else None
            words: list[Word] = []
            if items is not None:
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
            if not words:
                return replace(result, alignment="segment")
            return replace(result, words=tuple(words), alignment="word")
        except Exception as error:  # noqa: BLE001
            logger.warning("Alignment failed for %s: %s", chunk.id, error)
            return replace(
                result,
                alignment="segment",
                error=f"alignment: {error}"[:500],
            )

    def close(self) -> None:
        self._model = None
        gc.collect()
        if self._device.startswith("cuda"):
            self._torch.cuda.empty_cache()
