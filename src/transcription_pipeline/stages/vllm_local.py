"""Local in-process Qwen3-ASR backend driving vLLM directly.

This backend replicates the prompting and output-parsing protocol of the
``qwen-asr`` package without importing it. ``qwen-asr`` 0.0.6 pins
``transformers==4.57.6``, which is incompatible with the ``transformers>=5.16``
required by vLLM 0.35, so it cannot be installed alongside the local stack.
The official vLLM registers Qwen3-ASR natively (day-0 support), so we drive
``vllm.LLM`` ourselves and mirror qwen-asr's wire format exactly.

Word-level alignment is **not** available on this backend (v1): qwen-asr's
forced aligner cannot be co-installed with the local vLLM stack. Results are
therefore segment-level (``alignment="segment"``, ``words=()``). The factory
warns when alignment was requested.

Output parsing and the repetition heuristics are ported from qwen-asr 0.0.6
(``qwen_asr/inference/utils.py``), Copyright 2026 The Alibaba Qwen team,
licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import gc
import importlib.machinery
import logging
import os
import sys
import types
from collections.abc import Sequence
from typing import Any

from ..config import normalize_language
from ..models import Chunk, ChunkResult

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000
_ASR_TEXT_TAG = "<asr_text>"
_LANG_PREFIX = "language "
_REPEAT_THRESHOLD = 20

_TORCHCODEC_SUBMODULES = (
    "torchcodec.decoders",
    "torchcodec.encoders",
    "torchcodec.samplers",
    "torchcodec.transforms",
)


def _neutralize_broken_torchcodec() -> None:
    """Make a CUDA-built torchcodec importable-but-inert for vLLM's probe.

    The PyPI ``torchcodec`` wheel is a CUDA build; under ROCm, importing it
    raises ``OSError`` when the shared libraries cannot be loaded. vLLM's
    ``check_torchcodec_available()`` only catches ``RuntimeError``, so that
    ``OSError`` escapes and aborts ``from vllm import LLM``. The pipeline drives
    ASR exclusively with in-memory 16 kHz waveform arrays via
    ``multi_modal_data`` (never file paths or URLs), so torchcodec is never
    actually used. Installing stub modules whose ``__spec__`` is valid makes
    vLLM's availability check see an importable-but-inert module and stop
    probing. Any accidental real use would fail loudly (``AttributeError``).
    """
    if "torchcodec" in sys.modules:
        return
    try:
        import torchcodec  # noqa: F401
    except OSError:
        pass
    except ImportError:
        # torchcodec is simply absent; nothing to neutralize.
        return
    else:
        return

    for name in ("torchcodec", *_TORCHCODEC_SUBMODULES):
        module = types.ModuleType(name)
        # A plain ModuleType without __spec__ makes vLLM's find_spec-based
        # module check emit a noisy ValueError; give every stub a real spec.
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        sys.modules[name] = module


def _fix_char_repeats(text: str, threshold: int) -> str:
    """Collapse runs of one character longer than ``threshold`` to a single one."""
    result: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        count = 1
        while i + count < n and text[i + count] == text[i]:
            count += 1
        if count > threshold:
            result.append(text[i])
        else:
            result.append(text[i : i + count])
        i += count
    return "".join(result)


def _fix_pattern_repeats(text: str, threshold: int, max_len: int = 20) -> str:
    """Collapse a repeated substring pattern of ``threshold``+ repetitions.

    Ported from qwen-asr's ``fix_pattern_repeats``; a single copy of the
    repeated pattern is kept.
    """
    n = len(text)
    min_repeat_chars = threshold * 2
    if n < min_repeat_chars:
        return text

    result: list[str] = []
    i = 0
    found = False
    while i <= n - min_repeat_chars:
        found = False
        for k in range(1, max_len + 1):
            if i + k * threshold > n:
                break
            pattern = text[i : i + k]
            valid = True
            for rep in range(1, threshold):
                start_idx = i + rep * k
                if text[start_idx : start_idx + k] != pattern:
                    valid = False
                    break
            if valid:
                end_index = i + threshold * k
                while end_index + k <= n and text[end_index : end_index + k] == pattern:
                    end_index += k
                result.append(pattern)
                result.append(_fix_pattern_repeats(text[end_index:], threshold, max_len))
                i = n
                found = True
                break
        if found:
            break
        result.append(text[i])
        i += 1

    if not found:
        result.append(text[i:])
    return "".join(result)


def detect_and_fix_repetitions(text: str, threshold: int = _REPEAT_THRESHOLD) -> str:
    """Remove degenerate repetition loops from a raw model output."""
    text = _fix_char_repeats(text, threshold)
    return _fix_pattern_repeats(text, threshold)


def parse_asr_output(
    raw: str | None,
    user_language: str | None = None,
) -> tuple[str, str]:
    """Parse a raw Qwen3-ASR string into ``(language, text)``.

    Mirrors ``qwen_asr.inference.utils.parse_asr_output``:

    * With a ``<asr_text>`` tag, the metadata before the tag carries the
      detected language (``"language Japanese"`` etc.).
    * Without a tag, the whole string is text and the language is unknown.
    * ``"language None<asr_text>"`` marks empty audio.
    * When ``user_language`` is given the output is treated as plain text and
      the forced language is returned verbatim.
    """
    if raw is None:
        return "", ""
    text = str(raw).strip()
    if not text:
        return "", ""

    text = detect_and_fix_repetitions(text)

    if user_language:
        return user_language, text

    if _ASR_TEXT_TAG not in text:
        return "", text.strip()

    meta_part, text_part = text.split(_ASR_TEXT_TAG, 1)
    meta_lower = meta_part.lower()

    if "language none" in meta_lower:
        stripped = text_part.strip()
        if not stripped:
            return "", ""
        return "", stripped

    language = ""
    for line in meta_part.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith(_LANG_PREFIX):
            value = line[len(_LANG_PREFIX) :].strip()
            if value:
                language = normalize_language(value) or ""
            break

    return language, text_part.strip()


def _load_audio(path: Any) -> Any:
    """Load a mono 16 kHz float32 waveform with librosa."""
    import librosa

    waveform, _ = librosa.load(str(path), sr=_SAMPLE_RATE, mono=True)
    return waveform


class QwenVLLMLocalBackend:
    """Qwen3-ASR backend running in-process on the local accelerator via vLLM.

    One instance owns one vLLM engine; construct it once and reuse it for every
    batch. Implements the :class:`transcription_pipeline.asr.ASRBackend`
    contract structurally (``transcribe`` + ``close``).
    """

    def __init__(
        self,
        model_id: str,
        *,
        batch_size: int,
        max_new_tokens: int,
        gpu_memory_utilization: float,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        from ..asr import detect_platform

        _neutralize_broken_torchcodec()
        from vllm import LLM, SamplingParams

        platform = detect_platform()

        # detect_platform() has already initialized torch.cuda. vLLM forks its
        # EngineCore by default, and a forked child cannot re-initialize CUDA
        # ("Cannot re-initialize CUDA in forked subprocess"), which kills engine
        # construction. Use the spawn start method, mirroring the remote path
        # (client.py sets the same variable for cluster workers). setdefault
        # keeps an explicit user choice.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        if platform == "rocm":
            # Strix Halo (gfx1151) needs a leaner kernel/attention stack than
            # the CUDA fleet: AITER only ships kernels for gfx942/gfx950, and
            # gfx1151 has no flash-attention support. setdefault keeps these
            # overridable for users who know their hardware.
            os.environ.setdefault("VLLM_ROCM_USE_AITER", "0")
            os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")

        self._torch = torch
        self._batch_size = max(1, batch_size)
        self._max_new_tokens = max_new_tokens
        self._sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
        )
        # The Qwen3-ASR chat template lives on the processor, not the tokenizer
        # (tokenizer.chat_template is unset for these repos).
        self._processor = AutoProcessor.from_pretrained(model_id)

        logger.info(
            "Loading local Qwen3-ASR backend %s (platform=%s)",
            model_id,
            platform,
        )
        self._llm = LLM(
            model=model_id,
            gpu_memory_utilization=gpu_memory_utilization,
            # enforce_eager is required because the APU has no CUDA-graph
            # support; the memory caps fit its unified-memory budget.
            enforce_eager=True,
            max_num_seqs=1,
            # The model config advertises a 65536-token context; cap it at the
            # validated 4096 (chunks are <= 30 s of audio plus <= max_new_tokens).
            max_model_len=4096,
            # One waveform per prompt, so collapse the encoder-cache profiling
            # batch to a single item.
            limit_mm_per_prompt={"audio": 1},
            async_scheduling=False,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
        )

    def _build_text_prompt(
        self,
        context: str,
        force_language: str | None,
    ) -> str:
        """Build the chat-template prompt for one request.

        If ``force_language`` is set, ``language X<asr_text>`` is appended after
        the generation prompt to request text-only output for that language.
        """
        messages = [
            {"role": "system", "content": context or ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        base = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        if force_language:
            base = base + f"language {force_language}{_ASR_TEXT_TAG}"
        return base

    def _generate_batch(self, items: list[tuple[Any, str]]) -> list[Any]:
        """Generate raw text for a batch, retrying items individually on error.

        Returns one entry per item: the raw decoded string, or the exception
        raised while generating that item.
        """
        inputs = [
            {"prompt": prompt, "multi_modal_data": {"audio": [wav]}}
            for wav, prompt in items
        ]
        try:
            outputs = self._llm.generate(
                inputs,
                sampling_params=self._sampling_params,
                use_tqdm=False,
            )
            return [output.outputs[0].text for output in outputs]
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "Batch ASR failed, retrying chunks individually: %s",
                error,
            )

        raws: list[Any] = []
        for wav, prompt in items:
            try:
                outputs = self._llm.generate(
                    [{"prompt": prompt, "multi_modal_data": {"audio": [wav]}}],
                    sampling_params=self._sampling_params,
                    use_tqdm=False,
                )
                raws.append(outputs[0].outputs[0].text)
            except Exception as item_error:  # noqa: BLE001
                raws.append(item_error)
        return raws

    def transcribe(
        self,
        chunks: Sequence[Chunk],
        language: str | None,
        context: str = "",
    ) -> list[ChunkResult]:
        if not chunks:
            return []

        force_language = normalize_language(language)
        results: list[ChunkResult | None] = [None] * len(chunks)
        pending: list[tuple[int, Chunk, Any, str]] = []

        for index, chunk in enumerate(chunks):
            try:
                waveform = _load_audio(chunk.audio_path)
                prompt = self._build_text_prompt(context, force_language)
            except Exception as error:  # noqa: BLE001
                logger.error("ASR failed for %s: %s", chunk.id, error)
                results[index] = ChunkResult(
                    chunk_id=chunk.id,
                    alignment="none",
                    error=str(error)[:500],
                )
                continue
            pending.append((index, chunk, waveform, prompt))

        for start in range(0, len(pending), self._batch_size):
            batch = pending[start : start + self._batch_size]
            raws = self._generate_batch([(wav, prompt) for _, _, wav, prompt in batch])
            for (index, chunk, _wav, _prompt), raw in zip(batch, raws):
                if isinstance(raw, Exception):
                    logger.error("ASR failed for %s: %s", chunk.id, raw)
                    results[index] = ChunkResult(
                        chunk_id=chunk.id,
                        alignment="none",
                        error=str(raw)[:500],
                    )
                    continue
                try:
                    detected_language, text = parse_asr_output(raw, force_language)
                except Exception as error:  # noqa: BLE001
                    logger.error("ASR parsing failed for %s: %s", chunk.id, error)
                    results[index] = ChunkResult(
                        chunk_id=chunk.id,
                        alignment="none",
                        error=str(error)[:500],
                    )
                    continue
                results[index] = ChunkResult(
                    chunk_id=chunk.id,
                    language=detected_language,
                    text=text,
                    words=(),
                    alignment="segment",
                )

        # Every index is filled: either by an error result or a parsed result.
        return [result for result in results if result is not None]

    def close(self) -> None:
        self._llm = None
        gc.collect()
        try:
            torch = getattr(self, "_torch", None)
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.debug("torch.cuda.empty_cache() failed", exc_info=True)
