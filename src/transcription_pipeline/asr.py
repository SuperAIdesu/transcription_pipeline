"""ASR backend abstraction.

The pipeline can execute ASR on a remote Ray cluster (GPU actors running
vLLM via Ray Data) or locally in-process on the machine's own GPU (vLLM on
CUDA or ROCm, e.g. AMD Strix Halo / gfx1151). Both paths speak the same
contract: :class:`ASRBackend`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .models import Chunk, ChunkResult

if TYPE_CHECKING:
    from .config import TranscriptionRequest

logger = logging.getLogger(__name__)


@runtime_checkable
class ASRBackend(Protocol):
    """Executes ASR (and optionally forced alignment) for audio chunks.

    One instance may occupy one accelerator; construct it once and reuse
    it for every batch. Implementations must be importable without the
    heavy engine dependencies (lazy imports inside the constructor).
    """

    def transcribe(
        self,
        chunks: Sequence[Chunk],
        language: str | None,
        context: str = "",
    ) -> list[ChunkResult]:
        """Transcribe ``chunks`` and return one result per chunk, in order."""
        ...  # pragma: no cover


def detect_platform() -> str:
    """Return the accelerator platform: ``"rocm"``, ``"cuda"`` or ``"cpu"``.

    On ROCm, PyTorch exposes HIP devices through the ``torch.cuda`` API, so
    ROCm looks like CUDA at the device level; ``torch.version.hip`` is the
    reliable discriminator.
    """
    try:
        import torch
    except ImportError:
        return "cpu"
    if getattr(torch.version, "hip", None) is not None and torch.cuda.is_available():
        return "rocm"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_asr_backend(request: TranscriptionRequest) -> ASRBackend:
    """Construct the local in-process ASR backend for ``request``.

    Raises ImportError with an actionable message when the local engine
    dependencies are not installed; they live in the optional ``local``
    dependency group (``uv sync --extra local``).
    """
    if request.align:
        logger.warning(
            "Word-level alignment is not yet supported on the local backend; "
            "output will be segment-level (aligner model %r is unused).",
            request.aligner_model,
        )
    try:
        from .stages.vllm_local import QwenVLLMLocalBackend

        return QwenVLLMLocalBackend(
            request.asr_model,
            batch_size=request.batch_size,
            max_new_tokens=request.max_new_tokens,
            gpu_memory_utilization=request.gpu_memory_utilization,
        )
    except ImportError as exc:  # pragma: no cover - depends on env
        raise ImportError(
            "The local ASR backend requires the optional 'local' "
            "dependencies (vLLM and transformers). Install them with "
            "`uv sync --extra local`."
        ) from exc
