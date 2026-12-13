"""Integration smoke test for the local vLLM ASR backend on the GPU.

Excluded from normal runs via ``addopts = "-m 'not integration'"`` in
pyproject.toml. Run explicitly on the host (the ROCm pip wheels bundle
their own ROCm userspace; do NOT run inside a container that has a
system ROCm install registered with ldconfig, e.g. ubuntu-rocm — its
older system libraries shadow the bundled ones):

    .venv/bin/python -m pytest -m integration
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_local_backend_gpu_smoke(tone_wav: Path) -> None:
    from transcription_pipeline.asr import build_asr_backend, detect_platform
    from transcription_pipeline.config import TranscriptionRequest
    from transcription_pipeline.models import Chunk

    platform = detect_platform()
    assert platform == "rocm", (
        f"expected the local ROCm platform (gfx1151), got {platform!r}; "
        "run this test on the Strix Halo box with the ROCm wheels installed"
    )

    # The 0.6B model keeps the smoke test download small.
    request = TranscriptionRequest(
        input_path=str(tone_wav),
        backend="local",
        asr_model="Qwen/Qwen3-ASR-0.6B",
        align=False,
        batch_size=1,
        max_new_tokens=64,
    )
    backend = build_asr_backend(request)
    try:
        chunk = Chunk(
            id="chunk-000001",
            start=0.0,
            end=3.0,
            speaker="SPEAKER_00",
            audio_path=tone_wav,
        )
        results = backend.transcribe([chunk], language=None, context="")
    finally:
        backend.close()

    assert len(results) == 1
    result = results[0]
    assert result.chunk_id == "chunk-000001"
    assert result.error is None
    # A pure tone has no speech: text may be empty, but the engine must
    # return a well-formed, segment-level result.
    assert result.alignment == "segment"
    assert result.words == ()
