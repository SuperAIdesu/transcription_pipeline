from __future__ import annotations

import os
from pathlib import Path

import pytest

from transcription_pipeline.config import Settings, load_hf_token
from transcription_pipeline.pipeline import TranscriptionPipeline

DATA = Path("data/the_daily.mp3")


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run model-backed tests",
)
@pytest.mark.skipif(not DATA.exists(), reason="Test audio is not available")
@pytest.mark.skipif(load_hf_token() is None, reason="HF_TOKEN is not configured")
def test_model_smoke(tmp_path: Path) -> None:
    settings = Settings(
        input_path=DATA,
        output_dir=tmp_path / "smoke",
        start=0.0,
        duration=20.0,
        device="cpu",
        align=True,
        batch_size=1,
        max_chunk_s=10.0,
        hotwords=("Jensen",),
    )
    transcript = TranscriptionPipeline(settings).run()
    assert transcript.utterances
    assert any(utterance.text.strip() for utterance in transcript.utterances)
    assert (settings.output_dir / "transcript.json").exists()
    assert transcript.config["hotwords"] == ["Jensen"]
