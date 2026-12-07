from __future__ import annotations

from pathlib import Path

from transcription_pipeline.config import Settings, normalize_language


def _settings(**overrides) -> Settings:
    values = {
        "input_path": Path("audio.mp3"),
        "output_dir": Path("runs/audio"),
    }
    values.update(overrides)
    return Settings(**values)


def test_normalize_language() -> None:
    assert normalize_language("en") == "English"
    assert normalize_language("VI") == "Vietnamese"
    assert normalize_language("cantonese") == "Cantonese"
    assert normalize_language(None) is None


def test_fingerprint_changes_with_output_affecting_settings() -> None:
    first = _settings()
    second = _settings(max_chunk_s=10.0)
    assert first.fingerprint() != second.fingerprint()


def test_fingerprint_ignores_batch_size_and_paths() -> None:
    first = _settings(batch_size=1)
    second = _settings(batch_size=32, output_dir=Path("runs/other"))
    assert first.fingerprint() == second.fingerprint()


def test_public_config_hides_token() -> None:
    config = _settings(hf_token="secret").public_config()
    assert "hf_token" not in config
