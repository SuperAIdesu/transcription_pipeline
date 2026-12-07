from __future__ import annotations

from transcription_pipeline.config import normalize_language


def test_normalize_language() -> None:
    assert normalize_language("en") == "English"
    assert normalize_language("VI") == "Vietnamese"
    assert normalize_language("cantonese") == "Cantonese"
    assert normalize_language(None) is None
