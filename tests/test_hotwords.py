from __future__ import annotations

from transcription_pipeline.hotwords import build_hotword_context, parse_hotwords


def test_parse_hotwords_splits_deduplicates_and_preserves_order() -> None:
    assert parse_hotwords(["Nvidia, Blackwell", "nvidia, Jensen Huang"]) == (
        "Nvidia",
        "Blackwell",
        "Jensen Huang",
    )


def test_parse_hotwords_drops_empty_terms() -> None:
    assert parse_hotwords([" , Nvidia, , "]) == ("Nvidia",)


def test_build_hotword_context() -> None:
    assert build_hotword_context(()) == ""
    assert build_hotword_context(("Nvidia", "Blackwell")) == "Vocabulary: Nvidia, Blackwell"
