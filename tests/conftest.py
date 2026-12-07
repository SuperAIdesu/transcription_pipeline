from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import write_tone


@pytest.fixture
def tone_wav(tmp_path: Path) -> Path:
    return write_tone(tmp_path / "tone.wav", duration=8.0)
