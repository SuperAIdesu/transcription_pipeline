from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def write_tone(
    path: Path,
    duration: float,
    frequency: float = 220.0,
    amplitude: float = 0.15,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
) -> Path:
    time = np.arange(int(duration * sample_rate), dtype=np.float32) / sample_rate
    mono = (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)
    data = np.stack([mono] * channels, axis=1) if channels > 1 else mono
    sf.write(str(path), data, sample_rate, subtype="PCM_16")
    return path
