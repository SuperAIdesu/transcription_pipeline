from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def canonicalize(
    source: Path,
    target: Path,
    start: float | None = None,
    duration: float | None = None,
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(source),
    ]
    if start is not None:
        command.extend(["-ss", f"{max(0.0, start):.3f}"])
    if duration is not None:
        command.extend(["-t", f"{max(0.0, duration):.3f}"])
    command.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
    )
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        message = completed.stderr.strip() or "ffmpeg failed"
        raise RuntimeError(f"Could not decode {source}: {message}")
    return target


def probe_duration(path: Path) -> float:
    try:
        return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"Could not determine duration for {path}")
        return float(completed.stdout.strip())


def source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_span(
    path: Path,
    start: float,
    end: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    with sf.SoundFile(str(path)) as handle:
        file_sample_rate = handle.samplerate
        if file_sample_rate != sample_rate:
            raise ValueError(
                f"Expected {sample_rate} Hz audio, got {file_sample_rate} Hz for {path}"
            )
        total_frames = len(handle)
        start_frame = max(0, round(start * file_sample_rate))
        end_frame = min(total_frames, round(end * file_sample_rate))
        if end_frame <= start_frame:
            return np.zeros(0, dtype=np.float32)
        handle.seek(start_frame)
        data = handle.read(end_frame - start_frame, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        return data[:, 0].astype(np.float32, copy=False)
    return data.mean(axis=1).astype(np.float32, copy=False)


def write_span(
    source: Path,
    target: Path,
    start: float,
    end: float,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    data = read_span(source, start, end, sample_rate=sample_rate)
    sf.write(str(target), data, sample_rate, subtype="PCM_16")


def find_low_energy_split(
    path: Path,
    start: float,
    end: float,
    target: float,
    min_chunk_s: float,
    search_s: float = 5.0,
    window_s: float = 0.02,
) -> float:
    lower = max(start + min_chunk_s, target - search_s)
    upper = min(end - min_chunk_s, target)
    if upper <= lower:
        return min(max(target, start + min_chunk_s), end - min_chunk_s)

    data = read_span(path, lower, upper)
    window = max(4, int(window_s * SAMPLE_RATE))
    if data.size <= window:
        return target

    energy = np.convolve(np.abs(data), np.ones(window, dtype=np.float32), mode="valid")
    positions = lower + (np.arange(energy.size) + window / 2) / SAMPLE_RATE
    spread = float(energy.max() - energy.min())
    if spread <= 1e-9:
        return float(min(max(target, start + min_chunk_s), end - min_chunk_s))
    normalized = (energy - energy.min()) / spread
    distance = np.abs(positions - target) / max(upper - lower, 1e-6)
    index = int(np.argmin(normalized + 0.05 * distance))
    split = float(positions[index])
    return float(min(max(split, start + min_chunk_s), end - min_chunk_s))
