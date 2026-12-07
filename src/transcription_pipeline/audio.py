from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def _trim(
    audio: np.ndarray,
    sample_rate: int,
    start: float | None,
    duration: float | None,
) -> np.ndarray:
    start_frame = max(0, int(round((start or 0.0) * sample_rate)))
    if duration is None:
        return audio[start_frame:]
    end_frame = start_frame + max(0, int(round(duration * sample_rate)))
    return audio[start_frame:end_frame]


def _resample(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == SAMPLE_RATE or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    import librosa

    return librosa.resample(
        audio.astype(np.float32, copy=False),
        orig_sr=sample_rate,
        target_sr=SAMPLE_RATE,
    )


def _decode_with_soundfile(
    source: Path,
    start: float | None,
    duration: float | None,
) -> np.ndarray:
    info = sf.info(str(source))
    start_frame = max(0, int(round((start or 0.0) * info.samplerate)))
    frames = -1 if duration is None else max(0, int(round(duration * info.samplerate)))
    data, sample_rate = sf.read(
        str(source),
        start=start_frame,
        frames=frames,
        dtype="float32",
        always_2d=True,
    )
    if data.size == 0:
        return np.zeros(0, dtype=np.float32)
    mono = data.mean(axis=1, dtype=np.float32)
    return _resample(mono, sample_rate)


def _decode_with_av(
    source: Path,
    start: float | None,
    duration: float | None,
) -> np.ndarray:
    import av

    container = av.open(str(source))
    try:
        stream = container.streams.audio[0]
        sample_rate = int(stream.rate or stream.codec_context.sample_rate or SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            data = frame.to_ndarray()
            if data.ndim == 1:
                mono = data
            elif getattr(frame.format, "is_planar", False):
                mono = data.mean(axis=0)
            else:
                mono = data.mean(axis=1)
            chunks.append(np.asarray(mono, dtype=np.float32).reshape(-1))
    finally:
        container.close()

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    audio = _trim(np.concatenate(chunks), sample_rate, start, duration)
    return _resample(audio, sample_rate)


def canonicalize(
    source: Path,
    target: Path,
    start: float | None = None,
    duration: float | None = None,
) -> Path:
    """Decode any supported input to 16 kHz mono PCM16 WAV.

    librosa/soundfile handles WAV, FLAC, OGG, and MP3 without a system ffmpeg
    binary. PyAV is the fallback for AAC/M4A/MP4 and other containers because
    its wheels bundle the required FFmpeg libraries.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        audio = _decode_with_soundfile(source, start, duration)
    except Exception as soundfile_error:  # noqa: BLE001
        try:
            audio = _decode_with_av(source, start, duration)
        except Exception as av_error:  # noqa: BLE001
            raise RuntimeError(
                f"Could not decode {source}: "
                f"soundfile={soundfile_error}; pyav={av_error}"
            ) from av_error

    sf.write(str(target), audio, SAMPLE_RATE, subtype="PCM_16")
    return target


def probe_duration(path: Path) -> float:
    try:
        return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001
        import av

        container = av.open(str(path))
        try:
            stream = container.streams.audio[0]
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
            if container.duration is not None:
                return float(container.duration) / 1_000_000
            frame_count = sum(frame.samples for frame in container.decode(stream))
            if stream.rate:
                return frame_count / float(stream.rate)
        finally:
            container.close()
    raise RuntimeError(f"Could not determine duration for {path}")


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
