from __future__ import annotations

import gc
import logging
from pathlib import Path

from ..models import DiarizationResult, SpeakerTurn
from ..regions import derive_speech_regions, speech_coverage

logger = logging.getLogger(__name__)


class PyannoteDiarizer:
    def __init__(self, model_id: str, token: str | None, device: str) -> None:
        import torch
        from pyannote.audio import Pipeline

        self._torch = torch
        self._device = torch.device(device)
        logger.info("Loading diarization model %s on %s", model_id, self._device)
        pipeline = Pipeline.from_pretrained(model_id, token=token)
        if pipeline is None:
            raise RuntimeError(
                f"Could not load {model_id}. Set HF_TOKEN and accept the model conditions "
                f"at https://huggingface.co/{model_id}"
            )
        pipeline.to(self._device)
        self._pipeline = pipeline

    def _waveform_file(self, audio_path: Path) -> dict:
        """Load audio as an in-memory waveform dict for pyannote.

        pyannote.audio 4.x reads file paths through torchcodec, which needs a
        system FFmpeg the Ray worker image does not ship (PyAV's bundled
        FFmpeg libraries have mangled sonames and cannot satisfy it either).
        Loading here with soundfile and passing a {'waveform': ...} dict keeps
        diarization on the same wheel-bundled decoders the rest of the
        pipeline already uses.
        """
        import soundfile as sf

        data, sample_rate = sf.read(
            str(audio_path), dtype="float32", always_2d=True
        )
        mono = data.mean(axis=1, dtype="float32")
        return {
            "uri": audio_path.stem,
            "waveform": self._torch.from_numpy(mono)[None, :],
            "sample_rate": sample_rate,
        }

    def diarize(
        self,
        audio_path: Path,
        duration: float,
        *,
        num_speakers: int | None,
        min_speakers: int | None,
        max_speakers: int | None,
        min_speech_s: float,
        merge_speech_gap_s: float,
    ) -> DiarizationResult:
        logger.info("Running diarization on %s", audio_path)
        output = self._pipeline(
            self._waveform_file(audio_path),
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        regular = getattr(output, "speaker_diarization", output)
        exclusive = getattr(output, "exclusive_speaker_diarization", regular)

        turns = tuple(
            SpeakerTurn(
                start=float(segment.start),
                end=float(segment.end),
                speaker=str(speaker),
            )
            for segment, _, speaker in regular.itertracks(yield_label=True)
        )
        exclusive_turns = tuple(
            SpeakerTurn(
                start=float(segment.start),
                end=float(segment.end),
                speaker=str(speaker),
            )
            for segment, _, speaker in exclusive.itertracks(yield_label=True)
        )
        if not exclusive_turns:
            exclusive_turns = turns

        speakers = tuple(str(label) for label in regular.labels())
        if not speakers:
            speakers = tuple(sorted({turn.speaker for turn in turns}))

        speech_regions = derive_speech_regions(
            turns,
            merge_gap_s=merge_speech_gap_s,
            min_speech_s=min_speech_s,
            duration=duration,
        )
        coverage = speech_coverage(speech_regions, duration)
        logger.info(
            "Diarization found %d speakers, %d turns, %.1f%% speech",
            len(speakers),
            len(turns),
            coverage * 100,
        )
        return DiarizationResult(
            speakers=speakers,
            turns=turns,
            exclusive_turns=exclusive_turns,
            speech_regions=speech_regions,
            coverage=coverage,
        )

    def close(self) -> None:
        self._pipeline = None
        gc.collect()
        if self._device.type == "cuda":
            self._torch.cuda.empty_cache()
