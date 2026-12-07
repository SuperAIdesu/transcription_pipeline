# transcription-pipeline

Long-form speaker-aware transcription with pyannote diarization, Qwen ASR, and Qwen forced alignment.

The pipeline:

1. Converts input to 16 kHz mono WAV.
2. Runs pyannote `speaker-diarization-community-1` on the whole file.
3. Derives speech regions from the diarization timeline.
4. Cuts speaker-aware chunks (max 30 s by default).
5. Transcribes chunks with `Qwen/Qwen3-ASR-1.7B`.
6. Adds word timestamps with `Qwen/Qwen3-ForcedAligner-0.6B`.
7. Writes JSON, TXT, SRT, VTT, and RTTM outputs.

## Requirements

- Python 3.14+
- `ffmpeg` on `PATH`
- Hugging Face access to `pyannote/speaker-diarization-community-1`
- A GPU is recommended for long files; CPU works but is slow

## Setup

```bash
uv sync
cp .env.example .env
```

Put your token in `.env`:

```text
HF_TOKEN=hf_...
```

Accept the model conditions at:

<https://huggingface.co/pyannote/speaker-diarization-community-1>

The Qwen models are downloaded automatically on first use.

## Usage

Full run:

```bash
uv run transcription-pipeline data/the_daily.mp3 -o runs/the_daily
```

Short test run:

```bash
uv run transcription-pipeline data/the_daily.mp3 \
  -o runs/smoke --start 0 --duration 120
```

Resume or overwrite:

```bash
uv run transcription-pipeline data/the_daily.mp3 -o runs/the_daily --resume
uv run transcription-pipeline data/the_daily.mp3 -o runs/the_daily --force
```

Useful options:

```text
--device auto|cpu|cuda:0
--language English|en
--hotwords "Nvidia, Blackwell"
--num-speakers N
--min-speakers N --max-speakers N
--max-chunk-s 30
--batch-size 8
--no-align
--formats json,txt,srt,vtt,rttm
```

`HF_TOKEN` is read from the environment or from `.env`. `--hf-token` overrides both.

### Hotwords

Pass comma-separated terms to bias ASR toward names and domain vocabulary:

```bash
uv run transcription-pipeline data/the_daily.mp3 \
  -o runs/the_daily \
  --hotwords "Jensen Huang, Nvidia, Blackwell"
```

`--hotwords` is repeatable. Hotwords are passed as a Qwen system-prompt context (`Vocabulary: ...`). This is soft biasing, not a forced vocabulary, so keep the list short and relevant.

On `--resume`, changing hotwords reruns ASR, alignment, and assembly while reusing diarization and chunks.

## Outputs

```text
runs/<audio-stem>/
  manifest.json
  audio/16k_mono.wav
  diarization.json
  diarization.rttm
  chunks.jsonl
  chunks/chunk-000001.wav
  asr.jsonl
  alignment.jsonl
  transcript.json
  transcript.txt
  transcript.srt
  transcript.vtt
```

`diarization.json` includes the derived `speech_regions` used for chunking. `alignment.jsonl` records whether each chunk has word-level or segment-level timing.

## Design notes

- Stages are separated behind small interfaces in `stages/base.py`.
- Each stage writes artifacts, so `--resume` can continue after a failure.
- Models are loaded and released stage by stage to limit peak memory.
- Speech activity comes from the diarization output; there is no separate VAD model.
- Word alignment is skipped for languages unsupported by the forced aligner. Those chunks keep segment-level timing.

## Limitations

- `Qwen3-ForcedAligner-0.6B` supports Chinese, English, Cantonese, French, German, Italian, Japanese, Korean, Portuguese, Russian, and Spanish. Other languages are transcribed without word timestamps.
- Diarization errors propagate to chunking. If diarization misses speech, that speech is not transcribed.
- Full CPU runs are slow. A 34-minute file can take a long time with the 1.7B ASR model.

## Tests

Unit tests use fake stages and generated audio:

```bash
uv run pytest
```

Model-backed smoke test:

```bash
RUN_INTEGRATION=1 uv run pytest -m integration
```
