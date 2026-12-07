# transcription-pipeline

Long-form speaker-aware transcription with pyannote diarization, Qwen ASR, and
Qwen forced alignment, running as a single-file job on a remote Ray cluster.

The pipeline:

1. Canonicalizes the input to 16 kHz mono WAV on a CPU worker.
2. Runs pyannote `speaker-diarization-community-1` on one GPU worker.
3. Derives speech regions and cuts speaker-aware chunks on a CPU worker.
4. Runs `Qwen/Qwen3-ASR-1.7B` + `Qwen/Qwen3-ForcedAligner-0.6B` together
   through the vLLM backend, mapped across up to four 1-GPU Ray workers.
5. Assembles utterances and writes JSON, TXT, SRT, VTT, and RTTM outputs.
6. Uploads the outputs to S3/MinIO and removes the cluster scratch directory.

The CLI/client path is Ray-only and has no resume support. Each job handles
one input file and starts from scratch.

## Architecture

```text
local Python client (this machine)
  │  Ray Jobs API :8265
  ▼
Ray head
  ├─ CPU Ray task: canonicalize + hash
  ├─ GPU Ray task: diarization
  ├─ CPU Ray task: chunking
  ├─ Ray Data map_batches: ASR + alignment (up to 4 GPU actors)
  └─ driver: assemble + write + upload to S3 + delete /data scratch
  │
  ▼
S3/MinIO: transcription/jobs/<job_id>/...
  │
  ▼
local output directory
```

`/data` is the cluster shared filesystem. It is **not** required on the machine
running the Python client; artifacts come back through S3.

## Cluster requirements

- Ray 2.56.1
- A shared `/data` mount visible from the head and all workers
- 4 GPU workers (1 GPU each) and 8 CPU workers; autoscaling is supported
- `ffmpeg` and `libsndfile`
- Python 3.12–3.14 with the project installed, or `--code-dir src` to ship the source
- A vLLM build with Qwen3-ASR support on GPU workers (`qwen-asr[vllm]` or the
  vLLM nightly named in the Qwen3-ASR model card)
- `HF_TOKEN` in the local client environment (the client forwards it through
  Ray `runtime_env`)
- A pre-populated Hugging Face cache, for example `HF_HOME=/data/hf_cache`
- An S3 or MinIO bucket for artifacts

Install the project and a Qwen3-ASR-compatible vLLM on GPU workers:

```bash
pip install -e .
pip install -U "qwen-asr[vllm]"
# or use the vLLM nightly version documented by the Qwen3-ASR model card
```

Use the Python version supported by that vLLM build. Do not use `ray[llm]`:
it pins its own vLLM version and conflicts with the Qwen backend. The project
deliberately depends on `ray[data]` only.

The local client only needs the base dependencies (`ray`, `boto3`, and the
project package); it does not need vLLM or torch. When the client runs from a
source checkout it automatically ships `src/` through Ray's `runtime_env`;
use `code_dir=` / `--code-dir` to override this.

## Configuration

Install the local client:

```bash
uv sync
cp .env.example .env
# fill in the S3 credentials and Ray address in .env
```

The client and the cluster job read the same S3 environment variables:

```text
TRANSCRIPTION_S3_BUCKET=my-bucket
TRANSCRIPTION_S3_PREFIX=transcription
TRANSCRIPTION_S3_ENDPOINT_URL=https://s3.example.com   # optional for MinIO
AWS_DEFAULT_REGION=us-east-1
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
TRANSCRIPTION_S3_VERIFY=true                            # false for self-signed MinIO
```

Optional Ray/shared-FS settings:

```text
TRANSCRIPTION_RAY_ADDRESS=http://localhost:8265
TRANSCRIPTION_REMOTE_ROOT=/data/transcription
```

`HF_TOKEN` is read from the local environment or `.env` by the client and sent
to the Ray job through `runtime_env.env_vars`. It is never included in the
serialized job request. Ray stores runtime environment values in job metadata,
so treat the Ray dashboard/job API as a secret-bearing interface. The cluster
job also needs the S3 settings above to
upload artifacts; set them in the worker environment/image, or pass them
explicitly:

```python
client = RayTranscriptionClient(
    runtime_env={
        "env_vars": {
            "TRANSCRIPTION_S3_BUCKET": "...",
            "AWS_ACCESS_KEY_ID": "...",
            "AWS_SECRET_ACCESS_KEY": "...",
        }
    }
)
```

## CLI

```bash
transcription-pipeline /data/inputs/meeting.mp3 \
  -o runs/meeting \
  --ray-address http://localhost:8265
```

Useful options:

```text
--language English
--hotwords "Nvidia, Blackwell"
--num-speakers 2
--max-chunk-s 30
--batch-size 8
--max-gpu-workers 4
--gpu-memory-utilization 0.65
--no-align
--formats json,txt,srt,vtt,rttm
--no-wait                 # submit and print the job ID
--keep-remote             # leave /data/transcription/jobs/<id> in place
--keep-s3                 # leave artifacts in S3 after download
--keep-failed             # keep remote data when the job fails
--code-dir src            # upload source via Ray runtime_env
--timeout 3600
--force                   # replace the local output directory
```

The input path is interpreted on the cluster. It must exist under a path the
cluster can read, normally `/data/...`.

## Python API

The client is designed for a future local web GUI.

```python
from transcription_pipeline.client import RayTranscriptionClient
from transcription_pipeline.config import TranscriptionRequest

client = RayTranscriptionClient(
    address="http://localhost:8265",
    remote_root="/data/transcription",
    code_dir="src",  # optional when the package is not baked into the image
    # hf_token=...,  # optional; defaults to HF_TOKEN / local .env
)

handle = client.submit(
    TranscriptionRequest(
        input_path="/data/inputs/meeting.mp3",
        language="English",
        hotwords=("Nvidia", "Blackwell"),
    )
)

handle.status()        # ray.job_submission.JobStatus
handle.logs()          # Ray job logs
handle.wait(timeout=3600)

handle.fetch("runs/meeting")
handle.cleanup()       # delete S3 artifacts and /data scratch
```

Convenience blocking call:

```python
client.run(
    TranscriptionRequest(input_path="/data/inputs/meeting.mp3"),
    local_dir="runs/meeting",
    cleanup=True,
    delete_s3=True,
)
```

For GUI polling, `submit()` returns immediately; call `status()`/`logs()` from a
background thread, then `fetch()` and `cleanup()` when the job succeeds.

## Artifacts and cleanup

Each job uses a unique cluster scratch directory:

```text
/data/transcription/jobs/<job_id>/
  job.json
  work/audio/16k_mono.wav
  work/chunks/*.wav
  run/manifest.json
  run/diarization.json
  run/diarization.rttm
  run/chunks.jsonl
  run/asr.jsonl
  run/alignment.jsonl
  run/transcript.json / transcript.txt / transcript.srt / transcript.vtt
```

Only `run/` is uploaded to S3, under:

```text
<TRANSCRIPTION_S3_PREFIX>/jobs/<job_id>/
  _artifacts.json
  manifest.json
  diarization.json
  ...
  transcript.json
  ...
```

The successful job deletes its `/data/transcription/jobs/<job_id>` directory
after the upload. The client then downloads the artifacts it needs, verifies
each file against the SHA256 in `_artifacts.json`, and deletes the S3 objects
unless `--keep-s3` / `delete_s3=False` is used.

The WAV working files are not uploaded to S3; only the `run/` artifacts are
transferred. Use `--keep-remote` if you need the raw WAVs on the cluster.

If a job fails, the cluster scratch directory is kept for debugging by default.
The CLI cleans it unless `--keep-failed` is passed; the Python API exposes the
same behavior through `cleanup_on_failure`. To clean a failed job manually:

```python
handle.cleanup(delete_s3=True, delete_remote=True)
```

`JobHandle.cleanup()` is idempotent: the remote cleanup is submitted as a small
Ray job because `/data` is not mounted on the client.

## Notes and limitations

- One input file per job; batch submission is intentionally unsupported.
- No resume or partial-job restart.
- Diarization is a whole-file GPU task and remains the serial part of a run.
- The ASR and alignment models run in one vLLM engine per GPU actor.
- The worker image must provide `HF_TOKEN` and a warm model cache; otherwise each
  autoscaled GPU worker pays the model download/load cost.
- Ray Data actor pools request one GPU per actor. If the cluster has fewer GPUs,
  the job waits for autoscaling.

## Tests

```bash
uv run pytest
```

The model-backed Ray path still needs a live-cluster smoke test; the unit tests
cover request serialization, S3 transfer/checksums, output assembly, cleanup,
and the combined ASR/alignment result conversion.
