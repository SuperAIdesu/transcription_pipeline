# transcription-pipeline

Long-form speaker-aware transcription with pyannote diarization, Qwen ASR, and
Qwen forced alignment. It runs as a single-file job in one of two execution
backends: the default remote Ray cluster, or a fully in-process local run on an
AMD Strix Halo GPU (ROCm/vLLM). See
[docs/strix-halo-local-asr.md](docs/strix-halo-local-asr.md) for the local
backend.

The pipeline:

1. Canonicalizes the input to 16 kHz mono WAV on a CPU worker using
   librosa/soundfile, with PyAV as the fallback for AAC/M4A/MP4.
2. Runs pyannote `speaker-diarization-community-1` on one GPU worker.
3. Merges diarization turns into speaker runs and cuts speaker-aware chunks on
   a CPU worker, joining same-speaker pauses and folding short turns into a
   neighbour.
4. Runs `Qwen/Qwen3-ASR-1.7B` + `Qwen/Qwen3-ForcedAligner-0.6B` together
   through the vLLM backend, mapped across up to four 1-GPU Ray workers.
5. Assembles utterances and writes JSON, TXT, SRT, VTT, and RTTM outputs.
6. Uploads the outputs to S3/MinIO through presigned PUT URLs and removes the
   cluster scratch directory.

Steps 1–5 are the same in both backends. On the local backend the whole
pipeline runs in-process and outputs are written directly under
`runs/jobs/<id>/`, so step 6 (S3 staging and presigned URLs) and the Ray
submission do not apply. Neither backend supports resume; each job handles one
input file and starts from scratch.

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
  └─ driver: assemble + write + upload via presigned URLs + delete /data scratch
  │
  ▼
S3/MinIO: transcription/jobs/<job_id>/...
  │
  ▼
local output directory
```

`/data` is the cluster shared filesystem. It is **not** required on the machine
running the Python client; artifacts come back through S3. S3 credentials stay
on the client: the cluster job only receives short-lived, object-scoped
presigned URLs.

The local backend skips Ray and S3 entirely and runs every stage in the same
process on the local GPU:

```text
local Python process (this machine, AMD Strix Halo)
  ├─ prepare: canonicalize + hash
  ├─ diarization (local GPU)
  ├─ chunking
  ├─ ASR: in-process vLLM engine (local GPU)
  └─ driver: assemble + write
  │
  ▼
runs/jobs/<job_id>/  (fetched directly from disk, no presigned URLs)
```

Word-level alignment is only available on the remote backend; the local
backend produces segment-level timings (`alignment="segment"`). See the local
runbook for the reason and the rest of the constraints.

## Local GPU backend (Strix Halo / ROCm)

Selecting `--backend local` (or `TRANSCRIPTION_BACKEND=local`) runs prepare,
diarization, chunking, ASR, and assembly entirely in-process on the local AMD
Strix Halo GPU via vLLM/ROCm. No Ray cluster and no S3 bucket are involved:
outputs land under `runs/jobs/<id>/` and are read back directly.

Requirements: an AMD Strix Halo APU (Ryzen AI MAX+ 395 / Radeon 8060S, gfx1151)
and ROCm >= 7.0.2. Install the optional dependencies once:

```bash
uv sync --extra local
```

This pulls vLLM (`0.35.0+rocm101`), the ROCm torch build, and the per-arch
device packages from the official vLLM ROCm wheel index. If you use the GUI for
local runs, install both extras (`uv sync --extra gui --extra local`); a
`--extra gui`-only sync lacks the gfx1151 kernels and crashes at diarization.
The default ASR model is unchanged (`Qwen/Qwen3-ASR-1.7B`; override with
`--asr-model`). Set `HF_TOKEN` if the model is gated.

Known limitation: word-level alignment is **not** available locally. The local
backend emits segment-level timings (`alignment="segment"`) because the
`qwen-asr` forced aligner pins `transformers==4.57.6`, which conflicts with the
vLLM/ROCm stack. Use the remote backend when word-level timings are required.

The backend applies conservative ROCm defaults before building the engine
(`VLLM_ROCM_USE_AITER=0`, `VLLM_ATTENTION_BACKEND=TRITON_ATTN`,
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, eager mode, one sequence per batch); all
are user-overridable. See
[docs/strix-halo-local-asr.md](docs/strix-halo-local-asr.md) for the full
runbook: quickstart, environment table, unified-memory tuning, host-side
testing, and troubleshooting.

## Cluster requirements

- Ray 2.56.1
- A shared `/data` mount visible from the head and all workers
- 4 GPU workers (1 GPU each) and 8 CPU workers; autoscaling is supported
- Python 3.12 on workers (matching `rayproject/ray:2.56.1-py312-gpu`)
- Project dependencies available to workers without changing the image
- `libsndfile`; the `soundfile` wheel bundles it
- `HF_TOKEN` in the local client environment (the client forwards it through
  Ray `runtime_env`)
- A pre-populated Hugging Face cache, for example `HF_HOME=/data/hf_cache`
- An S3 or MinIO bucket for artifacts; credentials are only needed on the client

No system `ffmpeg` binary is needed. Audio decoding uses librosa/soundfile,
with PyAV as the fallback for AAC/M4A/MP4; both ship their native libraries in
wheels. PyAV is also used as the duration fallback for non-libsndfile formats.
The diarization stage likewise loads the canonical 16 kHz WAV with soundfile
and passes the waveform to pyannote: `pyannote.audio` 4.x reads file paths
through torchcodec, which requires a system FFmpeg that the worker image does
not include (and torchcodec wheels from 0.14 on link against CUDA 13, so the
environment pins `torchcodec==0.13.0` to stay compatible with the cu126 torch
stack).

### Shared worker environment on `/data`

The workers are immutable KubeRay pods created from
`rayproject/ray:2.56.1-py312-gpu`, so dependencies cannot be installed into a
running pod. The project uses one shared virtualenv on `/data`:

```bash
ray job submit --address http://localhost:8265 \
  --working-dir src \
  -- python -m transcription_pipeline.setup_env \
       --dest /data/venvs/transcription-2.56.1 \
       --wheelhouse /data/venvs/wheelhouse \
       --cache-dir /data/venvs/uv-cache
```

The prebuilt Pascal vLLM wheel lives in the wheelhouse (see
`scripts/build_vllm_pascal_wheel.sh`).

The setup job runs on the head node, writes the venv to `/data`, and makes it
readable by all workers. It creates the venv with `--system-site-packages` so
the base image's Ray/Python remain available, then installs the GPU stack:
Qwen ASR/vLLM, pyannote, boto3, librosa, soundfile, and PyAV.

The UV cache is placed next to the venv on `/data` by default, so UV can
hardlink packages into the venv instead of copying the whole environment from
the local filesystem. Use `--reuse` to validate an existing venv without
reinstalling, or `--force` to rebuild it. If the NFS mount does not support
hardlinks, add `--link-mode copy` (slower, but avoids repeated hardlink
failures). The setup step only normalizes the top-level venv directories; it
does not recursively `chmod` every package file on NFS.

Use the venv Python for both the driver and Ray workers:

```python
client = RayTranscriptionClient(
    "http://localhost:8265",
    venv_python="/data/venvs/transcription-2.56.1/bin/python",
)
```

or:

```bash
transcription-pipeline /data/inputs/meeting.mp3 \
  --venv-python /data/venvs/transcription-2.56.1/bin/python
```

The client sets both the job entrypoint interpreter and
`runtime_env.py_executable`. The venv path should be versioned and treated as
immutable while jobs are running. `/data` must allow execute/read access; a
`noexec` mount will not work.

`runtime_env.pip` remains possible for small development environments, but it
installs into `/tmp/ray/...` on each node, is lost when autoscaled pods are
replaced, and would repeat multi-GB torch/vLLM installs.

Do not use `ray[llm]`: it pins its own vLLM version and conflicts with the Qwen
backend. The project deliberately depends on `ray[data]` only.

The local client only needs the base dependencies (`ray`, `boto3`, and the
project package); it does not need vLLM or torch. When the client runs from a
source checkout it automatically ships `src/` through Ray's `runtime_env`;
the shared venv supplies the heavy dependencies.

## Configuration

Install the local client:

```bash
uv sync
cp .env.example .env
# fill in the S3 credentials and Ray address in .env
```

Only the local client reads the S3 credentials. The cluster job never receives
them: the client uploads a local input and presigns a GET URL for it, then
presigns PUT URLs for the artifact keys the job may write. The job downloads
the input and uploads its outputs over plain HTTPS.

```text
TRANSCRIPTION_S3_BUCKET=my-bucket
TRANSCRIPTION_S3_PREFIX=transcription
TRANSCRIPTION_S3_ENDPOINT_URL=https://s3.example.com   # optional for MinIO
AWS_DEFAULT_REGION=us-east-1
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
TRANSCRIPTION_S3_VERIFY=true                            # false for self-signed MinIO
TRANSCRIPTION_S3_PRESIGN_TTL=86400                      # 1..604800 seconds
```

The presign TTL must cover the whole job. Increase it for very long runs; the
maximum supported by S3-compatible providers is normally seven days. The TTL
applies to the input GET URL and every output PUT URL created at submit time.

Presigned URLs are bearer capabilities. Anyone who can read Ray job metadata
can use them until they expire, but they are scoped to one object and one
operation, and the `_artifacts.json` manifest upload is create-once. S3
credentials never leave the client. `TRANSCRIPTION_S3_VERIFY` controls TLS
verification for those transfers and is not secret.

Optional Ray/shared-FS settings:

```text
TRANSCRIPTION_BACKEND=remote                            # or local; default remote
TRANSCRIPTION_RAY_ADDRESS=http://localhost:8265
TRANSCRIPTION_REMOTE_ROOT=/data/transcription
TRANSCRIPTION_VENV_PYTHON=/data/venvs/transcription-2.56.1/bin/python
```

`TRANSCRIPTION_BACKEND` selects the execution backend when `--backend` is not
given. The Ray and S3 settings below only apply to the remote backend.

`HF_TOKEN` is still read from the local environment or `.env` and forwarded to
the Ray job through `runtime_env.env_vars`, because gated model downloads need
it. It is never included in the serialized job request. Ray stores runtime
environment values in job metadata, so treat the Ray dashboard/job API as a
secret-bearing interface.

## CLI

```bash
# Local file: uploaded to S3; the job downloads it via a presigned URL
transcription-pipeline ./meeting.mp3 \
  -o runs/meeting \
  --ray-address http://localhost:8265

# Or use a file already on the cluster's shared filesystem
transcription-pipeline /data/inputs/meeting.mp3 \
  -o runs/meeting

# Run entirely on the local GPU, no Ray and no S3
transcription-pipeline ./meeting.mp3 \
  --backend local \
  -o runs/meeting
```

Useful options:

```text
--backend remote|local    # default: TRANSCRIPTION_BACKEND or remote
--language English
--hotwords "Nvidia, Blackwell"
--num-speakers 2
--max-chunk-s 30
--min-turn-s 0.4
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
--venv-python /data/venvs/transcription-2.56.1/bin/python
--timeout 3600
--force                   # replace the local output directory
```

`--no-wait` is rejected for `--backend local`, which is always synchronous. The
Ray/S3 options (`--ray-address`, `--venv-python`, `--keep-s3`, `--keep-remote`,
and friends) are ignored in local mode.

`input_path` may be either:

- A path that exists on the client machine. The client uploads it to the job's
  S3 prefix and passes a short-lived presigned GET URL; the cluster job
  downloads it into `/data/transcription/jobs/<job_id>/work/input/`. The staged
  object is removed with the rest of the job prefix on cleanup.
- A path that does not exist locally, interpreted as a cluster-side path on the
  shared filesystem, normally `/data/...`.

The client does not check remote paths. A typo in a remote path becomes a job
failure on the worker.

## Python API

The client is designed for the local web GUI described below.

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
        # Local path: staged through S3 automatically.
        # A /data/... path is read directly by the cluster.
        input_path="./meeting.mp3",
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
    TranscriptionRequest(input_path="./meeting.mp3"),
    local_dir="runs/meeting",
    cleanup=True,
    delete_s3=True,
)
```

For GUI polling, `submit()` returns immediately; call `status()`/`logs()` from a
background thread, then `fetch()` and `cleanup()` when the job succeeds.

## Web GUI

The optional NiceGUI frontend runs a local, single-user web console around the
Python client:

```bash
uv sync --extra gui
uv run --extra gui transcription-gui
# or: uv run --extra gui python -m transcription_pipeline.gui
```

It opens `http://127.0.0.1:8080` by default. Override with:

```text
TRANSCRIPTION_GUI_HOST=127.0.0.1
TRANSCRIPTION_GUI_PORT=8080
TRANSCRIPTION_GUI_SHOW=0          # do not open a browser automatically
```

The GUI reads the same `.env` / environment variables as the client:

- The **Execution backend** select in the Connection section chooses remote or
  local per job; `TRANSCRIPTION_BACKEND` sets its default. Local mode disables
  the Ray/S3 fields and preflights the local GPU instead.
- Ray address and remote root default to `TRANSCRIPTION_RAY_ADDRESS` and
  `TRANSCRIPTION_REMOTE_ROOT`.
- `TRANSCRIPTION_VENV_PYTHON` sets the shared `/data` worker venv.
- `TRANSCRIPTION_CODE_DIR` can override the auto-detected `src/` directory.
- S3 must be configured before a remote submit is enabled. Credentials are
  used only by the local client; the Ray job receives presigned URLs.
- `HF_TOKEN` is forwarded to the Ray job but is never shown in the UI.

Workflow:

1. Drop in an audio file (staged through S3 automatically on the remote
   backend; read in place on the local backend) or enter a path that exists on
   the cluster's shared filesystem.
2. Optionally set the language and hotwords. Advanced options (start offset,
   duration, speaker number hint, output directory, formats, alignment) and
   connection settings are collapsed by default.
3. Submit and follow preparation, diarization, chunking, ASR, upload, and
   download stages from the live logs.
4. On success the artifacts are downloaded to the local output directory and
   verified. S3 objects and cluster scratch are then deleted automatically.
   Local files remain.
5. Inspect the interactive transcript: search, filter by speaker, toggle word
   timings, and rename speaker labels. Renames are display-level and carry
   into the txt/srt/vtt downloads. Select one or more artifact formats to
   download directly or as a zip.
6. Failed jobs keep their S3/cluster artifacts for debugging; use the Clean up
   button when they are no longer needed.

The GUI intentionally supports one active job at a time and does not keep a job
history. A completed job can be reopened from the form with **Open local
results** if `transcript.json` is still in its output directory.

The frontend uses NiceGUI with its bundled Tailwind CSS and loads daisyUI 5 from
the jsDelivr CDN. Audio playback is not included because the pipeline does not
upload the source WAVs.

## Artifacts and cleanup

Each job uses a unique cluster scratch directory:

```text
/data/transcription/jobs/<job_id>/
  job.json
  work/input/<original-name>       # only for locally uploaded inputs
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

The run artifacts are uploaded to S3 through presigned PUT URLs under the same
job prefix, and a locally submitted input is staged under `input/`:

```text
<TRANSCRIPTION_S3_PREFIX>/jobs/<job_id>/
  input/<original-name>             # only for locally uploaded inputs
  _artifacts.json
  manifest.json
  diarization.json
  ...
  transcript.json
  ...
```

The successful job writes `_artifacts.json` last and deletes its
`/data/transcription/jobs/<job_id>` directory. The client then downloads the
artifacts it needs with its own S3 credentials, verifies each file against the
SHA256 in `_artifacts.json`, and deletes the S3 objects unless `--keep-s3` /
`delete_s3=False` is used. Deleting the S3 job prefix also removes the staged
local input.

The canonical WAV and chunk WAVs are not uploaded to S3. The only other S3
object is the original staged input, for locally submitted files. Use
`--keep-remote` if you need the raw WAVs on the cluster.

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
- The worker environment must provide a warm model cache; otherwise each
  autoscaled GPU worker pays the model download/load cost. `HF_TOKEN` is
  forwarded by the client.
- Ray Data actor pools request one GPU per actor. If the cluster has fewer GPUs,
  the job waits for autoscaling.

## Tests

```bash
uv run pytest
```

The model-backed Ray path still needs a live-cluster smoke test; the unit tests
cover request serialization, presigned transfers/checksums, output assembly,
cleanup, and the combined ASR/alignment result conversion.
