# Running torch and vLLM workloads on the Ray cluster

A runbook for GPU users of the KubeRay cluster, distilled from getting the
transcription pipeline (torch + vLLM + Qwen3-ASR) running on the Pascal fleet.

## The cluster at a glance

- **Worker image**: `rayproject/ray:2.56.1-py312-gpu` — CUDA 12.1, Python 3.12,
  Ubuntu 22.04, Ray 2.56.1. Pods are **immutable**: never `pip install` inside
  a running pod; share dependencies via `/data`.
- **GPUs**: Pascal, compute capability **sm_61** — mixed fleet of
  GTX 1080 Ti (11 GB), Titan X Pascal (12 GB), Tesla P40 (24 GB).
  No bf16, no FP8, no flash-attention (needs sm_80+); FP16 arithmetic is
  severely rate-limited on all consumer Pascal — expect P40-class
  throughput everywhere; plan memory for the **11 GB** floor.
- **Not in the image** (matters repeatedly):
  - **no `nvcc`** — you cannot build CUDA extensions in a pod;
  - **no system FFmpeg** — use wheel-bundled decoders (`soundfile`,
    `librosa`, PyAV);
  - driver is Pascal-capable (>= 525 for CUDA 12 minor-version
    compatibility, 570+ recommended).

## The three traps that break every stock ML stack here

1. **PyPI's default torch wheels have no Pascal kernels.** Default wheels
   are CUDA 12.8+ builds (`sm_70` and up). On a 1080 Ti they fail at the
   first CUDA op with `no kernel image is available for execution on the
   device`. You need the **cu126** wheel line — the last one that still
   ships `sm_50 sm_60 sm_70 ...` kernels.
2. **Official vLLM requires compute capability >= 7.0** (7.5+ in current
   releases). Use the community fork **uaysk/vllm-pascal**, which adds
   pre-Volta attention backends and is validated with Qwen3-ASR on P40.
3. **Compilation must stay off in vLLM** (details below) — not a
   performance choice, a hard crash otherwise on this stack.

## Working versions (verified on the fleet)

| Package | Version | Source / notes |
|---|---|---|
| torch | `2.10.0+cu126` | PyTorch index `https://download.pytorch.org/whl/cu126`. cu126 is the last Pascal line (exists up to torch 2.14.1; dropped from 2.15). cu121 wheels end at 2.5.1. |
| torchvision / torchaudio | `0.25.0+cu126` / `2.10.0+cu126` | Same index; keep matched to torch. |
| vllm | `0.14.0+pascal` | Fork `uaysk/vllm-pascal`, commit `36e14f2c10081d020c4b372884ad67345804c6b7`. Prebuilt wheel is on the shared wheelhouse. |
| ray | `2.56.1` | Matches the image; install `ray[data]` only. **Never `ray[llm]`** — it pins its own vLLM that has no Pascal kernels. |
| triton | `3.6.0` | Pulled by torch 2.10; loads, but avoid triton attention paths on Pascal (the vLLM fork does). |
| torchcodec | `<=0.13.0` if you need it | `>=0.14` wheels link CUDA 13 and cannot load next to cu126 torch. Even 0.13 can't decode: it needs a system FFmpeg the image doesn't have. Prefer `soundfile`/`librosa`/PyAV. |

Wheelhouse on `/data` (prebuilt, cluster-visible):

- `/data/venvs/wheelhouse/vllm-0.14.0+pascal-cp312-cp312-linux_x86_64.whl`
- Built by `scripts/build_vllm_pascal_wheel.sh` in a CUDA 12.2 devel
  container with `TORCH_CUDA_ARCH_LIST=6.1` (no Pascal GPU needed to build;
  needs docker + ~40 GB disk). Rebuild only when bumping the fork commit or
  the torch pins — keep the commit/version/torch spec in the script in sync
  with `setup_env.py`.

## Getting an environment

Two options; never ship heavy deps through Ray `runtime_env.pip` (it
re-installs multi-GB wheels into `/tmp/ray` on every node and is lost when
pods are replaced).

**Option A — reuse the shared venv** (torch + vllm + pyannote + qwen-asr
already installed): point your job entrypoint at
`/data/venvs/transcription-2.56.1/bin/python` (see
`transcription_pipeline.setup_env` for how it is built/validated:
`--force` rebuild, `--reuse --check` revalidate, `--wheelhouse` required
for the vLLM fork wheel).

**Option B — build your own venv on `/data`.** You cannot run package
managers inside the worker pods (immutable), and you do not log into the
head node interactively. The pattern is a one-shot Ray job that runs a
small setup script **on the head node** (it has internet access) and writes
the venv to the shared `/data`:

```python
# build_env.py -- runs on the head node via a Ray job
import subprocess
import sys
import venv

VENV = "/data/venvs/my-workload"

subprocess.run(
    [sys.executable, "-m", "venv", "--system-site-packages", VENV],
    check=True,
)
pip = [
    f"{VENV}/bin/python", "-m", "pip", "install",
    # cu126 wheels only exist on the PyTorch index; the vLLM fork wheel
    # only exists in the wheelhouse on /data
    "--extra-index-url", "https://download.pytorch.org/whl/cu126",
    "--find-links", "/data/venvs/wheelhouse",
]
subprocess.run(pip + ["--upgrade", "pip"], check=True)
subprocess.run(
    pip + [
        "torch==2.10.0+cu126",
        "torchvision==0.25.0+cu126",
        "torchaudio==2.10.0+cu126",
        "vllm==0.14.0+pascal",
        # ... your workload dependencies ...
    ],
    check=True,
)
```

```bash
ray job submit --address http://localhost:8265 \
  --working-dir . \
  -- python build_env.py
```

Then run your real job with `/data/venvs/my-workload/bin/python` as the
entrypoint interpreter (and set `runtime_env.py_executable` to the same
path if Ray tasks/actors should also use it). Build once; treat the venv
as immutable while jobs are running; rebuild into a new path when pins
change.

Notes:

- `--system-site-packages` keeps the image's Ray/Python visible in the
  venv, so you only install the heavy GPU stack.
- The head node has no `uv`, hence plain pip. It is equivalent here: the
  `+cu126` / `+pascal` local-version pins make pip pick the right wheels
  even with PyPI in play.
- If you prefer uv, install it first in the same script
  (`curl -LsSf https://astral.sh/uv/install.sh | sh`), then use
  `uv venv --python 3.12 --system-site-packages` and
  `uv pip install ... --index-strategy unsafe-best-match
  --extra-index-url https://download.pytorch.org/whl/cu126
  --find-links /data/venvs/wheelhouse --cache-dir /data/venvs/uv-cache`.
  `--index-strategy unsafe-best-match` is **required with uv**: with the
  default first-index strategy, PyPI "wins" for `torch` and you silently
  get the cu128 wheel without Pascal kernels.
- This is exactly what the pipeline's `transcription_pipeline.setup_env`
  does, including `--force` (rebuild) / `--reuse` (revalidate) handling —
  crib from it if you want the same ergonomics.

## Running vLLM

```python
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # fork requirement

from vllm import LLM

llm = LLM(
    model="Qwen/Qwen3-ASR-1.7B",
    # --- required on this stack ---
    enforce_eager=True,
    # --- fork's P40-validated conservative set ---
    async_scheduling=False,
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    max_num_seqs=1,
    # --- size to your workload (see below) ---
    max_model_len=4096,
    gpu_memory_utilization=0.65,
    # multimodal models: cap items per prompt to what you actually send
    limit_mm_per_prompt={"audio": 1},
)
```

Why each setting:

- `VLLM_WORKER_MULTIPROC_METHOD=spawn` — the fork crashes without it.
- `enforce_eager=True` — **hard requirement**: the fork's compat shim skips
  registering the `flashinfer_rotary_embedding` custom op on torch 2.10, but
  vLLM's compilation passes import it unconditionally; with compilation or
  CUDA graphs enabled the engine dies during model load with
  `AttributeError: ... no attribute 'flashinfer_rotary_embedding'`.
  CUDA graphs are unstable on Pascal regardless.
- `async_scheduling` / prefix caching / chunked prefill off, `max_num_seqs=1`
  — the fork author's validated P40 configuration; removing them has been
  observed to reintroduce crashes.
- `max_model_len` — **always cap it**. The model config's default (e.g.
  65536 for Qwen3-ASR) costs you twice: with chunked prefill disabled,
  `max_num_batched_tokens` is raised to `max_model_len`, so the engine's
  memory-profiling forward runs the full context in one batch (~10 GiB peak
  at 65k tokens for a 1.7B model), and vLLM additionally reserves KV for one
  max-length request (~7 GiB). Cap to ~2x your real sequence length.
- `limit_mm_per_prompt` — multimodal profiling sizes its dummy batch from
  the per-prompt limits; an unlimited audio limit produced a 168-audio
  (~10 GiB) profiling batch. One audio per prompt is the common case.
- `gpu_memory_utilization` — 0.65 if anything else shares the GPU (see
  below); up to ~0.85 if vLLM has the card to itself.

Known-good reference numbers (Qwen3-ASR-1.7B, fp16, `max_num_seqs=1`):
weights 3.87 GiB; KV ≈ 113 KB/token; profiling/activation peak
≈ 160 KB/token of `max_model_len`; CUDA contexts and misc ≈ 1 GiB.

## Planning memory on 11/12/24 GB cards

vLLM allocates its whole `gpu_memory_utilization` budget up front (weights +
activation workspace + a KV pool that fills the remainder). Everything else
on the GPU must live **outside** that budget:

```
vLLM budget  = util x card VRAM
             = weights + profiling peak + ~1 GiB contexts + KV pool
outside      = your other models + their contexts
```

| | 1080 Ti (11 GB) | Titan X (12 GB) | P40 (24 GB) |
|---|---|---|---|
| vLLM budget @ 0.65 | 7.2 GiB | 7.8 GiB | 15.6 GiB |
| − weights / peak / ctx | ~5.6 GiB | ~5.6 GiB | ~5.6 GiB |
| = KV pool | ~1.6 GiB | ~2.2 GiB | ~10 GiB |
| left for other tenants | ~3.9 GiB | ~4.2 GiB | ~8.4 GiB |

To **co-locate a second model** on the same GPU (e.g. the
Qwen3-ForcedAligner-0.6B at ~1.5 GiB incl. context):

- Load it **after** the vLLM engine finishes initializing, so it doesn't
  disturb vLLM's startup memory profiling (vLLM snapshots GPU usage during
  init and asserts it doesn't change).
- Keep `gpu_memory_utilization` low enough to leave it room; 0.65 works on
  the 11 GB cards with ~1.5 GiB to spare, and gives the second model
  ~3.9 GiB of headroom.
- Note the idle-KV trade-off: with `max_num_seqs=1` and short sequences you
  need < 1 GiB of KV, so a big KV pool is wasted — lower `util` rather than
  fight OOMs on the small cards.

## Audio/multimodal specifics

- No system FFmpeg, and PyAV's bundled libs have mangled sonames, so
  **torchcodec cannot decode anything on the workers**. Decode with
  `soundfile` (WAV/FLAC/OGG/MP3), `librosa`, or PyAV (AAC/M4A/MP4).
- pyannote.audio 4.x reads file *paths* through torchcodec — pass it
  `{"uri": ..., "waveform": tensor, "sample_rate": int}` dicts instead
  (its `Audio()`/`crop()`/`get_duration()` all accept them).
- `import av` before anything that scans for FFmpeg libs does not help —
  the renamed bundles are invisible to SONAME lookups.

## Operations cheat sheet

- Job logs: `curl http://<ray-dashboard>/api/jobs/<submission_id>/logs`.
  GPU-less submitter nodes make vLLM fail with `Device string must not be
  empty` — construct engines only inside GPU actors/tasks.
- Model cache: set `HF_HOME=/data/hf_cache` and forward `HF_TOKEN` through
  Ray `runtime_env`.
- Building anything with CUDA: do it in a devel container outside the
  cluster (`nvidia/cuda:12.2.2-devel-ubuntu22.04` works with the system
  gcc; newer toolchains need gcc-12) and ship the wheel through the
  wheelhouse. Remember: `VLLM_VERSION_OVERRIDE`-style version pinning
  avoids toolchain-suffixed, unresolvable versions.
- vLLM retries engine failures forever inside Ray Data actors — check the
  EngineCore traceback, don't wait out a hang.

## Symptom → fix quick reference

| Symptom | Cause | Fix |
|---|---|---|
| `no kernel image is available for execution on the device` | cu128 torch or official vLLM wheels | cu126 pins + `vllm==0.14.0+pascal` from the wheelhouse |
| `'_OpNamespace' object has no attribute 'flashinfer_rotary_embedding'` | compilation enabled on torch 2.10 + fork | `enforce_eager=True` |
| `No available memory for the cache blocks` | profiling peak ate the budget | cap `max_model_len`, set `limit_mm_per_prompt`, or raise `gpu_memory_utilization` |
| `To serve at least one request with the model's max seq len ...` | KV floor > available | cap `max_model_len` to your workload |
| torchcodec `Could not load this library` / `libavutil.so.NN` | no system FFmpeg | decode with soundfile/librosa/PyAV; waveform dicts for pyannote |
| CUDA extension build fails in a pod | image has no `nvcc` | build in a devel container, install from the wheelhouse |
| torch resolves to a cu128 wheel under uv | first-index strategy | `--index-strategy unsafe-best-match` |
