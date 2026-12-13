# Local GPU backend (AMD Strix Halo / ROCm)

This runbook covers the `local` execution backend: the whole transcription
pipeline runs in-process on the local AMD Strix Halo GPU through vLLM on ROCm,
with no Ray cluster and no S3. It coexists with the default `remote` backend,
which still submits the job to a Ray cluster.

## Overview

`--backend local` (or `TRANSCRIPTION_BACKEND=local`) runs prepare →
diarization → chunking → ASR → assembly entirely in the same Python process on
the local GPU. Outputs are written under `runs/jobs/<job_id>/` and read back
directly, so there is no S3 staging, no presigned URLs, and no Ray job
submission.

The ASR engine is vLLM driven directly; official vLLM has day-0 Qwen3-ASR
support. The default model is unchanged: `Qwen/Qwen3-ASR-1.7B`, selectable with
`--asr-model`.

Local runs are synchronous: `--no-wait` is rejected. The Ray/S3 CLI options
(`--ray-address`, `--venv-python`, `--keep-s3`, `--keep-remote`, and similar)
are ignored in local mode.

## Hardware and software requirements

- AMD Strix Halo APU: Ryzen AI MAX+ 395 / Radeon 8060S, `gfx1151`.
- ROCm >= 7.0.2 (per the vLLM docs).
- Linux x86_64. The lockfile pins a single environment: `linux` x86_64 on
  Python 3.14.
- `gfx1151` is a native ROCm target. Leave `HSA_OVERRIDE_GFX_VERSION`
  **unset**; legacy `11.5.1` overrides can corrupt kernel selection on modern
  ROCm.

## Install

Install the optional `local` extra once:

```bash
uv sync --extra local
```

If you drive local runs from the GUI, install both extras — the GUI alone does
not include the per-architecture GPU kernels:

```bash
uv sync --extra gui --extra local
```

This pulls vLLM (`0.35.0+rocm101`), torch (`2.13.0+rocm10.1.0`), torchaudio,
triton, flash-attn, and the per-arch ROCm device packages from the official
vLLM ROCm wheel index `https://wheels.vllm.ai/rocm/`. Those wheels are wired up
in `pyproject.toml` through `[[tool.uv.index]]` and `tool.uv.sources`; the
default resolution is otherwise untouched. The gfx1151 kernel packages ship
with this extra: a `--extra gui`-only environment has the ROCm torch build but
no kernels for the GPU, so local diarization fails with
`torch.AcceleratorError: CUDA error: invalid kernel file`
(`hipErrorInvalidKernelFile`), and the vLLM engine is absent entirely.

Because uv resolves extras as a union, the single locked environment also
receives the ROCm torch build in the default (non-extra) environment. On this
machine that is the correct build, so no separate environment is required.

vLLM's wheel pins `fastapi[standard]<0.137` for its own (unused here) OpenAI
server. The project overrides this to `fastapi>=0.165.2` so NiceGUI and vLLM
coexist. Only vLLM's offline `LLM` engine is used, never its server.

If the ASR model is gated, set `HF_TOKEN` (the client still reads it from the
environment or `.env`).

## Quickstart

### CLI

```bash
# Remote backend (default)
transcription-pipeline ./meeting.mp3 -o runs/meeting

# Local backend, in-process on this machine
transcription-pipeline ./meeting.mp3 --backend local -o runs/meeting
```

Outputs are written under `runs/jobs/<id>/` and fetched directly from disk.

### GUI

For local runs, install both extras and launch:

```bash
uv sync --extra gui --extra local
uv run --extra gui transcription-gui
```

A `--extra gui`-only sync is enough only for remote jobs; selecting the local
backend there crashes at diarization with `hipErrorInvalidKernelFile` because
the gfx1151 kernel packages are missing.

In the new-job form, the **Execution backend** select in the Connection section
switches between remote and local. Local mode disables the Ray/S3 fields and
runs a local GPU preflight instead of the cluster checks. `TRANSCRIPTION_BACKEND`
sets the default selection.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `TRANSCRIPTION_BACKEND` | `remote` | Backend used when `--backend` is not passed: `remote` or `local`. |
| `VLLM_ROCM_USE_AITER` | `0` | Disables AITER kernels, which target `gfx942`/`gfx950` only. |
| `VLLM_ATTENTION_BACKEND` | `TRITON_ATTN` | `gfx1151` has no flash-attention support, so the Triton attention backend is used. |
| `VLLM_WORKER_MULTIPROC_METHOD` | `spawn` | vLLM's default `fork` cannot re-initialize CUDA/HIP in a subprocess after the parent has touched the GPU. |
| `HF_TOKEN` | unset | Token for gated Hugging Face model downloads. |

The backend sets `VLLM_ROCM_USE_AITER`, `VLLM_ATTENTION_BACKEND`, and
`VLLM_WORKER_MULTIPROC_METHOD` as conservative defaults before engine
construction. All are user-overridable.
The engine also runs with `enforce_eager=True`, `max_num_seqs=1`,
`max_model_len=4096`, and `limit_mm_per_prompt={"audio": 1}` — the same
conservative constraints used for the remote Pascal fleet, which also mitigate
known `gfx1151` V1-engine instability (vLLM issue #32180).

## Unified-memory tuning

On an APU the GPU allocates from the GTT pool, and `--gpu-memory-utilization`
is a fraction of that pool (default `0.65`).

For large budgets on 128 GB boxes, the kernel parameters may need raising.
Add the following to the kernel command line (GRUB) and reboot:

```text
iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

This is only needed if vLLM reports allocation failures. On smaller boxes,
lower `--gpu-memory-utilization` instead.

## Known limitations

- **Segment-level alignment only.** Word-level alignment is not available on
  the local backend; output uses `alignment="segment"`. The `qwen-asr` 0.0.6
  package (which provides the forced aligner) pins `transformers==4.57.6`,
  which is incompatible with vLLM >= 0.35 (which needs `transformers >= 5.16`),
  so it cannot be installed alongside the local stack. The remote backend keeps
  word-level alignment through the cluster venv. Local runs log a warning when
  alignment is requested.
- **No FP8.** FP8 is not supported on this GPU/ROCm stack; run the default
  BF16/FP16 weights.
- **No flash attention.** `gfx1151` has no flash-attention support, so the
  backend selects `TRITON_ATTN`.

Cluster-side behavior is unchanged: the remote backend's ASR stack (`qwen-asr`,
`vllm-pascal`, `torch` cu126) is still installed by
`transcription-pipeline-setup-env` on the cluster. `qwen-asr` is no longer a
client-side dependency.

## Testing on the host

Integration tests load model weights and are excluded from normal runs by the
`addopts = "-m 'not integration'"` setting in `pyproject.toml`; they are gated
behind the `integration` marker.

Run them directly on the Strix Halo host. The vLLM ROCm pip wheels bundle their
own ROCm 10.1 userspace (the `rocm-sdk` pip packages) and are self-contained;
only the kernel driver (`amdgpu` and `/dev/kfd`) must be present. No system
ROCm install is required.

```bash
uv sync --extra local
.venv/bin/python -m pytest -m integration
# or: uv run python -m pytest -m integration
```

The smoke test is verified on `gfx1151` with `Qwen/Qwen3-ASR-0.6B`.

Do **not** run this inside a container that has a system ROCm install (such as
the `rocm/dev-ubuntu-24.04:7.14.1-full` image). Its ROCm 7.14 libraries are
registered with `ldconfig` and shadow the bundled ones, so loading the bundled
`libamdhip64.so.7` fails with `undefined symbol:
hsa_amd_interop_map_buffer_with_size, version ROCR_1`. If container isolation
is still desired, use a plain container without a system ROCm install — one
that does not register ROCm libraries in `ldconfig`, e.g. a stock Ubuntu
distrobox.

## Troubleshooting

- **`CUDA error: invalid kernel file` / `hipErrorInvalidKernelFile`.** The
  environment was synced without the `local` extra, so the gfx1151 device
  packages are missing. Run `uv sync --extra gui --extra local`.
- **V1 engine crash / instability on `gfx1151`.** The backend already sets
  `enforce_eager=True`, `max_num_seqs=1`, and `max_model_len=4096`, which
  mitigate the known V1-engine instability. Do not re-enable CUDA graphs or
  bump the batch size unless you have verified stability.
- **Out of memory.** The GPU allocates from the GTT pool. Lower
  `--gpu-memory-utilization` (below the `0.65` default) on smaller boxes, or
  raise the GTT limits as described in [Unified-memory tuning](#unified-memory-tuning)
  on large boxes.
- **Allocation failures despite free system RAM.** This usually means the GTT
  pool or TTM page limit is too small; apply the GRUB parameters above and
  reboot.
- **`HSA_OVERRIDE_GFX_VERSION` warning or corrupted kernels.** `gfx1151` is a
  native ROCm target. Unset `HSA_OVERRIDE_GFX_VERSION`; legacy `11.5.1`
  overrides are for older ROCm and can break kernel selection here.
- **AITER errors.** AITER kernels only support `gfx942`/`gfx950`. Keep
  `VLLM_ROCM_USE_AITER=0` (the default).
