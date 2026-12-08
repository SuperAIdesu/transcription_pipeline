#!/usr/bin/env bash
# Build the Pascal (sm_61) vLLM wheel for the worker environment.
#
# Official vLLM wheels require compute capability 7.0+, and PyPI's default
# torch wheels no longer ship pre-Volta kernels, so the transcription
# pipeline installs vLLM from the uaysk/vllm-pascal fork instead
# (https://github.com/uaysk/vllm-pascal). The fork is only published as a
# source tree, and the Ray worker image (rayproject/ray:2.56.1-py312-gpu)
# has no CUDA toolkit, so the wheel has to be built once outside the
# cluster and passed to transcription-pipeline-setup-env through --wheelhouse.
#
# Usage:
#   scripts/build_vllm_pascal_wheel.sh [wheelhouse-dir]
#
# Requirements: docker (or podman via DOCKER=docker podman), internet
# access, and roughly 40 GB of free disk for the build tree.
#
# The build runs in a CUDA 12.2 devel container (the toolchain the fork was
# validated with) and targets TORCH_CUDA_ARCH_LIST=6.1, so no Pascal GPU is
# needed to build it. The resulting wheel links against the torch
# 2.10.0+cu126 stack that setup_env.py installs; keep TORCH_SPEC in sync
# with TORCH_PACKAGES there.
set -euo pipefail

# Keep in sync with VLLM_PASCAL_COMMIT / VLLM_PASCAL_SPEC / TORCH_PACKAGES
# in src/transcription_pipeline/setup_env.py.
: "${VLLM_PASCAL_COMMIT:=36e14f2c10081d020c4b372884ad67345804c6b7}"
: "${VLLM_PASCAL_VERSION:=0.14.0+pascal}"
: "${TORCH_SPEC:=torch==2.10.0+cu126 torchvision==0.25.0+cu126 torchaudio==2.10.0+cu126}"
: "${BUILDER_IMAGE:=nvidia/cuda:12.2.2-devel-ubuntu22.04}"
: "${DOCKER:=docker}"
: "${MAX_JOBS:=$(nproc)}"

WHEELHOUSE="${1:-wheelhouse}"
mkdir -p "$WHEELHOUSE"
WHEELHOUSE=$(cd "$WHEELHOUSE" && pwd)

# Export so `docker run -e VAR` forwards them into the build container.
export VLLM_PASCAL_COMMIT VLLM_PASCAL_VERSION TORCH_SPEC MAX_JOBS

"$DOCKER" run --rm -i \
    -e VLLM_PASCAL_COMMIT \
    -e VLLM_PASCAL_VERSION \
    -e TORCH_SPEC \
    -e MAX_JOBS \
    -v "$WHEELHOUSE":/wheelhouse \
    "$BUILDER_IMAGE" \
    bash -euo pipefail <<'BUILD'
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl git ca-certificates >/dev/null

# Ubuntu 22.04's apt has no python3.12, so provision it with uv instead
# (also matches the tool the pipeline itself uses).
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH=/root/.local/bin:$PATH
uv venv --python 3.12 --seed /venv

# Build tools from the fork's requirements/build.txt. torch is installed
# separately (below) because the pinned version is the +cu126 Pascal build.
/venv/bin/pip install \
    "setuptools>=77,<81" wheel "setuptools-scm>=8" "packaging>=24.2" \
    "cmake>=3.26.1" ninja "jinja2>=3.1.6" regex \
    "protobuf>=5.29.6" "grpcio-tools==1.78.0"

/venv/bin/pip install --index-url https://download.pytorch.org/whl/cu126 $TORCH_SPEC

# setup.py looks up cmake/ninja on PATH (the fork's README assumes an
# activated venv); pip-installed tools live in /venv/bin.
export PATH=/venv/bin:$PATH

git clone https://github.com/uaysk/vllm-pascal.git /src
git -C /src checkout "$VLLM_PASCAL_COMMIT"
cd /src

export VLLM_TARGET_DEVICE=cuda
export TORCH_CUDA_ARCH_LIST="6.1"
# Pin the wheel version. The fork's get_vllm_version() would otherwise
# derive a tagless fallback like 0.1.dev1+g<sha> and append a .cu<toolkit>
# suffix, which would not match the vllm==0.14.0+pascal pin in setup_env.
# VLLM_VERSION_OVERRIDE is the fork's supported way to fix the version.
export VLLM_VERSION_OVERRIDE="$VLLM_PASCAL_VERSION"
# TORCH_CUDA_ARCH_LIST=6.1 also makes setup.py drop vllm-flash-attn, which
# has no Pascal kernels. --no-build-isolation builds against the torch
# installed above instead of resolving the fork's build requirements.
/venv/bin/pip wheel . --no-build-isolation --no-deps -w /wheelhouse
BUILD

echo
echo "Wheelhouse $WHEELHOUSE now contains:"
ls -la "$WHEELHOUSE"
if ! ls "$WHEELHOUSE"/vllm-"$VLLM_PASCAL_VERSION"-*.whl >/dev/null 2>&1; then
    echo "ERROR: expected vllm-$VLLM_PASCAL_VERSION-*.whl but it was not produced." >&2
    echo "The version pin is exported as VLLM_VERSION_OVERRIDE; if the fork changed" >&2
    echo "its version handling, inspect the build log above." >&2
    exit 1
fi
echo "OK: $(ls "$WHEELHOUSE"/vllm-"$VLLM_PASCAL_VERSION"-*.whl)"
