from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .artifacts import utc_now

# The Ray worker image (rayproject/ray:2.56.1-py312-gpu) is CUDA 12.1 and the
# cluster GPUs are Pascal (sm_61). PyPI's default torch wheels are built for
# CUDA 12.8+ and no longer ship pre-Volta kernels, and every official vLLM
# wheel requires compute capability 7.0+. The worker environment therefore
# has to come from the last Pascal-capable sources:
#
#   * torch 2.10.0+cu126 wheels: cu126 is the last torch wheel line that
#     still carries sm_6x kernels. The bundled CUDA 12.6 runtime works on
#     the CUDA 12.1 image through CUDA minor-version compatibility
#     (driver >= 525.60.13, which Pascal cards still have).
#   * vLLM from the uaysk/vllm-pascal fork (pinned in
#     scripts/build_vllm_pascal_wheel.sh), which adds pre-Volta attention
#     backends and is validated with Qwen3-ASR on Tesla P40. The fork only
#     exists as a source tree, so its wheel must be built once with that
#     script and passed to this setup through --wheelhouse.
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu126"
TORCH_PACKAGES = (
    "torch==2.10.0+cu126",
    "torchvision==0.25.0+cu126",
    "torchaudio==2.10.0+cu126",
)
VLLM_PASCAL_SPEC = "vllm==0.14.0+pascal"
VLLM_PASCAL_COMMIT = "36e14f2c10081d020c4b372884ad67345804c6b7"

GPU_PACKAGES = (
    "ray[data]==2.56.1",
    # No [vllm] extra: it pins the official vllm, whose wheels have no sm_61
    # kernels. vLLM itself comes from the Pascal fork wheel in the wheelhouse.
    "qwen-asr>=0.0.6",
    "pyannote-audio>=4.2.0",
    # torchcodec >=0.14 wheels link against CUDA 13 and cannot load next to
    # the cu126 torch stack. 0.13.0 is the last CUDA-12-compatible line; it
    # still cannot decode on the workers (no system ffmpeg in the ray image),
    # which is why the diarization stage feeds pyannote preloaded waveforms.
    "torchcodec==0.13.0",
    "boto3>=1.44.19",
    "python-dotenv",
    "librosa>=1.0.1",
    "soundfile>=0.14.0",
    "av>=14",
    VLLM_PASCAL_SPEC,
)

CHECK_SCRIPT = """
import av, librosa, soundfile, torch, vllm, qwen_asr, pyannote.audio
print("python", __import__("sys").version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
archs = torch.cuda.get_arch_list()
print("torch cuda archs", archs)
if not any(a in archs for a in ("sm_60", "sm_61", "compute_60", "compute_61")):
    raise SystemExit(
        f"torch {torch.__version__} has no Pascal (sm_6x) kernels: {archs}"
    )
print("vllm", vllm.__version__)
print("librosa", librosa.__version__)
print("soundfile", soundfile.__version__)
print("av", av.__version__)
print("qwen_asr", qwen_asr.__version__ if hasattr(qwen_asr, "__version__") else "ok")
print("pyannote", "ok")
"""


def _run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def _venv_python(dest: Path) -> Path:
    return dest / "bin" / "python"


def _install_args(wheelhouse: str | None) -> list[str]:
    args: list[str] = []
    if wheelhouse:
        args.extend(["--find-links", wheelhouse])
    return args


def _validate_wheelhouse(wheelhouse: str | None) -> None:
    """Fail fast if the Pascal vLLM fork wheel is missing.

    The fork is only published as a source tree, so its wheel has to be
    built once (scripts/build_vllm_pascal_wheel.sh) and supplied through
    --wheelhouse; without it the resolver would pull the official vLLM
    wheel, which has no sm_61 kernels.
    """
    if not wheelhouse:
        raise RuntimeError(
            "--wheelhouse is required: the Pascal (sm_61) vLLM fork is not "
            "on PyPI. Build its wheel with scripts/build_vllm_pascal_wheel.sh "
            "and pass the wheelhouse directory."
        )
    wheelhouse_path = Path(wheelhouse).expanduser()
    if not wheelhouse_path.is_dir() or not any(
        wheelhouse_path.glob("vllm-0.14.0+pascal-*.whl")
    ):
        raise RuntimeError(
            f"No vllm-0.14.0+pascal-*.whl found in {wheelhouse_path}. "
            "Build it with scripts/build_vllm_pascal_wheel.sh first."
        )


def _install_environment(
    dest: Path,
    *,
    python: str,
    wheelhouse: str | None,
    cache_dir: str | Path | None,
    link_mode: str,
) -> None:
    cache = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir
        else dest.parent / "uv-cache"
    )
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Keep the UV cache on the same filesystem as the venv. Otherwise UV has
    # to copy every installed file from the local cache to NFS.
    env["UV_CACHE_DIR"] = str(cache)
    env["UV_LINK_MODE"] = link_mode

    # The +cu126 torch wheels only exist on the PyTorch index, so it has to
    # be added on top of PyPI. Never make it the primary index: it shadows a
    # few PyPI packages with stale versions.
    index_args = ["--extra-index-url", TORCH_INDEX_URL]
    packages = [*TORCH_PACKAGES, *GPU_PACKAGES]

    uv = shutil.which("uv")
    if uv:
        _run(
            [
                uv,
                "venv",
                "--no-project",
                "--system-site-packages",
                "--python",
                python,
                str(dest),
            ],
            env=env,
        )
        print(
            f"Installing into {dest} using cache {cache} (link mode: {link_mode})",
            flush=True,
        )
        _run(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(_venv_python(dest)),
                # Consider every index, otherwise the first index that has
                # torch (PyPI) wins and the +cu126 wheels are never picked.
                "--index-strategy",
                "unsafe-best-match",
                *index_args,
                *_install_args(wheelhouse),
                *packages,
            ],
            env=env,
        )
    else:
        _run([python, "-m", "venv", "--system-site-packages", str(dest)], env=env)
        _run(
            [str(_venv_python(dest)), "-m", "pip", "install", "--upgrade", "pip"],
            env=env,
        )
        _run(
            [
                str(_venv_python(dest)),
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                *index_args,
                *_install_args(wheelhouse),
                *packages,
            ],
            env=env,
        )


def build_environment(
    dest: Path,
    *,
    python: str,
    force: bool,
    reuse: bool,
    wheelhouse: str | None,
    check: bool,
    cache_dir: str | Path | None,
    link_mode: str,
) -> Path:
    dest = dest.expanduser().resolve()
    if force and reuse:
        raise ValueError("--force and --reuse are mutually exclusive")
    dest.parent.mkdir(parents=True, exist_ok=True)

    reused = False
    if dest.exists():
        if force:
            shutil.rmtree(dest)
        elif reuse:
            if not _venv_python(dest).is_file():
                raise RuntimeError(
                    f"Cannot reuse {dest}: {_venv_python(dest)} is missing"
                )
            reused = True
            print(f"Reusing existing environment at {dest}", flush=True)
        else:
            raise RuntimeError(
                f"Environment already exists: {dest}. "
                "Use --reuse to validate it or --force to rebuild."
            )

    if not reused:
        _install_environment(
            dest,
            python=python,
            wheelhouse=wheelhouse,
            cache_dir=cache_dir,
            link_mode=link_mode,
        )

    # Workers run as the same user in this KubeRay image. A recursive chmod
    # over an NFS venv is extremely slow, so only normalize the top-level
    # directories. Files installed by uv already have normal read/execute bits.
    for path in (dest, dest / "bin", dest / "lib"):
        if path.exists():
            path.chmod(0o755)

    metadata = {
        "created_at": utc_now(),
        "python": python,
        "dest": str(dest),
        "packages": list(GPU_PACKAGES),
        "wheelhouse": wheelhouse,
        "reused": reused,
    }
    (dest / "transcription_environment.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    if check:
        _run([str(_venv_python(dest)), "-c", CHECK_SCRIPT])
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="transcription-pipeline-setup-env",
        description="Build the shared Python environment on /data for Ray workers.",
    )
    parser.add_argument("--dest", required=True, help="Environment path on /data")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Base Python used to create the venv (default: current interpreter)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--force", action="store_true", help="Replace an existing env")
    mode.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse an existing venv and only run post-install checks",
    )
    parser.add_argument(
        "--wheelhouse",
        help="Optional local wheel directory used with --find-links",
    )
    parser.add_argument(
        "--cache-dir",
        help="UV cache directory (default: <dest-parent>/uv-cache)",
    )
    parser.add_argument(
        "--link-mode",
        choices=("hardlink", "copy", "clone", "symlink"),
        default="hardlink",
        help="UV install link mode (default: hardlink; use copy if NFS refuses links)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Import torch/vllm/librosa/PyAV after installation",
    )
    args = parser.parse_args(argv)

    try:
        dest = build_environment(
            Path(args.dest),
            python=args.python,
            force=args.force,
            reuse=args.reuse,
            wheelhouse=args.wheelhouse,
            check=args.check,
            cache_dir=args.cache_dir,
            link_mode=args.link_mode,
        )
    except Exception as error:  # noqa: BLE001
        print(f"Environment setup failed: {error}", file=sys.stderr)
        return 1
    print(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
