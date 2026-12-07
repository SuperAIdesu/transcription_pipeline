from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .artifacts import utc_now

GPU_PACKAGES = (
    "ray[data]==2.56.1",
    "qwen-asr[vllm]>=0.0.6",
    "pyannote-audio>=4.2.0",
    "boto3>=1.44.19",
    "python-dotenv",
    "librosa>=1.0.1",
    "soundfile>=0.14.0",
    "av>=14",
)

CHECK_SCRIPT = """
import av, librosa, soundfile, torch, vllm, qwen_asr, pyannote.audio
print("python", __import__("sys").version.split()[0])
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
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
                *_install_args(wheelhouse),
                *GPU_PACKAGES,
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
                *GPU_PACKAGES,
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
