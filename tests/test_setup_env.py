from __future__ import annotations

from pathlib import Path

import pytest

from transcription_pipeline.setup_env import build_environment


def test_setup_env_refuses_existing_directory_without_force(tmp_path: Path) -> None:
    destination = tmp_path / "venv"
    destination.mkdir()

    with pytest.raises(RuntimeError):
        build_environment(
            destination,
            python="python",
            force=False,
            reuse=False,
            wheelhouse=None,
            check=False,
            cache_dir=None,
            link_mode="hardlink",
        )


def test_setup_env_reuse_requires_a_venv_python(tmp_path: Path) -> None:
    destination = tmp_path / "venv"
    destination.mkdir()

    with pytest.raises(RuntimeError):
        build_environment(
            destination,
            python="python",
            force=False,
            reuse=True,
            wheelhouse=None,
            check=False,
            cache_dir=None,
            link_mode="hardlink",
        )


def test_setup_env_force_and_reuse_are_exclusive(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_environment(
            tmp_path / "venv",
            python="python",
            force=True,
            reuse=True,
            wheelhouse=None,
            check=False,
            cache_dir=None,
            link_mode="hardlink",
        )
