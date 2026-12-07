from __future__ import annotations

from pathlib import Path

import pytest

from transcription_pipeline.job import cleanup


def test_cleanup_removes_job_directory(tmp_path: Path) -> None:
    root = tmp_path / "jobs"
    target = root / "job-1"
    target.mkdir(parents=True)
    (target / "file.txt").write_text("data")

    cleanup(str(target), str(root))
    assert not target.exists()


def test_cleanup_refuses_paths_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "jobs"
    root.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()

    with pytest.raises(ValueError):
        cleanup(str(outside), str(root))
