from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

from transcription_pipeline import cli
from transcription_pipeline.config import TranscriptionRequest


class FakeLocalHandle:
    def __init__(self, request: TranscriptionRequest) -> None:
        self.request = request
        self.job_id = request.job_id or "local-job"
        self.wait_calls: list[float | None] = []

    def status_value(self) -> str:
        return "SUCCEEDED"

    def wait(
        self, timeout: float | None = None, poll_interval: float = 0.1
    ) -> str:
        self.wait_calls.append(timeout)
        return "SUCCEEDED"

    def logs(self) -> str:
        return ""

    def fetch(self, local_dir, *, verify: bool = True) -> Path:
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "transcript.txt").write_text("hi", encoding="utf-8")
        return target

    def cleanup(self, *, delete_s3: bool = True, delete_remote: bool = True) -> None:
        pass


class FakeRemoteHandle:
    def __init__(self, request: TranscriptionRequest) -> None:
        self.request = request
        self.job_id = request.job_id or "remote-job"
        self.remote_job_dir = request.job_dir or "remote-dir"

    def wait(self, timeout=None, poll_interval=2.0):
        from ray.job_submission import JobStatus

        return JobStatus.SUCCEEDED

    def logs(self) -> str:
        return ""

    def fetch(self, local_dir, *, verify: bool = True) -> Path:
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def cleanup(self, *, delete_s3: bool = True, delete_remote: bool = True) -> None:
        pass


class StubLocalClient:
    instances: ClassVar[list[StubLocalClient]] = []

    def __init__(self, jobs_root="runs") -> None:
        self.jobs_root = jobs_root
        self.requests: list[TranscriptionRequest] = []
        self.handles: list[FakeLocalHandle] = []
        StubLocalClient.instances.append(self)

    def submit(self, request: TranscriptionRequest) -> FakeLocalHandle:
        self.requests.append(request)
        handle = FakeLocalHandle(request)
        self.handles.append(handle)
        return handle


class StubRayClient:
    instances: ClassVar[list[StubRayClient]] = []

    def __init__(
        self,
        address,
        *,
        remote_root,
        code_dir,
        venv_python,
    ) -> None:
        self.address = address
        self.remote_root = remote_root
        self.code_dir = code_dir
        self.venv_python = venv_python
        self.requests: list[TranscriptionRequest] = []
        StubRayClient.instances.append(self)

    def submit(self, request: TranscriptionRequest) -> FakeRemoteHandle:
        self.requests.append(request)
        return FakeRemoteHandle(request)


@pytest.fixture(autouse=True)
def _reset_instances():
    StubLocalClient.instances = []
    StubRayClient.instances = []
    yield


def _forbidden(*args, **kwargs):
    raise AssertionError("unexpected client selected")


def test_backend_local_selects_local_client(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "LocalTranscriptionClient", StubLocalClient)
    monkeypatch.setattr(cli, "RayTranscriptionClient", _forbidden)
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)

    output_dir = tmp_path / "out"
    code = cli.main(
        ["--backend", "local", str(tmp_path / "a.wav"), "-o", str(output_dir)]
    )

    assert code == 0
    assert len(StubLocalClient.instances) == 1
    request = StubLocalClient.instances[0].requests[0]
    assert request.backend == "local"
    handle = StubLocalClient.instances[0].handles[0]
    assert handle.wait_calls == [None]
    assert (output_dir / "transcript.txt").is_file()


def test_backend_local_passes_timeout_to_wait(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "LocalTranscriptionClient", StubLocalClient)
    monkeypatch.setattr(cli, "RayTranscriptionClient", _forbidden)
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)

    code = cli.main(
        [
            "--backend",
            "local",
            "--timeout",
            "7",
            str(tmp_path / "a.wav"),
            "-o",
            str(tmp_path / "out"),
        ]
    )

    assert code == 0
    handle = StubLocalClient.instances[0].handles[0]
    assert handle.wait_calls == [7.0]


def test_default_backend_is_remote(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "RayTranscriptionClient", StubRayClient)
    monkeypatch.setattr(cli, "LocalTranscriptionClient", _forbidden)
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)

    output_dir = tmp_path / "out"
    code = cli.main([str(tmp_path / "a.wav"), "-o", str(output_dir)])

    assert code == 0
    assert len(StubRayClient.instances) == 1
    request = StubRayClient.instances[0].requests[0]
    assert request.backend == "remote"


def test_backend_env_selects_local(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setattr(cli, "LocalTranscriptionClient", StubLocalClient)
    monkeypatch.setattr(cli, "RayTranscriptionClient", _forbidden)

    code = cli.main(
        [str(tmp_path / "a.wav"), "-o", str(tmp_path / "out")]
    )

    assert code == 0
    assert len(StubLocalClient.instances) == 1
    assert StubLocalClient.instances[0].requests[0].backend == "local"


def test_parser_backend_default_and_env(monkeypatch) -> None:
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)
    assert cli.build_parser().parse_args(["a.wav"]).backend == "remote"

    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    assert cli.build_parser().parse_args(["a.wav"]).backend == "local"


def test_no_wait_rejected_for_local(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(cli, "LocalTranscriptionClient", _forbidden)
    monkeypatch.setattr(cli, "RayTranscriptionClient", _forbidden)
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "--backend",
                "local",
                "--no-wait",
                str(tmp_path / "a.wav"),
                "-o",
                str(tmp_path / "out"),
            ]
        )

    assert excinfo.value.code == 2
    assert "--no-wait" in capsys.readouterr().err
