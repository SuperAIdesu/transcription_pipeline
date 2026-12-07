from __future__ import annotations

from .client import JobHandle, RayTranscriptionClient
from .config import TranscriptionRequest


def main() -> None:
    from .cli import main as cli_main

    raise SystemExit(cli_main())


__all__ = [
    "JobHandle",
    "RayTranscriptionClient",
    "TranscriptionRequest",
    "main",
]
