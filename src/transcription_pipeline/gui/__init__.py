from __future__ import annotations


def main() -> None:
    """Run the local NiceGUI transcription frontend."""
    try:
        from .app import run
    except ImportError as error:
        raise SystemExit(
            "The GUI dependencies are not installed. Run "
            "`uv sync --extra gui` (or install nicegui) and try again. "
            f"({error})"
        ) from error
    run()


__all__ = ["main"]
