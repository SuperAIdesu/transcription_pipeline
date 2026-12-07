from __future__ import annotations

import os

from dotenv import load_dotenv
from nicegui import app, ui

from .components import build_job_view, build_new_job_form
from .session import JobSession, preflight
from .theme import apply_theme

load_dotenv()

SESSION = JobSession()
app.on_shutdown(SESSION.shutdown)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


@ui.page("/")
def index() -> None:
    apply_theme()

    with (
        ui.element("header").classes("app-header w-full"),
        ui.row().classes(
            "w-full max-w-7xl mx-auto items-center justify-between gap-4 px-5 py-4"
        ),
    ):
        with ui.row().classes("items-center gap-3"):
            ui.icon("graphic_eq").classes("text-primary").style("font-size: 2rem")
            with ui.column().classes("gap-0"):
                ui.label("Transcription Pipeline").classes(
                    "text-lg font-semibold leading-tight"
                )
                ui.label("Local speaker-aware transcription console").classes(
                    "text-xs muted"
                )
        with ui.row().classes("items-center gap-2"):
            ui.label("NiceGUI").classes("badge badge-ghost badge-sm")
            ui.label("Tailwind + daisyUI").classes("badge badge-ghost badge-sm")

    with ui.element("main").classes("app-shell"):

        @ui.refreshable
        def content() -> None:
            record = SESSION.record
            if record is None:
                build_new_job_form(SESSION, preflight(), content.refresh)
            else:
                build_job_view(SESSION, record, content.refresh)

        content()

    with (
        ui.element("footer").classes("w-full"),
        ui.row().classes(
            "w-full max-w-7xl mx-auto items-center justify-between gap-2 px-5 py-4 footer-note"
        ),
    ):
        ui.label(
            "Credentials stay in your environment; the browser only talks to this local server."
        )
        ui.label("One job at a time · local or cluster input")


def run() -> None:
    ui.run(
        host=os.getenv("TRANSCRIPTION_GUI_HOST", "127.0.0.1"),
        port=int(os.getenv("TRANSCRIPTION_GUI_PORT", "8080")),
        title="Transcription Pipeline",
        favicon="🎙️",
        dark=False,
        reload=False,
        show=_env_bool("TRANSCRIPTION_GUI_SHOW", True),
    )
