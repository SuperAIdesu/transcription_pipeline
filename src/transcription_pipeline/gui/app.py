from __future__ import annotations

import os

from dotenv import load_dotenv
from nicegui import app, ui

from .job_view import build_job_view
from .new_job import build_new_job_form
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

    with ui.element("header").classes("navbar w-full bg-base-100 border-b border-base-300"):
        with ui.row().classes(
            "w-full max-w-5xl mx-auto items-center justify-between gap-4 px-4 py-3"
        ):
            with ui.row().classes("items-center gap-3"):
                with ui.element("div").classes(
                    "flex items-center justify-center w-10 h-10 rounded-xl bg-primary/10"
                ):
                    ui.icon("graphic_eq").classes("text-primary").style(
                        "font-size: 1.4rem"
                    )
                ui.label("Transcription").classes("text-lg font-semibold")

    with ui.element("main").classes(
        "w-full max-w-5xl mx-auto px-4 py-6 flex flex-col gap-4"
    ):

        @ui.refreshable
        def content() -> None:
            record = SESSION.record
            if record is None:
                build_new_job_form(SESSION, preflight(), content.refresh)
            else:
                build_job_view(SESSION, record, content.refresh)

        content()


def run() -> None:
    ui.run(
        host=os.getenv("TRANSCRIPTION_GUI_HOST", "127.0.0.1"),
        port=int(os.getenv("TRANSCRIPTION_GUI_PORT", "8080")),
        title="Transcription",
        favicon="🎙️",
        dark=False,
        reload=False,
        show=_env_bool("TRANSCRIPTION_GUI_SHOW", True),
    )
