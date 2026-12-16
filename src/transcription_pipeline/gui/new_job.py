"""The new-job submission form: file upload, basic options, and hidden advanced settings."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from nicegui import events, ui

from ..config import LANGUAGE_ALIASES, OUTPUT_FORMATS
from ..hotwords import parse_hotwords
from .forms import (
    JobDraft,
    default_backend,
    is_nonempty_dir,
    request_defaults,
)
from .session import (
    ConnectionSettings,
    JobSession,
    Preflight,
)

LANGUAGES = sorted({value for value in LANGUAGE_ALIASES.values()})
ACCEPT_AUDIO = 'audio/*,.mp3,.wav,.m4a,.flac'
BACKEND_OPTIONS = {
    "remote": "Ray cluster (remote)",
    "local": "Local GPU (this machine)",
}


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    parsed = float(value)
    if not parsed.is_integer():
        raise RuntimeError("This field must be a whole number.")
    return int(parsed)


def _format_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def _status_line(label: str, value: str, *, ok: bool) -> None:
    with ui.row().classes("items-center gap-2 w-full"):
        ui.icon("check_circle" if ok else "warning").classes(
            "text-success" if ok else "text-warning"
        ).style("font-size: 1rem")
        ui.label(label).classes("text-xs muted w-20 shrink-0")
        ui.label(value).classes("text-xs break-all")


async def _confirm_replace(path: Path) -> bool:
    with ui.dialog() as dialog, ui.card().classes("sheet p-6 max-w-md"):
        ui.label("Replace existing files?").classes("text-lg font-semibold")
        ui.label(
            f"The output directory already contains files:\n{path}\n\n"
            "Starting the job will remove them before the new results are downloaded."
        ).classes("text-sm whitespace-pre-wrap break-all muted")
        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button(
                "Cancel", on_click=lambda: dialog.submit(False), color=None
            ).props("flat no-caps").classes("btn btn-ghost")
            ui.button(
                "Replace and start",
                on_click=lambda: dialog.submit(True),
                color=None,
            ).props("unelevated no-caps").classes("btn btn-error")
    try:
        return bool(await dialog)
    finally:
        dialog.delete()


def build_new_job_form(
    session: JobSession,
    preflight: Preflight,
    refresh: Callable[[], None],
) -> None:
    defaults = request_defaults()
    connection_defaults = ConnectionSettings.from_env()

    with ui.column().classes("w-full max-w-xl mx-auto gap-4"):
        ui.label("New transcription").classes("text-xl font-semibold tracking-tight")

        warning_box = ui.column().classes("w-full gap-2")

        with ui.element("section").classes(
            "sheet p-5 sm:p-7 w-full flex flex-col gap-5"
        ):
            source_box = ui.column().classes("w-full gap-2")

            state: dict[str, Any] = {
                "mode": "upload",  # "upload" | "path"
                "staged": None,  # {"path": Path, "name": str, "size": int} | None
                "error": None,  # str | None
                "cluster_path": "",
            }
            fields: dict[str, Any] = {}
            staging_dir = Path(tempfile.mkdtemp(prefix="transcription-gui-upload-"))

            def discard_staged() -> None:
                staged = state["staged"]
                if staged is None:
                    return
                state["staged"] = None
                with suppress(OSError):
                    Path(staged["path"]).unlink(missing_ok=True)

            def toggle_mode() -> None:
                if state["mode"] == "path":
                    state["cluster_path"] = str(
                        fields["cluster"].value or ""
                    ).strip()
                state["mode"] = "path" if state["mode"] == "upload" else "upload"
                render_source()

            async def handle_upload(e: events.UploadEventArguments) -> None:
                safe_name = Path(e.file.name).name or f"upload-{uuid4().hex}"
                target = staging_dir / f"{uuid4().hex}-{safe_name}"
                try:
                    await e.file.save(target)
                except Exception as error:  # noqa: BLE001 - shown inline
                    with suppress(OSError):
                        target.unlink(missing_ok=True)
                    discard_staged()
                    state["error"] = str(error)
                    render_source()
                    return
                discard_staged()
                state["error"] = None
                state["staged"] = {
                    "path": target,
                    "name": safe_name,
                    "size": e.file.size(),
                }
                render_source()

            def handle_rejected() -> None:
                state["error"] = "Only audio files are supported."
                render_source()

            def render_source() -> None:
                source_box.clear()
                with source_box:
                    if state["mode"] == "path":
                        fields["cluster"] = (
                            ui.input(
                                "Cluster path",
                                value=state["cluster_path"] or None,
                                placeholder="/data/inputs/meeting.mp3",
                            )
                            .props("outlined dense")
                            .classes("w-full mono")
                        )
                    elif state["staged"] is not None:
                        staged = state["staged"]
                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                            with ui.element("div").classes("file-chip flex-1 min-w-0"):
                                ui.icon("audio_file").classes("muted shrink-0")
                                ui.label(str(staged["name"])).classes(
                                    "text-sm truncate flex-1 min-w-0"
                                )
                                ui.label(_format_size(int(staged["size"]))).classes(
                                    "text-xs muted shrink-0"
                                )
                                ui.button(
                                    icon="close",
                                    color=None,
                                    on_click=lambda: (discard_staged(), render_source()),
                                ).props("flat no-caps round dense").classes(
                                    "btn btn-ghost btn-xs shrink-0"
                                )
                            ui.button(
                                "Replace file",
                                color=None,
                                on_click=lambda: (discard_staged(), render_source()),
                            ).props("flat no-caps").classes(
                                "btn btn-ghost btn-xs shrink-0"
                            )
                    else:
                        uploader = (
                            ui.upload(
                                auto_upload=True,
                                on_upload=handle_upload,
                                on_rejected=handle_rejected,
                            )
                            .props(f'accept="{ACCEPT_AUDIO}" flat no-thumbnails hide-upload-btn')
                            .classes("dropzone")
                        )
                        with (
                            uploader.add_slot("list"),
                            ui.column().classes("items-center gap-3 w-full"),
                        ):
                            with ui.element("div").classes("eq eq--static eq--lg"):
                                for _ in range(5):
                                    ui.element("span")
                            ui.label("Drop audio or browse").classes(
                                "text-sm muted"
                            )
                    ui.button(
                        "Use a cluster path instead"
                        if state["mode"] == "upload"
                        else "Browse a file instead",
                        color=None,
                        on_click=toggle_mode,
                    ).props("flat no-caps").classes("link-quiet self-start")
                    if state["error"]:
                        with ui.element("div").classes("alert alert-error"):
                            ui.icon("error")
                            ui.label(state["error"]).classes("text-sm break-all")

            render_source()

            ui.element("div").classes("sheet-divider")

            with ui.element("div").classes("grid grid-cols-1 sm:grid-cols-2 gap-3"):
                language = (
                    ui.select(
                        options=["Auto", *LANGUAGES],
                        value="Auto",
                        label="Language",
                    )
                    .props("outlined dense")
                    .classes("w-full")
                )
                hotwords = (
                    ui.input("Hotwords", placeholder="Nvidia, Blackwell")
                    .props("outlined dense")
                    .classes("w-full")
                )

            ui.element("div").classes("sheet-divider")

            with ui.element("details").classes("collapse collapse-arrow w-full"):
                with ui.element("summary").classes(
                    "collapse-title px-0 py-2 text-sm font-semibold"
                ):
                    ui.label("Advanced options")
                with ui.element("div").classes("collapse-content px-0"):
                    with ui.element("div").classes(
                        "grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2"
                    ):
                        start = (
                            ui.number(
                                "Start (seconds)",
                                value=None,
                                min=0,
                                step=0.1,
                                format="%.2f",
                            )
                            .props("outlined dense clearable")
                            .classes("w-full")
                        )
                        start.tooltip(
                            "Skip the beginning of the file. Leave blank to start "
                            "at 0."
                        )
                        duration = (
                            ui.number(
                                "Duration (seconds)",
                                value=None,
                                min=0.1,
                                step=0.1,
                                format="%.2f",
                            )
                            .props("outlined dense clearable")
                            .classes("w-full")
                        )
                        duration.tooltip(
                            "Transcribe only this many seconds from the start "
                            "offset. Leave blank for the whole file."
                        )
                        num_speakers = (
                            ui.number(
                                "Speaker number hint",
                                value=None,
                                step=1,
                                min=1,
                                precision=0,
                            )
                            .props("outlined dense clearable")
                            .classes("w-full")
                        )
                        num_speakers.tooltip(
                            "Optional. Helps diarization when the number of "
                            "speakers is known."
                        )
                        output_dir = (
                            ui.input(
                                "Local output directory",
                                placeholder="default: runs/<input stem>",
                            )
                            .props("outlined dense")
                            .classes("w-full")
                        )
                    with ui.column().classes("w-full gap-1 pt-3"):
                        ui.label("Output formats").classes("text-xs muted")
                        with ui.element("div").classes(
                            "grid grid-cols-2 gap-x-3 gap-y-1"
                        ):
                            format_checks = {
                                fmt: ui.checkbox(fmt, value=True).props("dense")
                                for fmt in OUTPUT_FORMATS
                                if fmt != "json"
                            }
                        ui.label(
                            "JSON is always included for the in-app viewer."
                        ).classes("text-xs muted")
                    align = ui.switch(
                        "Word-level alignment", value=bool(defaults["align"])
                    ).props("dense")

            with ui.element("details").classes("collapse collapse-arrow w-full"):
                with ui.element("summary").classes(
                    "collapse-title px-0 py-2 text-sm font-semibold"
                ):
                    ui.label("Connection")
                with ui.element("div").classes("collapse-content px-0"):
                    with ui.column().classes("w-full gap-1 pt-2 pb-1"):
                        backend_select = (
                            ui.select(
                                options=BACKEND_OPTIONS,
                                value=default_backend(),
                                label="Execution backend",
                            )
                            .props("outlined dense")
                            .classes("w-full")
                        )
                        backend_select.tooltip(
                            "Remote submits the job to the Ray cluster. Local runs "
                            "the whole pipeline in-process on this machine's GPU."
                        )
                    with ui.element("div").classes(
                        "grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2"
                    ):
                        ray_address = (
                            ui.input("Ray address", value=connection_defaults.ray_address)
                            .props("outlined dense")
                            .classes("w-full")
                        )
                        remote_root = (
                            ui.input("Remote root", value=connection_defaults.remote_root)
                            .props("outlined dense")
                            .classes("w-full")
                        )
                        code_dir = (
                            ui.input(
                                "Code directory",
                                value=connection_defaults.code_dir or "",
                                placeholder="auto-detect",
                            )
                            .props("outlined dense")
                            .classes("w-full")
                        )
                        python_executable = (
                            ui.input(
                                "Driver Python fallback",
                                value=connection_defaults.python_executable,
                            )
                            .props("outlined dense")
                            .classes("w-full")
                        )
                        venv_python = (
                            ui.input(
                                "Shared venv Python",
                                value=connection_defaults.venv_python or "",
                                placeholder="/data/venvs/transcription-2.56.1/bin/python",
                            )
                            .props("outlined dense")
                            .classes("w-full")
                        )
                    remote_inputs = (
                        ray_address,
                        remote_root,
                        code_dir,
                        python_executable,
                        venv_python,
                    )
                    with ui.row().classes("w-full gap-x-6 gap-y-1 pt-3 flex-wrap"):
                        with ui.column().classes("grow gap-1") as remote_status:
                            _status_line(
                                "S3",
                                preflight.s3_detail,
                                ok=preflight.s3_configured,
                            )
                            _status_line(
                                "Ray package",
                                "available" if preflight.ray_available else "missing",
                                ok=preflight.ray_available,
                            )
                            _status_line(
                                "Code dir",
                                preflight.detected_code_dir or "use auto-detect",
                                ok=preflight.detected_code_dir is not None,
                            )
                            _status_line(
                                "Worker venv",
                                preflight.venv_python or "not set",
                                ok=bool(preflight.venv_python),
                            )
                        with ui.column().classes("grow gap-1") as local_status:
                            _status_line(
                                "Local GPU",
                                preflight.local_detail,
                                ok=preflight.local_available,
                            )
                        with ui.column().classes("grow gap-1"):
                            _status_line(
                                "HF token",
                                "set" if preflight.hf_token else "not set",
                                ok=preflight.hf_token,
                            )

            ui.element("div").classes("sheet-divider")

            with ui.row().classes("w-full items-center justify-end"):
                submit = (
                    ui.button("Transcribe", color=None, on_click=lambda: _submit())
                    .props("unelevated no-caps")
                    .classes("btn btn-neutral w-full sm:w-auto")
                )
            submit_hint = ui.label("").classes("text-xs muted w-full text-right")

            def render_warnings() -> None:
                warnings = preflight.warnings_for(
                    str(backend_select.value or "remote")
                )
                blocking = [
                    warning
                    for warning in warnings
                    if not warning.startswith("HF_TOKEN")
                ]
                hf_warning = next(
                    (warning for warning in warnings if warning.startswith("HF_TOKEN")),
                    None,
                )
                warning_box.clear()
                with warning_box:
                    if blocking:
                        with ui.element("div").classes("alert alert-error"):
                            ui.icon("error")
                            with ui.column().classes("gap-0"):
                                for warning in blocking:
                                    ui.label(warning).classes("text-sm")
                    if hf_warning:
                        with ui.element("div").classes("alert alert-warning"):
                            ui.icon("warning")
                            ui.label(hf_warning).classes("text-sm")

            def sync_backend() -> None:
                backend_value = str(backend_select.value or "remote")
                local = backend_value == "local"
                for field in remote_inputs:
                    field.set_enabled(not local)
                remote_status.set_visibility(not local)
                local_status.set_visibility(local)
                render_warnings()
                allowed = preflight.can_submit(backend_value)
                submit.set_enabled(allowed)
                if allowed:
                    submit_hint.set_text("")
                elif local:
                    submit_hint.set_text(
                        "A local GPU is required before submitting a local job."
                    )
                else:
                    submit_hint.set_text(
                        "S3 must be configured and ray must be installed "
                        "before submitting a remote job."
                    )

            backend_select.on_value_change(lambda _event: sync_backend())
            sync_backend()

        with ui.element("details").classes("collapse collapse-arrow w-full"):
            with ui.element("summary").classes(
                "collapse-title px-0 py-2 text-sm font-medium muted"
            ):
                ui.label("Open local results")
            with (
                ui.element("div").classes("collapse-content px-0"),
                ui.row().classes("w-full items-end gap-2 pt-1"),
            ):
                local_dir = (
                    ui.input("Local run directory", placeholder="runs/meeting")
                    .props("outlined dense")
                    .classes("grow")
                )
                ui.button(
                    "Open",
                    color=None,
                    on_click=lambda: _open_local(),
                ).props("flat no-caps").classes("btn btn-ghost")

    def collect_draft() -> JobDraft:
        if state["mode"] == "path":
            input_path = str(fields["cluster"].value or "").strip()
        else:
            staged = state["staged"]
            input_path = str(staged["path"]) if staged is not None else ""
        return JobDraft(
            input_path=input_path,
            output_dir=str(output_dir.value or "").strip(),
            backend=str(backend_select.value or "remote"),
            language=(
                None
                if not language.value or language.value == "Auto"
                else str(language.value)
            ),
            start=_float_or_none(start.value),
            duration=_float_or_none(duration.value),
            num_speakers=_int_or_none(num_speakers.value),
            hotwords=parse_hotwords([str(hotwords.value or "")]),
            formats=tuple(fmt for fmt, check in format_checks.items() if check.value),
            align=bool(align.value),
        )

    def collect_connection() -> ConnectionSettings:
        connection = ConnectionSettings(
            ray_address=str(ray_address.value or ""),
            remote_root=str(remote_root.value or ""),
            code_dir=str(code_dir.value or "").strip() or None,
            python_executable=str(python_executable.value or "python"),
            venv_python=str(venv_python.value or "").strip() or None,
        )
        # Local jobs never touch the cluster, so skip remote validation.
        if str(backend_select.value or "remote") == "local":
            return connection
        return connection.normalized()

    async def _submit() -> None:
        if session.is_busy:
            ui.notify("A transcription job is already running.", type="warning")
            return
        submit.disable()
        submit.props("loading")
        refresh_view = False
        try:
            draft = collect_draft()
            request = draft.to_request()
            target = draft.resolve_output_dir()
            replace = False
            if is_nonempty_dir(target):
                if not await _confirm_replace(target):
                    return
                replace = True
            await session.submit(
                request,
                target,
                collect_connection(),
                replace=replace,
            )
            refresh_view = True
            discard_staged()
            if request.backend == "local":
                ui.notify("Local transcription started.", type="positive")
            else:
                ui.notify("Transcription job submitted.", type="positive")
        except Exception as error:  # noqa: BLE001 - shown to the user
            ui.notify(str(error), type="negative", multi_line=True)
            refresh_view = session.record is not None
        finally:
            with suppress(Exception):
                if not submit.is_deleted:
                    if refresh_view or session.is_busy:
                        # The running job takes over the view; settle the button
                        # in its disabled state instead of flashing enabled.
                        submit.props(remove="loading")
                        submit.disable()
                        submit_hint.set_text(
                            "A transcription job is already running."
                        )
                    else:
                        submit.props(remove="loading")
                        sync_backend()
            if refresh_view:
                refresh()

    async def _open_local() -> None:
        raw = str(local_dir.value or "").strip()
        if not raw:
            ui.notify("Enter a local run directory.", type="warning")
            return
        target = Path(raw).expanduser()
        if not target.is_absolute():
            target = Path.cwd() / target
        try:
            await session.load_local(target.resolve())
        except Exception as error:  # noqa: BLE001
            ui.notify(str(error), type="negative", multi_line=True)
            return
        ui.notify("Loaded local results.", type="positive")
        refresh()
