from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from nicegui import ui

from ..config import LANGUAGE_ALIASES, OUTPUT_FORMATS
from ..hotwords import parse_hotwords
from .forms import (
    JobDraft,
    is_nonempty_dir,
    request_defaults,
)
from .session import (
    ConnectionSettings,
    JobRecord,
    JobSession,
    Preflight,
)
from .stages import (
    STAGES,
    stage_index,
    status_badge_classes,
    status_label,
)
from .transcript import (
    LoadedRun,
    available_artifacts,
    filter_utterances,
    format_clock,
    format_duration,
    manifest_summary,
    speaker_badge_class,
)

MAX_UTTERANCES = 300
WORD_TIMING_LIMIT = 100
LANGUAGES = sorted({value for value in LANGUAGE_ALIASES.values()})


@contextmanager
def section_card(
    title: str | None = None,
    subtitle: str | None = None,
):
    with ui.element("section").classes("app-card p-5 w-full"):
        if title:
            ui.label(title).classes("text-lg font-semibold")
        if subtitle:
            ui.label(subtitle).classes("muted text-sm mt-0.5")
        yield


def _number_field(
    label: str,
    value: float | None,
    *,
    step: float | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    hint: str | None = None,
):
    element = (
        ui.number(
            label,
            value=value,
            step=step,
            min=min_value,
            max=max_value,
        )
        .props("outlined dense")
        .classes("w-full")
    )
    if hint:
        element.tooltip(hint)
    return element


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


def _float_or_default(value: Any, default: float) -> float:
    parsed = _float_or_none(value)
    return default if parsed is None else parsed


def _int_or_default(value: Any, default: int) -> int:
    parsed = _int_or_none(value)
    return default if parsed is None else parsed


def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


async def _confirm_abandon_remote(record: JobRecord) -> str:
    """Ask what to do with remote artifacts before dropping the job handle."""
    with ui.dialog() as dialog, ui.card().classes("app-card p-6 max-w-lg"):
        ui.label("Remote artifacts are still present").classes("text-lg font-semibold")
        ui.label(
            "This job still has S3 or cluster scratch files. Starting a new job "
            "will drop the only handle used to clean them up."
        ).classes("text-sm muted mt-1")
        ui.label(record.remote_job_dir or record.job_id).classes(
            "mono text-xs break-all mt-1"
        )
        with ui.row().classes("w-full justify-end gap-2 mt-4 flex-wrap"):
            ui.button(
                "Cancel", color=None, on_click=lambda: dialog.submit("cancel")
            ).props("flat no-caps").classes("btn btn-ghost")
            ui.button(
                "Start without cleanup",
                color=None,
                on_click=lambda: dialog.submit("keep"),
            ).props("flat no-caps").classes("btn btn-warning")
            ui.button(
                "Cleanup and start",
                color=None,
                on_click=lambda: dialog.submit("cleanup"),
            ).props("unelevated no-caps").classes("btn btn-primary")
    try:
        return str(await dialog or "cancel")
    finally:
        dialog.delete()


async def _confirm_replace(path: Path) -> bool:
    with ui.dialog() as dialog, ui.card().classes("app-card p-6 max-w-md"):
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

    with ui.column().classes("w-full gap-4"):
        with ui.row().classes("w-full items-end justify-between gap-4"):
            with ui.column().classes("gap-0"):
                ui.label("New transcription").classes("text-2xl font-semibold")
                ui.label(
                    "Submit a local audio file, or a path on the cluster's shared filesystem."
                ).classes("muted text-sm")
            ui.label("One job at a time").classes("badge badge-ghost")

        if not preflight.s3_configured or not preflight.ray_available:
            with ui.element("div").classes("alert alert-error"):
                ui.icon("error")
                with ui.column().classes("gap-0"):
                    for warning in preflight.warnings:
                        ui.label(warning).classes("text-sm")
        elif not preflight.hf_token:
            with ui.element("div").classes("alert alert-warning"):
                ui.icon("warning")
                ui.label(
                    "HF_TOKEN is not set. Gated diarization models may fail to load."
                ).classes("text-sm")

        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-3 gap-4"):
            with ui.column().classes("xl:col-span-2 gap-4"):
                with section_card(
                    "Source",
                    "Local files are uploaded through S3; cluster paths are read from /data.",
                ):
                    input_path = (
                        ui.input(
                            "Input file",
                            placeholder="meeting.mp3 or /data/inputs/meeting.mp3",
                        )
                        .props("outlined dense")
                        .classes("w-full")
                    )
                    with ui.element("div").classes(
                        "grid grid-cols-1 md:grid-cols-2 gap-3 w-full"
                    ):
                        start = _number_field(
                            "Start offset (s)",
                            None,
                            step=0.1,
                            min_value=0,
                            hint="Optional clip start in seconds.",
                        )
                        duration = _number_field(
                            "Clip duration (s)",
                            None,
                            step=0.1,
                            min_value=0.001,
                            hint="Optional clip length in seconds.",
                        )
                    with ui.row().classes("items-center gap-2 mt-1"):
                        ui.icon("upload_file").classes("muted")
                        ui.label(
                            "Local files are staged through S3 automatically. "
                            "Cluster paths must already exist under /data."
                        ).classes("text-xs muted")

                with section_card("Speakers and language"):
                    with ui.element("div").classes(
                        "grid grid-cols-1 md:grid-cols-2 gap-3 w-full"
                    ):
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
                            ui.input(
                                "Hotwords",
                                placeholder="Nvidia, Blackwell",
                            )
                            .props("outlined dense")
                            .classes("w-full")
                        )
                        num_speakers = _number_field(
                            "Exact speaker count",
                            None,
                            step=1,
                            min_value=1,
                            hint="Leave blank unless the number of speakers is known.",
                        )
                        min_speakers = _number_field(
                            "Minimum speakers",
                            None,
                            step=1,
                            min_value=1,
                        )
                        max_speakers = _number_field(
                            "Maximum speakers",
                            None,
                            step=1,
                            min_value=1,
                        )
                    ui.label(
                        "Use either an exact speaker count or a min/max range."
                    ).classes("text-xs muted")

                with section_card("Output"):
                    output_dir = (
                        ui.input(
                            "Local output directory",
                            placeholder="default: runs/<input stem>",
                        )
                        .props("outlined dense")
                        .classes("w-full")
                    )
                    with ui.element("div").classes(
                        "grid grid-cols-1 md:grid-cols-2 gap-3 w-full"
                    ):
                        formats = (
                            ui.select(
                                options=list(OUTPUT_FORMATS),
                                value=list(OUTPUT_FORMATS),
                                label="Output formats",
                                multiple=True,
                            )
                            .props("outlined dense")
                            .classes("w-full")
                        )
                        with ui.column().classes("gap-1 pt-1"):
                            align = ui.switch(
                                "Word-level alignment",
                                value=bool(defaults["align"]),
                            )
                            fail_fast = ui.switch(
                                "Fail fast on ASR errors",
                                value=bool(defaults["fail_fast"]),
                            )
                    ui.label(
                        "JSON is always included because the in-app transcript preview reads it."
                    ).classes("text-xs muted")

                with ui.expansion(
                    "Advanced pipeline settings",
                    icon="tune",
                ).classes("app-card px-5 py-2 w-full"):
                    with ui.column().classes("w-full gap-4 pt-3"):
                        with ui.element("div").classes(
                            "grid grid-cols-1 md:grid-cols-3 gap-3 w-full"
                        ):
                            diarization_model = (
                                ui.input(
                                    "Diarization model",
                                    value=defaults["diarization_model"],
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )
                            asr_model = (
                                ui.input(
                                    "ASR model",
                                    value=defaults["asr_model"],
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )
                            aligner_model = (
                                ui.input(
                                    "Aligner model",
                                    value=defaults["aligner_model"],
                                )
                                .props("outlined dense")
                                .classes("w-full")
                            )
                        with ui.element("div").classes(
                            "grid grid-cols-1 md:grid-cols-3 gap-3 w-full"
                        ):
                            max_chunk_s = _number_field(
                                "Max chunk (s)",
                                defaults["max_chunk_s"],
                                step=1,
                                min_value=1,
                            )
                            min_speech_s = _number_field(
                                "Min speech (s)",
                                defaults["min_speech_s"],
                                step=0.05,
                                min_value=0,
                            )
                            merge_speech_gap_s = _number_field(
                                "Merge speech gap (s)",
                                defaults["merge_speech_gap_s"],
                                step=0.05,
                                min_value=0,
                            )
                            min_chunk_s = _number_field(
                                "Min chunk (s)",
                                defaults["min_chunk_s"],
                                step=0.05,
                                min_value=0,
                            )
                            pad_s = _number_field(
                                "Chunk padding (s)",
                                defaults["pad_s"],
                                step=0.05,
                                min_value=0,
                            )
                            merge_chunk_gap_s = _number_field(
                                "Merge chunk gap (s)",
                                defaults["merge_chunk_gap_s"],
                                step=0.05,
                                min_value=0,
                            )
                            utterance_gap_s = _number_field(
                                "Utterance gap (s)",
                                defaults["utterance_gap_s"],
                                step=0.1,
                                min_value=0,
                            )
                            max_utterance_s = _number_field(
                                "Max utterance (s)",
                                defaults["max_utterance_s"],
                                step=1,
                                min_value=1,
                            )
                            batch_size = _number_field(
                                "Batch size",
                                defaults["batch_size"],
                                step=1,
                                min_value=1,
                            )
                            max_new_tokens = _number_field(
                                "Max new tokens",
                                defaults["max_new_tokens"],
                                step=64,
                                min_value=1,
                            )
                            gpu_memory_utilization = _number_field(
                                "GPU memory utilization",
                                defaults["gpu_memory_utilization"],
                                step=0.05,
                                min_value=0.01,
                                max_value=1.0,
                            )
                            max_gpu_workers = _number_field(
                                "Max GPU workers",
                                defaults["max_gpu_workers"],
                                step=1,
                                min_value=1,
                            )

                with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                    submit = (
                        ui.button(
                            "Start transcription",
                            color=None,
                            on_click=lambda: _submit(),
                        )
                        .props("unelevated no-caps")
                        .classes("btn btn-primary")
                    )
                    if not preflight.can_submit:
                        submit.disable()
                        submit.tooltip(
                            "S3 must be configured and ray must be installed before submitting."
                        )
                    ui.label(
                        "On success the verified artifacts are downloaded, then S3 and "
                        "cluster scratch files are deleted. Local files remain."
                    ).classes("footer-note max-w-xl")

                with section_card("Open local results"):
                    ui.label(
                        "Reopen a previous run directory that contains transcript.json."
                    ).classes("muted text-sm")
                    with ui.row().classes("w-full items-end gap-2"):
                        local_dir = (
                            ui.input(
                                "Local run directory",
                                placeholder="runs/meeting",
                            )
                            .props("outlined dense")
                            .classes("grow")
                        )
                        (
                            ui.button(
                                "Open",
                                color=None,
                                on_click=lambda: _open_local(),
                            )
                            .props("unelevated no-caps")
                            .classes("btn btn-outline")
                        )

            with ui.column().classes("gap-4"):
                with section_card("Connection"):
                    ray_address = (
                        ui.input(
                            "Ray address",
                            value=connection_defaults.ray_address,
                        )
                        .props("outlined dense")
                        .classes("w-full")
                    )
                    remote_root = (
                        ui.input(
                            "Remote root",
                            value=connection_defaults.remote_root,
                        )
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
                    with ui.column().classes("gap-1 pt-1"):
                        _status_line(
                            "S3",
                            preflight.s3_detail,
                            ok=preflight.s3_configured,
                        )
                        _status_line(
                            "HF token",
                            "set" if preflight.hf_token else "not set",
                            ok=preflight.hf_token,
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

                with section_card("How it works"):
                    for number, text in (
                        (
                            "1",
                            "Submit a local file or a path that exists on the cluster.",
                        ),
                        (
                            "2",
                            "Follow preparation, diarization, chunking, ASR and upload.",
                        ),
                        ("3", "Results are downloaded and verified automatically."),
                        (
                            "4",
                            "S3 and cluster scratch are cleaned after a successful fetch.",
                        ),
                    ):
                        with ui.row().classes("items-start gap-2 w-full"):
                            ui.label(number).classes(
                                "badge badge-primary badge-sm mt-0.5 shrink-0"
                            )
                            ui.label(text).classes("text-sm muted flex-1")
                    ui.label(
                        "Failed jobs keep their remote artifacts for debugging."
                    ).classes("footer-note pt-1")

    def collect_draft() -> JobDraft:
        return JobDraft(
            input_path=str(input_path.value or "").strip(),
            output_dir=str(output_dir.value or "").strip(),
            language=(
                None
                if not language.value or language.value == "Auto"
                else str(language.value)
            ),
            start=_float_or_none(start.value),
            duration=_float_or_none(duration.value),
            num_speakers=_int_or_none(num_speakers.value),
            min_speakers=_int_or_none(min_speakers.value),
            max_speakers=_int_or_none(max_speakers.value),
            hotwords=parse_hotwords([str(hotwords.value or "")]),
            formats=tuple(formats.value or ()),
            align=bool(align.value),
            fail_fast=bool(fail_fast.value),
            diarization_model=str(diarization_model.value or ""),
            asr_model=str(asr_model.value or ""),
            aligner_model=str(aligner_model.value or ""),
            max_chunk_s=_float_or_default(max_chunk_s.value, defaults["max_chunk_s"]),
            min_speech_s=_float_or_default(
                min_speech_s.value, defaults["min_speech_s"]
            ),
            merge_speech_gap_s=_float_or_default(
                merge_speech_gap_s.value, defaults["merge_speech_gap_s"]
            ),
            min_chunk_s=_float_or_default(min_chunk_s.value, defaults["min_chunk_s"]),
            pad_s=_float_or_default(pad_s.value, defaults["pad_s"]),
            merge_chunk_gap_s=_float_or_default(
                merge_chunk_gap_s.value, defaults["merge_chunk_gap_s"]
            ),
            utterance_gap_s=_float_or_default(
                utterance_gap_s.value, defaults["utterance_gap_s"]
            ),
            max_utterance_s=_float_or_default(
                max_utterance_s.value, defaults["max_utterance_s"]
            ),
            batch_size=_int_or_default(batch_size.value, defaults["batch_size"]),
            max_new_tokens=_int_or_default(
                max_new_tokens.value, defaults["max_new_tokens"]
            ),
            gpu_memory_utilization=_float_or_default(
                gpu_memory_utilization.value,
                defaults["gpu_memory_utilization"],
            ),
            max_gpu_workers=_int_or_default(
                max_gpu_workers.value, defaults["max_gpu_workers"]
            ),
        )

    def collect_connection() -> ConnectionSettings:
        return ConnectionSettings(
            ray_address=str(ray_address.value or ""),
            remote_root=str(remote_root.value or ""),
            code_dir=str(code_dir.value or "").strip() or None,
            python_executable=str(python_executable.value or "python"),
            venv_python=str(venv_python.value or "").strip() or None,
        ).normalized()

    async def _submit() -> None:
        submit.disable()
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
            ui.notify("Transcription job submitted.", type="positive")
        except Exception as error:  # noqa: BLE001 - shown to the user
            ui.notify(str(error), type="negative", multi_line=True)
            refresh_view = session.record is not None
        finally:
            with suppress(Exception):
                if not submit.is_deleted:
                    submit.enable()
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


def _status_line(label: str, value: str, *, ok: bool) -> None:
    with ui.row().classes("items-center gap-2 w-full"):
        ui.icon("check_circle" if ok else "warning").classes(
            "text-success" if ok else "text-warning"
        ).style("font-size: 1rem")
        ui.label(label).classes("text-xs font-semibold w-20")
        ui.label(value).classes("text-xs muted break-all")


class JobView:
    def __init__(
        self,
        session: JobSession,
        record: JobRecord,
        on_new_job: Callable[[], None],
    ) -> None:
        self.session = session
        self.record = record
        self.on_new_job = on_new_job
        self._banner_key: tuple[Any, Any] | None = None
        self._last_logs: str | None = None
        self._transcript_key: Any = None
        self._placeholder_key: Any = None
        self._last_artifacts: tuple[str, ...] | None = None
        self._details_status: ui.label | None = None
        self._details_fetched: ui.label | None = None
        self._details_cleaned: ui.label | None = None
        self._detached = False

    def build(self) -> None:
        self._build_header()
        self._build_steps()
        self._build_actions()
        self._build_tabs()
        self.tick()
        ui.timer(1.0, self.tick)

    def _build_header(self) -> None:
        with ui.element("section").classes("app-card p-5 w-full"):
            with ui.row().classes("w-full items-start justify-between gap-4"):
                with ui.column().classes("gap-1 min-w-0"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        self.status_badge = ui.label("").classes("badge badge-info")
                        self.job_id_label = ui.label("").classes("mono text-xs muted")
                    self.input_label = ui.label("").classes(
                        "text-xl font-semibold break-all"
                    )
                    self.paths_label = ui.label("").classes("text-sm muted break-all")
                with ui.column().classes("items-end gap-1 shrink-0"):
                    self.elapsed_label = ui.label("").classes("mono text-sm")
                    self.updated_label = ui.label("").classes("text-xs muted")
            self.banner_container = ui.column().classes("w-full gap-2 mt-2")

    def _build_steps(self) -> None:
        with ui.element("section").classes("app-card p-5 w-full"):
            ui.label("Pipeline progress").classes("text-sm font-semibold")
            self.steps_container = ui.element("ul").classes(
                "steps steps-horizontal w-full overflow-x-auto mt-2"
            )
            self.step_items = []
            with self.steps_container:
                for name in STAGES:
                    with ui.element("li").classes("step") as item:
                        ui.label(name).classes("text-xs")
                        self.step_items.append(item)

    def _build_actions(self) -> None:
        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
            self.cancel_button = (
                ui.button(
                    "Cancel job",
                    color=None,
                    icon="stop_circle",
                    on_click=self._cancel,
                )
                .props("flat no-caps")
                .classes("btn btn-warning btn-sm")
            )
            self.fetch_button = (
                ui.button(
                    "Fetch results",
                    color=None,
                    icon="download",
                    on_click=self._fetch,
                )
                .props("unelevated no-caps")
                .classes("btn btn-primary btn-sm")
            )
            self.cleanup_button = (
                ui.button(
                    "Cleanup remote artifacts",
                    color=None,
                    icon="delete_sweep",
                    on_click=self._cleanup,
                )
                .props("flat no-caps")
                .classes("btn btn-error btn-outline btn-sm")
            )
            self.refresh_button = (
                ui.button(
                    "Refresh now",
                    color=None,
                    icon="refresh",
                    on_click=self.tick,
                )
                .props("flat no-caps")
                .classes("btn btn-ghost btn-sm")
            )
            self.new_button = (
                ui.button(
                    "New job",
                    color=None,
                    icon="add",
                    on_click=self._new_job,
                )
                .props("flat no-caps")
                .classes("btn btn-neutral btn-sm")
            )

    def _build_tabs(self) -> None:
        with ui.tabs().classes("tabs tabs-boxed bg-base-100") as tabs:
            ui.tab("transcript", label="Transcript", icon="subject")
            ui.tab("logs", label="Logs", icon="terminal")
            ui.tab("details", label="Details", icon="info")
        with ui.tab_panels(tabs, value="transcript").classes(
            "w-full bg-transparent p-0"
        ):
            with ui.tab_panel("transcript").classes("p-0"):
                self.transcript_container = ui.column().classes("w-full gap-4")
            with ui.tab_panel("logs").classes("p-0"):
                self._build_logs()
            with ui.tab_panel("details").classes("p-0"):
                self._build_details()

    def _build_logs(self) -> None:
        with ui.element("section").classes("app-card p-4 w-full"):
            with ui.row().classes("w-full items-center justify-between gap-2"):
                with ui.column().classes("gap-0"):
                    ui.label("Job logs").classes("font-semibold")
                    self.log_status = ui.label("").classes("text-xs muted")
                ui.button(
                    "Download logs",
                    color=None,
                    icon="download",
                    on_click=self._download_logs,
                ).props("flat no-caps").classes("btn btn-ghost btn-sm")
            self.log_view = ui.log(max_lines=800).classes("w-full mt-2")

    def _build_details(self) -> None:
        record = self.record
        with ui.element("section").classes("app-card p-4 w-full"):
            ui.label("Job details").classes("font-semibold")
            with ui.element("div").classes(
                "grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-1 mt-2 w-full"
            ):
                self._detail_row("Job ID", record.job_id or "—")
                self._detail_row("Mode", record.mode)
                self._details_status = self._detail_row("Status", "—")
                self._details_fetched = self._detail_row("Results downloaded", "—")
                self._details_cleaned = self._detail_row("Remote cleanup", "—")
                self._detail_row("Input path", record.input_path)
                self._detail_row("Local output", str(record.output_dir or "—"))
                self._detail_row("Remote job dir", record.remote_job_dir or "—")
                self._detail_row("Ray address", record.ray_address or "—")
                self._detail_row("Remote root", record.remote_root or "—")
                self._detail_row(
                    "Created",
                    record.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                )
                self._detail_row(
                    "Finished",
                    (
                        record.completed_at.astimezone().strftime("%Y-%m-%d %H:%M:%S")
                        if record.completed_at
                        else "—"
                    ),
                )
            with ui.row().classes("w-full items-center gap-2 mt-3"):
                ui.label("Artifacts").classes("text-sm font-semibold")
            self.artifacts_container = ui.column().classes("w-full gap-1")
            with ui.expansion("Request configuration", icon="data_object").classes(
                "w-full mt-3"
            ):
                config = record.request or {}
                if config:
                    with ui.element("div").classes(
                        "grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-1 w-full"
                    ):
                        for key in sorted(config):
                            self._detail_row(key, _format_value(config[key]))
                    with ui.expansion("Raw JSON", icon="code").classes("w-full mt-2"):
                        ui.code(
                            json.dumps(config, ensure_ascii=False, indent=2),
                            language="json",
                        ).classes("w-full")
                else:
                    ui.label("No request configuration is available.").classes(
                        "muted text-sm"
                    )

    def _detail_row(self, label: str, value: str) -> ui.label:
        with ui.row().classes("w-full items-start gap-3 py-1 border-b border-base-200"):
            ui.label(label).classes("text-xs muted w-36 shrink-0 pt-0.5")
            value_label = ui.label(value).classes("text-sm break-all")
        return value_label

    def tick(self) -> None:
        if self.session.record is not self.record:
            if not self._detached:
                self._detached = True
                self.on_new_job()
            return
        record = self.record

        self.status_badge.set_text(status_label(record.status))
        self.status_badge.classes(
            replace=f"badge {status_badge_classes(record.status)}"
        )
        if record.mode == "local":
            self.job_id_label.set_text(
                record.output_dir.name if record.output_dir else "local run"
            )
            self.elapsed_label.set_text("local run")
            self.updated_label.set_text(
                f"Loaded {record.updated_at.astimezone().strftime('%H:%M:%S')}"
            )
        else:
            self.job_id_label.set_text(record.job_id or "no job id")
            self.elapsed_label.set_text(format_duration(record.elapsed_seconds))
            self.updated_label.set_text(
                f"Updated {record.updated_at.astimezone().strftime('%H:%M:%S')}"
            )
        self.input_label.set_text(record.input_path or "Preparing job submission...")
        parts = []
        if record.output_dir:
            parts.append(f"Local: {record.output_dir}")
        if record.remote_job_dir:
            parts.append(f"Remote: {record.remote_job_dir}")
        self.paths_label.set_text("  ·  ".join(parts))
        self._update_banner()
        self._update_steps()
        self._update_actions()
        self._update_logs()
        self._update_transcript()
        self._update_details()

    def _update_banner(self) -> None:
        record = self.record
        key = (record.error, record.warning)
        if key == self._banner_key:
            return
        self._banner_key = key
        self.banner_container.clear()
        with self.banner_container:
            if record.error:
                with ui.element("div").classes("alert alert-error"):
                    ui.icon("error")
                    ui.label(record.error).classes(
                        "text-sm whitespace-pre-wrap break-all"
                    )
            if record.warning:
                with ui.element("div").classes("alert alert-warning"):
                    ui.icon("warning")
                    ui.label(record.warning).classes(
                        "text-sm whitespace-pre-wrap break-all"
                    )

    def _update_steps(self) -> None:
        record = self.record
        current = stage_index(record.stage)
        for index, item in enumerate(self.step_items):
            classes = "step"
            if current >= 0 and index <= current:
                classes += " step-primary"
            item.classes(replace=classes)

    def _update_actions(self) -> None:
        record = self.record
        remote = record.mode == "remote"
        busy = record.is_busy
        self.cancel_button.set_visibility(remote and record.is_active)
        self.cancel_button.set_enabled(record.status != "CANCELLING")
        self.fetch_button.set_visibility(remote and record.can_fetch)
        self.cleanup_button.set_visibility(self.session.can_cleanup)
        self.refresh_button.set_visibility(busy)
        self.new_button.set_visibility(not busy)

    def _update_logs(self) -> None:
        record = self.record
        logs = record.logs or ""
        if record.mode == "local" and not logs:
            logs = "Local results were loaded from disk. This run has no live job logs."
        if logs != self._last_logs:
            self._last_logs = logs
            self.log_view.clear()
            self.log_view.push(logs or "(waiting for logs...)")
        self.log_status.set_text(f"{status_label(record.status)} · {record.stage}")

    def _update_details(self) -> None:
        record = self.record
        if self._details_status is not None:
            self._details_status.set_text(status_label(record.status))
        if self._details_fetched is not None:
            self._details_fetched.set_text("Yes" if record.fetched else "No")
        if self._details_cleaned is not None:
            self._details_cleaned.set_text(
                "Yes" if record.cleaned else ("No" if record.is_terminal else "Pending")
            )
        if record.artifacts != self._last_artifacts:
            self._last_artifacts = record.artifacts
            self.artifacts_container.clear()
            with self.artifacts_container:
                if not record.artifacts:
                    ui.label(
                        "No artifacts have been downloaded yet."
                        if record.mode == "remote"
                        else "—"
                    ).classes("text-sm muted")
                else:
                    for name in record.artifacts:
                        with ui.row().classes("items-center gap-2"):
                            ui.icon("description").classes("muted").style(
                                "font-size: 1rem"
                            )
                            ui.label(name).classes("text-sm mono")

    def _update_transcript(self) -> None:
        record = self.record
        container = self.transcript_container
        if record.transcript is not None:
            key = (str(record.output_dir), id(record.transcript))
            if key == self._transcript_key:
                return
            self._transcript_key = key
            self._placeholder_key = None
            container.clear()
            with container:
                self._build_transcript_view(record)
            return

        key = (
            record.status,
            record.stage,
            record.error,
            record.fetched,
            record.mode,
        )
        if key == self._placeholder_key:
            return
        self._placeholder_key = key
        self._transcript_key = None
        container.clear()
        with container:
            self._build_transcript_placeholder(record)

    def _build_transcript_placeholder(self, record: JobRecord) -> None:
        if record.is_busy:
            with ui.element("section").classes("app-card p-10 w-full text-center"):
                with ui.row().classes("w-full justify-center"):
                    ui.spinner("dots", size="3em")
                ui.label(
                    "Waiting for the transcription job..."
                    if record.is_active
                    else "Downloading and verifying results..."
                ).classes("text-lg font-semibold mt-3")
                ui.label(f"Current stage: {record.stage}").classes("muted text-sm")
                ui.label(
                    "Live details are available in the Logs tab while the job runs."
                    if record.is_active
                    else "Artifacts are downloaded and checked against their SHA256 "
                    "before remote cleanup starts."
                ).classes("footer-note mt-2")
            return

        if record.normalized_status == "SUCCEEDED":
            with ui.element("section").classes("app-card p-6 w-full"):
                with ui.element("div").classes(
                    "alert alert-info" if not record.error else "alert alert-error"
                ):
                    ui.icon("info" if not record.error else "error")
                    ui.label(
                        record.error
                        or "The job finished. Its artifacts have not been downloaded yet."
                    ).classes("text-sm whitespace-pre-wrap break-all")
                if record.can_fetch:
                    ui.button(
                        "Fetch results",
                        color=None,
                        icon="download",
                        on_click=self._fetch,
                    ).props("unelevated no-caps").classes("btn btn-primary mt-3")
            return

        if record.normalized_status in {"FAILED", "STOPPED"}:
            with ui.element("section").classes("app-card p-6 w-full"):
                with ui.element("div").classes("alert alert-error"):
                    ui.icon("error")
                    ui.label(
                        record.error or f"The job ended with status {record.status}."
                    ).classes("text-sm whitespace-pre-wrap break-all")
                ui.label(
                    "Remote artifacts are kept after a failure so they can be inspected. "
                    "Use the Logs tab for details, and Cleanup before starting a new job "
                    "if you no longer need them."
                ).classes("footer-note mt-3")
            return

        with ui.element("section").classes("app-card p-6 w-full"):
            ui.label("No transcript is available for this job.").classes("muted")

    def _build_transcript_view(self, record: JobRecord) -> None:
        loaded = LoadedRun(
            output_dir=record.output_dir or Path("."),
            manifest=record.manifest or {},
            transcript=record.transcript or {},
            diarization=record.diarization,
            artifacts=record.artifacts,
        )
        summary = manifest_summary(loaded)
        speakers = loaded.speakers
        utterances = loaded.utterances

        with ui.element("section").classes("app-card p-4 w-full"):
            with ui.element("div").classes(
                "grid grid-cols-2 md:grid-cols-5 gap-4 w-full"
            ):
                self._stat("Duration", format_duration(summary["duration"]))
                self._stat("Speakers", summary["speakers"])
                self._stat("Utterances", summary["utterances"])
                self._stat(
                    "Chunks",
                    summary["chunks"] if summary["chunks"] is not None else "—",
                )
                self._stat(
                    "Languages",
                    ", ".join(summary["languages"]) if summary["languages"] else "—",
                )
            ui.label(str(record.output_dir or "")).classes(
                "mono text-xs muted mt-3 break-all"
            )

        if speakers:
            with ui.element("section").classes("app-card p-4 w-full"):
                ui.label("Speakers").classes("text-sm font-semibold")
                counts = Counter(
                    str(utterance.get("speaker", "")) for utterance in utterances
                )
                with ui.row().classes("gap-2 flex-wrap mt-2"):
                    for speaker in speakers:
                        with ui.row().classes("items-center gap-1"):
                            ui.label(speaker).classes(
                                f"badge {speaker_badge_class(speaker, speakers)}"
                            )
                            ui.label(str(counts.get(speaker, 0))).classes(
                                "text-xs muted"
                            )

        with ui.element("section").classes("app-card p-4 w-full"):
            with ui.element("div").classes(
                "transcript-toolbar grid grid-cols-1 md:grid-cols-4 gap-3 w-full items-center"
            ):
                search = (
                    ui.input(placeholder="Search text or speaker")
                    .props("outlined dense clearable debounce=250")
                    .classes("w-full md:col-span-2")
                )
                speaker_filter = (
                    ui.select(
                        options=["All speakers", *speakers],
                        value="All speakers",
                        label="Speaker",
                    )
                    .props("outlined dense")
                    .classes("w-full")
                )
                show_words = ui.switch("Word timings", value=False)
            with ui.row().classes("w-full items-center justify-between gap-2 mt-3"):
                result_label = ui.label("").classes("text-xs muted")
                downloads = (
                    available_artifacts(record.output_dir) if record.output_dir else []
                )
                if downloads:
                    with (
                        ui.button(
                            "Download",
                            color=None,
                            icon="download",
                        )
                        .props("flat no-caps")
                        .classes("btn btn-outline btn-sm")
                    ):
                        with ui.menu():
                            for name, label, path in downloads:
                                ui.menu_item(
                                    label,
                                    on_click=lambda p=path, n=name: ui.download.file(
                                        p, n
                                    ),
                                )
                else:
                    ui.label("No downloadable artifacts.").classes("text-xs muted")

            @ui.refreshable
            def render_list() -> None:
                filtered = filter_utterances(
                    utterances,
                    query=str(search.value or ""),
                    speaker=str(speaker_filter.value or "All speakers"),
                )
                result_label.set_text(
                    f"{len(filtered)} of {len(utterances)} utterances"
                )
                if not filtered:
                    with ui.element("div").classes("text-center py-8 muted text-sm"):
                        ui.icon("search_off").style("font-size: 2rem")
                        ui.label("No utterances match the current filters.")
                    return
                shown = filtered[:MAX_UTTERANCES]
                for index, utterance in enumerate(shown):
                    with ui.element("article").classes("utterance w-full"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(
                                f"{format_clock(utterance['start'])} – "
                                f"{format_clock(utterance['end'])}"
                            ).classes("mono text-xs muted")
                            ui.label(str(utterance["speaker"])).classes(
                                "badge "
                                + speaker_badge_class(
                                    str(utterance["speaker"]), speakers
                                )
                                + " badge-sm"
                            )
                            if utterance.get("language"):
                                ui.label(str(utterance["language"])).classes(
                                    "badge badge-ghost badge-sm"
                                )
                            ui.label(format_duration(utterance["duration"])).classes(
                                "text-xs muted"
                            )
                        text = str(utterance.get("text", "")).strip()
                        ui.label(text or "(no speech text)").classes(
                            "transcript-text mt-1"
                        )
                        words = utterance.get("words") or []
                        if show_words.value and words and index < WORD_TIMING_LIMIT:
                            with ui.row().classes("gap-1 flex-wrap mt-2"):
                                for word in words:
                                    ui.label(str(word.get("text", ""))).classes(
                                        "word-chip"
                                    ).tooltip(
                                        f"{format_clock(word.get('start'))} – "
                                        f"{format_clock(word.get('end'))}"
                                    )
                if len(filtered) > MAX_UTTERANCES:
                    with ui.element("div").classes("alert alert-info mt-1"):
                        ui.icon("info")
                        ui.label(
                            f"Showing the first {MAX_UTTERANCES} of {len(filtered)} matching "
                            "utterances. Narrow the search to see the rest."
                        ).classes("text-xs")
                if show_words.value and len(filtered) > WORD_TIMING_LIMIT:
                    with ui.element("div").classes("alert alert-info mt-1"):
                        ui.icon("info")
                        ui.label(
                            f"Word timings are shown for the first {WORD_TIMING_LIMIT} "
                            "matching utterances. Narrow the search to see more."
                        ).classes("text-xs")

            search.on_value_change(lambda _: render_list.refresh())
            speaker_filter.on_value_change(lambda _: render_list.refresh())
            show_words.on_value_change(lambda _: render_list.refresh())
            render_list()

    def _stat(self, label: str, value: Any) -> None:
        with ui.column().classes("gap-0"):
            ui.label(label).classes(
                "text-[0.68rem] uppercase tracking-wide muted font-semibold"
            )
            ui.label(str(value)).classes("text-xl font-semibold")

    async def _cancel(self) -> None:
        try:
            await self.session.cancel()
            ui.notify("Cancellation requested.", type="info")
        except Exception as error:  # noqa: BLE001
            ui.notify(str(error), type="negative", multi_line=True)
        self.tick()

    async def _fetch(self) -> None:
        try:
            await self.session.fetch_results()
            if self.record.error:
                ui.notify(self.record.error, type="negative", multi_line=True)
            elif self.record.warning:
                ui.notify(self.record.warning, type="warning", multi_line=True)
            else:
                ui.notify("Results downloaded and verified.", type="positive")
        except Exception as error:  # noqa: BLE001
            ui.notify(str(error), type="negative", multi_line=True)
        self.tick()

    async def _cleanup(self) -> None:
        try:
            cleaned = await self.session.cleanup()
            if cleaned:
                ui.notify("Remote artifacts cleaned up.", type="positive")
            else:
                ui.notify(
                    self.record.warning or "Cleanup did not complete.",
                    type="warning",
                    multi_line=True,
                )
        except Exception as error:  # noqa: BLE001
            ui.notify(str(error), type="negative", multi_line=True)
        self.tick()

    async def _new_job(self) -> None:
        record = self.record
        if record.mode == "remote" and record.is_terminal and not record.cleaned:
            choice = await _confirm_abandon_remote(record)
            if choice == "cancel":
                return
            if choice == "cleanup":
                try:
                    cleaned = await self.session.cleanup()
                except Exception as error:  # noqa: BLE001
                    ui.notify(str(error), type="negative", multi_line=True)
                    return
                if not cleaned:
                    ui.notify(
                        self.record.warning or "Cleanup did not complete.",
                        type="warning",
                        multi_line=True,
                    )
                    self.tick()
                    return
        try:
            await self.session.reset()
        except Exception as error:  # noqa: BLE001
            ui.notify(str(error), type="negative", multi_line=True)
            return
        self.on_new_job()

    def _download_logs(self) -> None:
        name = f"{self.record.job_id or 'transcription'}.log"
        ui.download.content(
            self.record.logs or "",
            name,
            "text/plain",
        )


def build_job_view(
    session: JobSession,
    record: JobRecord,
    on_new_job: Callable[[], None],
) -> None:
    JobView(session, record, on_new_job).build()
