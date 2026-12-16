from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from nicegui import ui

from .session import JobRecord, JobSession
from .stages import (
    STAGES,
    stage_index,
    status_badge_classes,
    status_label,
)
from .transcript import format_duration
from .transcript_view import build_transcript_view

# Live stage labels that differ from the shared step names. Local runs report
# "Preparing audio" for the same work as the "Preparing" step, and "Assembling"
# happens where remote jobs upload their artifacts, so both are mapped to the
# step they correspond to; the live panel still shows the precise label.
_STEP_ALIASES = {"Preparing audio": "Preparing", "Assembling": "Uploading"}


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
    with ui.dialog() as dialog, ui.card().classes("sheet p-6 max-w-lg"):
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
                "Clean up and start",
                color=None,
                on_click=lambda: dialog.submit("cleanup"),
            ).props("unelevated no-caps").classes("btn btn-neutral")
    try:
        return str(await dialog or "cancel")
    finally:
        dialog.delete()


@contextmanager
def _daisy_collapse(title: str, *, classes: str = "", expanded: bool = False):
    """A daisyUI collapse built on native details/summary elements."""
    details = ui.element("details").classes(
        f"collapse collapse-arrow bg-transparent w-full {classes}"
    )
    if expanded:
        details.props("open")
    with details:
        with ui.element("summary").classes(
            "collapse-title px-0 py-2 text-sm font-semibold"
        ):
            ui.label(title)
        with ui.element("div").classes("collapse-content px-0"):
            yield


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
        self._last_tail: str | None = None
        self._transcript_key: Any = None
        self._placeholder_key: Any = None
        self._last_artifacts: tuple[str, ...] | None = None
        self._details_status: ui.label | None = None
        self._details_fetched: ui.label | None = None
        self._details_cleaned: ui.label | None = None
        self._detached = False

    def build(self) -> None:
        self._build_header()
        self._build_actions()
        self._build_steps()
        self._build_live_panel()
        self._build_tabs()
        self.tick()
        ui.timer(1.0, self.tick)

    def _build_header(self) -> None:
        with ui.element("section").classes("w-full flex flex-col gap-2"):
            with ui.row().classes("w-full items-start justify-between gap-4"):
                with ui.column().classes("gap-1 min-w-0"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        self.status_badge = ui.label("").classes("badge badge-sm")
                        self.job_id_label = ui.label("").classes("mono text-xs muted")
                    self.input_label = ui.label("").classes(
                        "text-xl font-semibold tracking-tight break-all"
                    )
                    self.paths_label = ui.label("").classes(
                        "mono text-xs muted break-all whitespace-pre-line"
                    )
                with ui.column().classes("items-end gap-1 shrink-0"):
                    self.elapsed_label = ui.label("").classes("mono text-sm")
                    self.updated_label = ui.label("").classes("text-xs muted")
            self.banner_container = ui.column().classes("w-full gap-2")

    def _build_actions(self) -> None:
        with ui.element("div").classes(
            "w-full flex flex-wrap justify-end items-center gap-2"
        ):
            self.cancel_button = (
                ui.button(
                    "Cancel job",
                    color=None,
                    icon="stop_circle",
                    on_click=self._cancel,
                )
                .props("flat no-caps")
                .classes("btn btn-outline btn-warning btn-sm")
            )
            self.fetch_button = (
                ui.button(
                    "Fetch results",
                    color=None,
                    icon="download",
                    on_click=self._fetch,
                )
                .props("unelevated no-caps")
                .classes("btn btn-neutral")
            )
            self.cleanup_button = (
                ui.button(
                    "Clean up",
                    color=None,
                    icon="delete_sweep",
                    on_click=self._cleanup,
                )
                .props("flat no-caps")
                .classes("btn btn-outline btn-error btn-sm")
            )
            self.refresh_button = (
                ui.button(
                    "Refresh",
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

    def _build_steps(self) -> None:
        with ui.element("section").classes("w-full pt-1"):
            self.step_items: list[ui.element] = []
            # Two step lists: daisyUI does not switch `steps` direction
            # responsively on its own, so the vertical list shows below md and
            # the horizontal list from md up. The wrappers carry the responsive
            # visibility so the utility classes never fight the steps CSS.
            with ui.element("div").classes("w-full md:hidden"):
                self._build_steps_list("steps steps-vertical w-full")
            with ui.element("div").classes("hidden md:block w-full"):
                self._build_steps_list("steps steps-horizontal w-full")

    def _build_steps_list(self, classes: str) -> None:
        with ui.element("ul").classes(classes):
            for name in STAGES:
                with ui.element("li").classes("step") as item:
                    ui.label(name).classes("text-xs")
                    self.step_items.append(item)

    def _build_live_panel(self) -> None:
        """The live monitor shown while a job runs (and after a local failure)."""
        with ui.element("section").classes(
            "sheet p-4 sm:p-5 w-full flex flex-col gap-3"
        ) as self.live_panel:
            with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                with ui.element("div").classes("eq shrink-0") as self.live_signal:
                    for _ in range(5):
                        ui.element("span")
                self.live_stage_label = ui.label("").classes(
                    "text-base font-semibold tracking-tight"
                )
                self.live_backend_badge = ui.label("").classes(
                    "badge badge-sm badge-outline mono shrink-0"
                )
                self.live_elapsed_label = ui.label("").classes(
                    "mono text-sm muted shrink-0"
                )
            with ui.row().classes("w-full items-center gap-3"):
                self.live_progress = (
                    ui.linear_progress(value=0.0, size="8px", show_value=False)
                    .props("track-color=base-300")
                    .classes("grow")
                    .style("border-radius: 9999px")
                )
                self.live_chunks_label = ui.label("").classes(
                    "mono text-xs muted shrink-0"
                )
            self.live_cancel_button = (
                ui.button(
                    "Cancel job",
                    color=None,
                    icon="stop_circle",
                    on_click=self._cancel,
                )
                .props("flat no-caps")
                .classes("btn btn-outline btn-warning btn-sm self-end")
            )
            self.live_tail_container = ui.column().classes("w-full")
        self.live_panel.set_visibility(False)

    def _build_tabs(self) -> None:
        with ui.tabs().classes("tabs tabs-line w-full") as tabs:
            ui.tab("transcript", label="Transcript", icon="subject").classes("tab")
            ui.tab("logs", label="Logs", icon="terminal").classes("tab")
            ui.tab("details", label="Details", icon="info").classes("tab")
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
        with ui.element("section").classes("w-full flex flex-col gap-2"):
            with ui.row().classes("w-full items-center justify-between gap-2"):
                with ui.column().classes("gap-0"):
                    ui.label("Job logs").classes("text-sm font-semibold")
                    self.log_status = ui.label("").classes("text-xs muted")
                ui.button(
                    "Download logs",
                    color=None,
                    icon="download",
                    on_click=self._download_logs,
                ).props("flat no-caps").classes("btn btn-ghost btn-sm")
            self.log_view = ui.log(max_lines=800).classes("w-full")

    def _build_details(self) -> None:
        record = self.record
        with ui.element("section").classes("w-full flex flex-col gap-4"):
            with ui.element("div").classes(
                "grid grid-cols-1 md:grid-cols-2 gap-x-8 w-full"
            ):
                self._detail_row("Job ID", record.job_id or "—")
                self._detail_row("Backend", record.backend)
                self._detail_row(
                    "Mode", "loaded" if record.mode == "local" else "live"
                )
                self._details_status = self._detail_row("Status", "—")
                self._details_fetched = self._detail_row("Results downloaded", "—")
                self._details_cleaned = self._detail_row("Cleanup", "—")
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
            with ui.element("div").classes(
                "w-full flex flex-col gap-1 pt-1 border-t border-base-300"
            ):
                ui.label("Artifacts").classes("text-xs muted")
                self.artifacts_container = ui.column().classes("w-full gap-1")
            with _daisy_collapse(
                "Request configuration",
                classes="border-t border-base-300",
            ):
                config = record.request or {}
                if config:
                    with ui.element("div").classes(
                        "grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-1 w-full"
                    ):
                        for key in sorted(config):
                            self._detail_row(key, _format_value(config[key]))
                    with _daisy_collapse("Raw JSON", classes="mt-2"):
                        ui.code(
                            json.dumps(config, ensure_ascii=False, indent=2),
                            language="json",
                        ).classes("w-full")
                else:
                    ui.label("No request configuration is available.").classes(
                        "muted text-sm"
                    )

    def _detail_row(self, label: str, value: str) -> ui.label:
        with ui.row().classes(
            "w-full items-start gap-3 py-1.5 border-b border-base-300"
        ):
            ui.label(label).classes("text-xs muted w-36 shrink-0 pt-0.5")
            value_label = ui.label(value).classes("mono text-sm break-all")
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
        self.paths_label.set_text("\n".join(parts) or "—")
        self._update_banner()
        self._update_steps()
        self._update_live_panel()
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
        current = stage_index(_STEP_ALIASES.get(record.stage, record.stage))
        for index, item in enumerate(self.step_items):
            classes = "step"
            if current >= 0 and index <= current:
                classes += " step-primary"
            item.classes(replace=classes)

    def _update_live_panel(self) -> None:
        record = self.record
        live = record.mode == "remote" and record.is_busy
        # Keep the monitor around after a local failure so the log tail stays
        # readable next to the error banner.
        failed_local = (
            record.mode == "remote"
            and record.backend == "local"
            and record.stage == "Failed"
        )
        self.live_panel.set_visibility(live or failed_local)
        if not (live or failed_local):
            return

        self.live_signal.set_visibility(record.is_active)
        self.live_stage_label.set_text(record.stage or status_label(record.status))
        self.live_backend_badge.set_text(
            "Local GPU" if record.backend == "local" else "Ray cluster"
        )
        self.live_elapsed_label.set_text(format_duration(record.elapsed_seconds))

        self.live_progress.set_visibility(live)
        self.live_chunks_label.set_text("")
        if live:
            total = record.chunks_total or 0
            done = record.chunks_done or 0
            if total > 0 and record.stage == "Transcribing":
                self.live_progress.props(remove="indeterminate")
                self.live_progress.set_value(min(1.0, done / total))
                self.live_chunks_label.set_text(f"chunk {done}/{total}")
            else:
                self.live_progress.props("indeterminate")

        self.live_cancel_button.set_visibility(
            live and record.backend == "local" and record.is_active
        )
        self.live_cancel_button.set_enabled(record.status != "CANCELLING")

        self._update_live_tail(visible=record.backend == "local")

    def _update_live_tail(self, *, visible: bool) -> None:
        record = self.record
        if not visible:
            return
        lines = [line for line in (record.logs or "").splitlines() if line.strip()]
        tail = "\n".join(lines[-15:])
        if tail == self._last_tail:
            return
        self._last_tail = tail
        self.live_tail_container.clear()
        with self.live_tail_container:
            if tail:
                with _daisy_collapse("Recent log lines"):
                    ui.label(tail).classes(
                        "mono text-xs whitespace-pre-wrap break-all bg-base-200 "
                        "rounded-box p-3"
                    ).style("max-height: 12rem; overflow: auto")
            elif record.is_busy:
                ui.label("Waiting for pipeline output…").classes("note")

    def _update_actions(self) -> None:
        record = self.record
        remote = record.mode == "remote"
        busy = record.is_busy
        # Local jobs offer cancellation inside the live panel instead of here.
        self.cancel_button.set_visibility(
            remote and record.backend != "local" and record.is_active
        )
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
            self.log_view.push(logs or "(waiting for logs…)")
        self.log_status.set_text(f"{status_label(record.status)}, {record.stage}")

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
                    ui.label("—").classes("text-sm muted")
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
                build_transcript_view(record, self._fetch)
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
            build_transcript_view(record, self._fetch)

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
        if (
            record.mode == "remote"
            and record.backend == "remote"
            and record.is_terminal
            and not record.cleaned
        ):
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
