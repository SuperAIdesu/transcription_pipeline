from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import ui

from .session import JobRecord
from .transcript import (
    LoadedRun,
    available_artifacts,
    build_artifacts_zip,
    display_speaker,
    filter_utterances,
    format_clock,
    format_duration,
    manifest_summary,
    render_transcript_srt,
    render_transcript_txt,
    render_transcript_vtt,
    speaker_badge_class,
)

MAX_UTTERANCES = 300
WORD_TIMING_LIMIT = 100

_TEXT_ARTIFACT_MEDIA_TYPES = {
    "transcript.txt": "text/plain",
    "transcript.srt": "application/x-subrip",
    "transcript.vtt": "text/vtt",
}
_TEXT_ARTIFACT_RENDERERS = {
    "transcript.txt": render_transcript_txt,
    "transcript.srt": render_transcript_srt,
    "transcript.vtt": render_transcript_vtt,
}


def build_transcript_view(record: JobRecord, on_fetch: Callable[[], Any]) -> None:
    """Build the Transcript tab content for a job record.

    Renders the interactive viewer when a transcript is loaded, and the
    contextual placeholder otherwise. ``on_fetch`` is invoked when the user
    clicks "Fetch results" in the succeeded-but-not-fetched placeholder.
    """
    if record.transcript is None:
        _build_placeholder(record, on_fetch)
        return
    _build_viewer(record)


def _build_placeholder(record: JobRecord, on_fetch: Callable[[], Any]) -> None:
    if record.is_busy:
        with ui.element("section").classes("app-card p-10 w-full text-center"):
            with ui.element("div").classes("flex justify-center"):
                ui.spinner("dots", size="3em")
            ui.label(
                "Waiting for the transcription job..."
                if record.is_active
                else "Downloading and verifying results..."
            ).classes("text-lg font-semibold mt-3")
            ui.label(f"Current stage: {record.stage}").classes("muted text-sm mt-1")
            ui.label(
                "Live details are available in the Logs tab while the job runs."
                if record.is_active
                else "Artifacts are downloaded and checked against their SHA256 "
                "before remote cleanup starts."
            ).classes("text-xs muted mt-2")
        return

    if record.normalized_status == "SUCCEEDED":
        with ui.element("section").classes("app-card p-6 w-full"):
            with ui.element("div").classes(
                "alert alert-error" if record.error else "alert alert-info"
            ):
                ui.icon("error" if record.error else "info")
                ui.label(
                    record.error
                    or "The job finished. Its artifacts have not been downloaded yet."
                ).classes("text-sm whitespace-pre-wrap break-all")
            if record.can_fetch:
                ui.button(
                    "Fetch results",
                    color=None,
                    icon="download",
                    on_click=on_fetch,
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
                "Use the Logs tab for details, and Clean up before starting a new job "
                "if you no longer need them."
            ).classes("text-xs muted mt-3")
        return

    with ui.element("section").classes("app-card p-6 w-full"):
        ui.label("No transcript available.").classes("muted text-sm")


def _build_viewer(record: JobRecord) -> None:
    loaded = LoadedRun(
        output_dir=record.output_dir or Path("."),
        manifest=record.manifest or {},
        transcript=record.transcript,
        diarization=record.diarization,
        artifacts=record.artifacts,
    )
    summary = manifest_summary(loaded)
    speakers = loaded.speakers
    utterances = loaded.utterances
    names: dict[str, str] = {}

    with (
        ui.element("section").classes("app-card p-4 w-full"),
        ui.element("div").classes("stats stats-vertical md:stats-horizontal w-full"),
    ):
        _stat("Duration", format_duration(summary["duration"]))
        _stat("Speakers", summary["speakers"])
        _stat("Utterances", summary["utterances"])
        _stat(
            "Languages",
            ", ".join(summary["languages"]) if summary["languages"] else "—",
        )

    def _filter_options() -> dict[str, str]:
        options: dict[str, str] = {"All speakers": "All speakers"}
        for speaker in speakers:
            options[speaker] = display_speaker(speaker, names)
        return options

    def _apply_rename() -> None:
        speaker_filter.set_options(_filter_options(), value=speaker_filter.value)
        render_list.refresh()

    if speakers:
        counts = Counter(str(utterance.get("speaker", "")) for utterance in utterances)
        with ui.element("section").classes("app-card p-4 w-full"):
            ui.label("Speakers").classes("text-sm font-semibold")
            with ui.element("div").classes("flex flex-wrap gap-2 mt-2"):
                for speaker in speakers:
                    _speaker_chip(speaker, counts.get(speaker, 0), speakers, names, _apply_rename)

    downloads = available_artifacts(record.output_dir) if record.output_dir else []
    toolbar_cols = (
        "grid-cols-2 md:grid-cols-[1fr_auto_auto_auto]"
        if downloads
        else "grid-cols-2 md:grid-cols-[1fr_auto_auto]"
    )
    with ui.element("section").classes("app-card p-3 w-full"):
        with ui.element("div").classes(
            f"transcript-toolbar grid {toolbar_cols} gap-2 items-center w-full"
        ):
            search = (
                ui.input(placeholder="Search text or speaker")
                .props("outlined dense clearable debounce=250")
                .classes("w-full")
            )
            speaker_filter = (
                ui.select(options=_filter_options(), value="All speakers", label="Speaker")
                .props("outlined dense")
                .classes("w-full")
            )
            show_words = ui.switch("Word timings", value=False).props("dense")
            if downloads:
                _download_control(downloads, utterances, names, record.output_dir or Path("."))
        result_label = ui.label("").classes("text-xs muted mt-2")

    @ui.refreshable
    def render_list() -> None:
        filtered = filter_utterances(
            utterances,
            query=str(search.value or ""),
            speaker=str(speaker_filter.value or "All speakers"),
        )
        result_label.set_text(f"{len(filtered)} of {len(utterances)} utterances")
        with ui.element("section").classes("app-card p-4 w-full"):
            if not filtered:
                with ui.element("div").classes("empty-state"):
                    ui.icon("search_off").style("font-size: 2rem")
                    ui.label("No utterances match the current filters.")
                return
            with ui.element("div").classes("w-full"):
                shown = filtered[:MAX_UTTERANCES]
                for index, utterance in enumerate(shown):
                    _utterance_row(utterance, index, speakers, names, show_words.value)
            if len(filtered) > MAX_UTTERANCES:
                with ui.element("div").classes("alert alert-info"):
                    ui.icon("info")
                    ui.label(
                        f"Showing the first {MAX_UTTERANCES} of {len(filtered)} "
                        "matching utterances. Narrow the search to see the rest."
                    ).classes("text-xs")
            if show_words.value and len(filtered) > WORD_TIMING_LIMIT:
                with ui.element("div").classes("alert alert-info"):
                    ui.icon("info")
                    ui.label(
                        f"Word timings are shown for the first {WORD_TIMING_LIMIT} "
                        "matching utterances. Narrow the search to see more."
                    ).classes("text-xs")

    search.on_value_change(lambda _e: render_list.refresh())
    speaker_filter.on_value_change(lambda _e: render_list.refresh())
    show_words.on_value_change(lambda _e: render_list.refresh())
    render_list()


def _stat(title: str, value: Any) -> None:
    with ui.element("div").classes("stat"):
        ui.label(title).classes("stat-title")
        ui.label(str(value)).classes("stat-value")


def _speaker_chip(
    speaker: str,
    count: int,
    speakers: list[str],
    names: dict[str, str],
    on_rename: Callable[[], None],
) -> None:
    with ui.element("div").classes("flex items-center gap-2"):
        root = ui.element("span").classes("speaker-chip")

        def render() -> None:
            root.clear()
            with root:
                badge = ui.label(display_speaker(speaker, names)).classes(
                    f"badge {speaker_badge_class(speaker, speakers)}"
                )
                if speaker in names:
                    badge.tooltip(speaker)
                ui.button(
                    icon="edit",
                    color=None,
                    on_click=lambda: begin_edit(),
                ).props("flat no-caps").classes("btn btn-ghost btn-xs")

        def begin_edit() -> None:
            root.clear()
            with root:
                editor = (
                    ui.input(value=display_speaker(speaker, names))
                    .props("outlined dense autofocus")
                    .classes("w-32")
                )
                finished = {"done": False}

                def finish(*, commit: bool) -> None:
                    if finished["done"]:
                        return
                    finished["done"] = True
                    value = str(editor.value or "").strip()
                    if commit and value:
                        names[speaker] = value
                        on_rename()
                    render()

                editor.on("keydown.enter", lambda _e: finish(commit=True))
                editor.on("keydown.esc", lambda _e: finish(commit=False))
                editor.on("blur", lambda _e: finish(commit=True))
                editor.run_method("focus")

        render()
        ui.label(str(count)).classes("text-xs muted")


def _utterance_row(
    utterance: dict[str, Any],
    index: int,
    speakers: list[str],
    names: dict[str, str],
    show_words: bool,
) -> None:
    with ui.element("article").classes(
        "utterance w-full border-t border-base-200 first:border-t-0"
    ):
        with ui.element("div").classes("flex items-center gap-2 flex-wrap"):
            ui.label(display_speaker(str(utterance["speaker"]), names)).classes(
                f"badge badge-sm {speaker_badge_class(str(utterance['speaker']), speakers)}"
            )
            ui.label(
                f"{format_clock(utterance['start'])} – {format_clock(utterance['end'])}"
            ).classes("mono text-xs muted")
            if utterance.get("language"):
                ui.label(str(utterance["language"])).classes(
                    "badge badge-ghost badge-xs"
                )
            ui.label(format_duration(utterance["duration"])).classes(
                "text-xs muted ml-auto"
            )
        text = str(utterance.get("text", "")).strip()
        ui.label(text or "(no speech text)").classes("transcript-text mt-1")
        words = utterance.get("words") or []
        if show_words and words and index < WORD_TIMING_LIMIT:
            with ui.element("div").classes("flex flex-wrap gap-1 mt-2"):
                for word in words:
                    ui.label(str(word.get("text", ""))).classes("word-chip").tooltip(
                        f"{format_clock(word.get('start'))} – "
                        f"{format_clock(word.get('end'))}"
                    )


def _download_control(
    downloads: list[tuple[str, str, Path]],
    utterances: list[dict[str, Any]],
    names: dict[str, str],
    output_dir: Path,
) -> None:
    with (
        ui.button("Download", color=None, icon="download")
        .props("no-caps")
        .classes("btn btn-outline btn-sm justify-self-end"),
        ui.menu().classes("p-2").style("min-width: 14rem") as menu,
    ):
        checkboxes: dict[str, ui.checkbox] = {}
        count_label = ui.label("0 selected").classes("text-xs muted")

        def _update_footer() -> None:
            count = sum(1 for box in checkboxes.values() if bool(box.value))
            count_label.set_text(f"{count} selected")
            if count:
                confirm_button.enable()
            else:
                confirm_button.disable()

        def _download() -> None:
            chosen = [
                name for name, _label, _path in downloads if bool(checkboxes[name].value)
            ]
            if not chosen:
                return
            if len(chosen) == 1:
                name = chosen[0]
                renderer = _TEXT_ARTIFACT_RENDERERS.get(name)
                if renderer is not None:
                    ui.download.content(
                        renderer(utterances, names),
                        name,
                        _TEXT_ARTIFACT_MEDIA_TYPES[name],
                    )
                else:
                    path = next(p for n, _l, p in downloads if n == name)
                    ui.download.file(path, name)
            else:
                data = build_artifacts_zip(output_dir, chosen, utterances, names)
                ui.download.content(
                    data,
                    f"{output_dir.name}-artifacts.zip",
                    "application/zip",
                )
            menu.close()

        for name, label, _path in downloads:
            box = ui.checkbox(label, value=False).props("dense").classes("text-sm")
            checkboxes[name] = box
            box.on_value_change(lambda _e: _update_footer())
        with ui.element("div").classes(
            "flex items-center justify-between gap-2 pt-2 mt-2 border-t border-base-200"
        ):
            confirm_button = (
                ui.button("Download", color=None, on_click=_download)
                .props("unelevated no-caps")
                .classes("btn btn-primary btn-xs")
                .disable()
            )
