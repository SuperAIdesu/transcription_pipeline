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
)

MAX_UTTERANCES = 300
WORD_TIMING_LIMIT = 100

# Eight readable inks for speaker identity, rotated by position in the run.
SPEAKER_INKS = (
    "#2A43C8",
    "#0F766E",
    "#9F1239",
    "#9A3412",
    "#3F6212",
    "#6D28D9",
    "#0C4A6E",
    "#475569",
)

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


def _speaker_ink(speaker: str, speakers: list[str]) -> str:
    ordered = sorted(set(speakers))
    try:
        index = ordered.index(str(speaker))
    except ValueError:
        index = 0
    return SPEAKER_INKS[index % len(SPEAKER_INKS)]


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
        with ui.element("section").classes(
            "sheet p-12 w-full flex flex-col items-center gap-3 text-center"
        ):
            with ui.element("div").classes("eq eq--lg"):
                for _ in range(5):
                    ui.element("span")
            ui.label(
                "Transcribing" if record.is_active else "Downloading results"
            ).classes("text-lg font-semibold tracking-tight")
            if record.is_active:
                ui.label(record.stage).classes("muted text-sm")
            with ui.element("div").classes("note"):
                ui.label(
                    "Follow live details in Logs."
                    if record.is_active
                    else "Artifacts are verified before cleanup."
                )
        return

    if record.normalized_status == "SUCCEEDED":
        with ui.element("section").classes("sheet p-6 w-full"):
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
        with ui.element("section").classes("sheet p-6 w-full"):
            with ui.element("div").classes("alert alert-error"):
                ui.icon("error")
                ui.label(
                    record.error or f"The job ended with status {record.status}."
                ).classes("text-sm whitespace-pre-wrap break-all")
            with ui.element("div").classes("note mt-3"):
                ui.label(
                    "Remote artifacts are kept after a failure so they can be "
                    "inspected. Use the Logs tab for details, and Clean up "
                    "before starting a new job if you no longer need them."
                )
        return

    with ui.element("section").classes("sheet p-6 w-full"):
        ui.label("No transcript available.").classes("muted text-sm")


def _meta_row(label: str, value: Any) -> None:
    with ui.row().classes("w-full items-baseline justify-between gap-3"):
        ui.label(label).classes("text-xs muted")
        ui.label(str(value)).classes("mono text-[13px]")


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
    downloads = available_artifacts(record.output_dir) if record.output_dir else []

    with ui.element("div").classes(
        "w-full grid grid-cols-1 lg:grid-cols-[17rem_1fr] gap-6 items-start"
    ):

        # ---- instrument rail: facts, speakers, controls ----
        with ui.element("aside").classes("w-full flex flex-col gap-4"):
            with ui.element("div").classes("flex flex-col gap-1.5"):
                _meta_row("Duration", format_duration(summary["duration"]))
                _meta_row("Speakers", summary["speakers"])
                _meta_row("Utterances", summary["utterances"])
                _meta_row(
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
                counts = Counter(
                    str(utterance.get("speaker", "")) for utterance in utterances
                )
                with ui.element("div").classes("flex flex-col gap-1.5"):
                    ui.label("Speakers").classes("text-xs muted")
                    with ui.element("div").classes("flex flex-col gap-1"):
                        for speaker in speakers:
                            _speaker_chip(
                                speaker,
                                counts.get(speaker, 0),
                                speakers,
                                names,
                                _apply_rename,
                            )

            with ui.element("div").classes("flex flex-col gap-2"):
                search = (
                    ui.input(placeholder="Search text or speaker")
                    .props("outlined dense clearable debounce=250")
                    .classes("w-full")
                )
                speaker_filter = (
                    ui.select(
                        options=_filter_options(), value="All speakers", label="Speaker"
                    )
                    .props("outlined dense")
                    .classes("w-full")
                )
                with ui.row().classes("w-full items-center justify-between gap-2"):
                    show_words = ui.switch("Word timings", value=False).props("dense")
                    if downloads:
                        _download_control(
                            downloads, utterances, names, record.output_dir or Path(".")
                        )

        # ---- the document ----
        with ui.element("section").classes("sheet w-full p-5 sm:p-8"):
            result_label = ui.label("").classes("text-xs muted")

            @ui.refreshable
            def render_list() -> None:
                filtered = filter_utterances(
                    utterances,
                    query=str(search.value or ""),
                    speaker=str(speaker_filter.value or "All speakers"),
                )
                result_label.set_text(f"{len(filtered)} of {len(utterances)} utterances")
                if not filtered:
                    with ui.element("div").classes("empty-state"):
                        ui.icon("search_off").style("font-size: 2rem")
                        ui.label("No utterances match the current filters.")
                    return
                with ui.element("div").classes("w-full"):
                    shown = filtered[:MAX_UTTERANCES]
                    for index, utterance in enumerate(shown):
                        _utterance_row(
                            utterance, index, speakers, names, show_words.value
                        )
                if len(filtered) > MAX_UTTERANCES:
                    with ui.element("div").classes("note mt-3"):
                        ui.label(
                            f"Showing the first {MAX_UTTERANCES} of {len(filtered)} "
                            "matching utterances. Narrow the search to see the rest."
                        )
                if show_words.value and len(filtered) > WORD_TIMING_LIMIT:
                    with ui.element("div").classes("note mt-2"):
                        ui.label(
                            f"Word timings are shown for the first "
                            f"{WORD_TIMING_LIMIT} matching utterances. Narrow the "
                            "search to see more."
                        )

            search.on_value_change(lambda _e: render_list.refresh())
            speaker_filter.on_value_change(lambda _e: render_list.refresh())
            show_words.on_value_change(lambda _e: render_list.refresh())
            render_list()


def _speaker_chip(
    speaker: str,
    count: int,
    speakers: list[str],
    names: dict[str, str],
    on_rename: Callable[[], None],
) -> None:
    ink = _speaker_ink(speaker, speakers)
    with ui.element("div").classes("flex items-center gap-2 min-w-0"):
        root = ui.element("div").classes("flex items-center gap-1.5 min-w-0")

        def render() -> None:
            root.clear()
            with root:
                ui.element("span").classes("speaker-dot").style(f"background:{ink}")
                name_label = ui.label(display_speaker(speaker, names)).classes(
                    "text-sm font-semibold truncate"
                )
                if speaker in names:
                    name_label.tooltip(speaker)
                ui.button(
                    icon="edit",
                    color=None,
                    on_click=lambda: begin_edit(),
                ).props("flat no-caps round dense").classes(
                    "btn btn-ghost btn-xs shrink-0"
                )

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
        ui.label(str(count)).classes("text-xs muted shrink-0")


def _utterance_row(
    utterance: dict[str, Any],
    index: int,
    speakers: list[str],
    names: dict[str, str],
    show_words: bool,
) -> None:
    ink = _speaker_ink(str(utterance["speaker"]), speakers)
    with ui.element("article").classes("utterance"):
        with ui.element("div").classes("gutter"):
            ui.label(format_clock(utterance["start"])).classes(
                "mono text-[11px] muted"
            )
            ui.label(display_speaker(str(utterance["speaker"]), names)).classes(
                "speaker-name"
            ).style(f"color:{ink}")
            if utterance.get("language"):
                ui.label(str(utterance["language"])).classes("text-[10px] muted")
        text = str(utterance.get("text", "")).strip()
        ui.label(text or "—").classes("transcript-text")
        words = utterance.get("words") or []
        if show_words and words and index < WORD_TIMING_LIMIT:
            with ui.element("div").classes("flex flex-wrap gap-x-2 gap-y-0.5 mt-1"):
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
        .classes("btn btn-outline btn-sm"),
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
            "flex items-center justify-between gap-2 pt-2 mt-2 border-t border-base-300"
        ):
            confirm_button = (
                ui.button("Download selected", color=None, on_click=_download)
                .props("unelevated no-caps")
                .classes("btn btn-primary btn-xs")
                .disable()
            )
