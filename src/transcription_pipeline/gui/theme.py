from __future__ import annotations

from nicegui import ui

DAISYUI_CSS = "https://cdn.jsdelivr.net/npm/daisyui@5/daisyui.css"
DAISYUI_THEMES = "https://cdn.jsdelivr.net/npm/daisyui@5/themes.css"
THEME = "corporate"

_CUSTOM_CSS = """
html, body {
    min-height: 100%;
}
body {
    background-color: var(--color-base-200);
    color: var(--color-base-content);
}
.nicegui-content {
    padding: 0;
}
.app-shell {
    width: 100%;
    max-width: 80rem;
    margin: 0 auto;
    padding: 1.25rem;
}
.app-header {
    background-color: var(--color-base-100);
    border-bottom: 1px solid var(--color-base-300);
}
.app-card {
    background-color: var(--color-base-100);
    border: 1px solid var(--color-base-300);
    border-radius: 0.9rem;
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.04);
}
.muted {
    color: color-mix(in oklch, var(--color-base-content) 55%, transparent);
}
.mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
.utterance {
    padding: 0.65rem 0.25rem;
    border-radius: 0.5rem;
}
.utterance:hover {
    background-color: color-mix(in oklch, var(--color-base-200) 45%, transparent);
}
.dropzone {
    border: 2px dashed color-mix(in oklch, var(--color-base-content) 20%, transparent);
    border-radius: 0.9rem;
    padding: 2rem 1rem;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
.dropzone:hover,
.dropzone-drag {
    border-color: var(--color-primary);
    background-color: color-mix(in oklch, var(--color-primary) 6%, transparent);
}
.file-chip {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    border: 1px solid var(--color-base-300);
    border-radius: 0.6rem;
    padding: 0.5rem 0.75rem;
}
.speaker-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
}
.link-quiet {
    background: none;
    border: none;
    padding: 0;
    font-size: 0.8rem;
    color: color-mix(in oklch, var(--color-base-content) 55%, transparent);
    cursor: pointer;
    text-decoration: underline dotted;
    text-underline-offset: 3px;
}
.link-quiet:hover {
    color: var(--color-base-content);
}
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
    padding: 2rem 1rem;
    text-align: center;
    color: color-mix(in oklch, var(--color-base-content) 55%, transparent);
}
.transcript-text {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    line-height: 1.55;
}
.word-chip {
    border: 1px solid var(--color-base-300);
    border-radius: 0.45rem;
    padding: 0.1rem 0.35rem;
    font-size: 0.75rem;
    color: color-mix(in oklch, var(--color-base-content) 75%, transparent);
}
.nicegui-log {
    max-height: 32rem;
    overflow: auto;
    padding: 0.8rem;
    border-radius: 0.75rem;
    border: 1px solid var(--color-base-300);
    background-color: var(--color-base-300);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    font-size: 0.78rem;
    line-height: 1.45;
}
.q-field--outlined .q-field__control {
    border-radius: 0.6rem;
}
.q-field--outlined .q-field__control:before {
    border-color: color-mix(in oklch, var(--color-base-content) 22%, transparent);
}
.q-field--outlined.q-field--focused .q-field__control:after {
    border-color: var(--color-primary);
}
.q-btn.btn {
    text-transform: none;
    letter-spacing: normal;
    min-height: 0;
}
.steps .step {
    min-width: 0;
}
.transcript-toolbar .q-field {
    margin: 0;
}
.q-uploader.dropzone {
    width: 100%;
    max-height: none;
    background: transparent;
    box-shadow: none;
}
.q-uploader.dropzone > .q-uploader__header {
    position: static;
    height: 0;
    min-height: 0;
    margin: 0;
    padding: 0;
    overflow: hidden;
    background: transparent;
    color: inherit;
    border: none;
}
.q-uploader.dropzone .q-uploader__header .q-btn {
    position: static;
}
.q-uploader.dropzone .q-uploader__input {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 5;
    cursor: pointer;
}
.q-uploader.dropzone .q-uploader__list {
    padding: 0;
    min-height: 0;
    pointer-events: none;
}
.q-uploader.dropzone .q-uploader__dnd,
.q-uploader.dropzone .q-uploader__overlay {
    background: transparent;
}
.q-uploader.dropzone.q-uploader--dnd {
    border-color: var(--color-primary);
    background-color: color-mix(in oklch, var(--color-primary) 6%, transparent);
}
.tabs-box .q-tab.q-tab--active {
    background-color: var(--tab-bg, var(--color-base-100));
    color: var(--color-base-content);
}
.footer-note {
    font-size: 0.8rem;
    color: color-mix(in oklch, var(--color-base-content) 55%, transparent);
}
"""


def apply_theme() -> None:
    """Load DaisyUI and apply the GUI theme to the current page."""
    ui.add_head_html(
        f'<link href="{DAISYUI_CSS}" rel="stylesheet" type="text/css" />'
        f'<link href="{DAISYUI_THEMES}" rel="stylesheet" type="text/css" />'
        f"<script>document.documentElement.setAttribute('data-theme', '{THEME}');</script>"
        f"<style>{_CUSTOM_CSS}</style>"
    )
