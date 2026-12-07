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
    border: 1px solid var(--color-base-300);
    border-radius: 0.75rem;
    padding: 0.75rem 0.9rem;
    background-color: var(--color-base-100);
}
.utterance:hover {
    background-color: color-mix(in oklch, var(--color-base-200) 55%, var(--color-base-100));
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
