from __future__ import annotations

from nicegui import ui

DAISYUI_CSS = "https://cdn.jsdelivr.net/npm/daisyui@5/daisyui.css"
DAISYUI_THEMES = "https://cdn.jsdelivr.net/npm/daisyui@5/themes.css"
FONTS_CSS = (
    "https://fonts.googleapis.com/css2"
    "?family=Archivo:wght@400;500;600;700"
    "&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400"
    "&family=Fragment+Mono"
    "&display=swap"
)
THEME = "corporate"

# Design tokens — the "engineer's desk" plan:
#   desk #ECEDE8 · sheet #FCFCFA · ink #1B1C1F · hairline #DCDCD5 · rec #C22F1E
# Speaker inks live in transcript_view.py (SPEAKER_INKS); the semantic colors
# below are drawn from the same family so alerts and lanes feel like one system.
_CUSTOM_CSS = """
/* ---- theme: instrument overrides on the loaded daisyUI theme ---- */
[data-theme="corporate"] {
    --color-base-100: #FCFCFA;
    --color-base-200: #ECEDE8;
    --color-base-300: #DCDCD5;
    --color-base-content: #1B1C1F;
    --color-primary: #1B1C1F;
    --color-primary-content: #FCFCFA;
    --color-secondary: #0C4A6E;
    --color-secondary-content: #FCFCFA;
    --color-accent: #0F766E;
    --color-accent-content: #FCFCFA;
    --color-neutral: #1B1C1F;
    --color-neutral-content: #FCFCFA;
    --color-info: #0C4A6E;
    --color-info-content: #FCFCFA;
    --color-success: #0F766E;
    --color-success-content: #FCFCFA;
    --color-warning: #9A3412;
    --color-warning-content: #FCFCFA;
    --color-error: #B3261E;
    --color-error-content: #FCFCFA;
    --radius-selector: 0.5rem;
    --radius-field: 0.375rem;
    --radius-box: 0.5rem;
    --rec: #C22F1E;
}
html, body {
    min-height: 100%;
}
body {
    background-color: var(--color-base-200);
    color: var(--color-base-content);
    font-family: "Archivo", system-ui, sans-serif;
}
.nicegui-content {
    padding: 0;
}

/* ---- typography ---- */
.mono {
    font-family: "Fragment Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.92em;
}
.muted {
    color: var(--color-base-content);
    opacity: 0.55;
}
.note {
    font-size: 0.78rem;
    color: var(--color-base-content);
    opacity: 0.55;
}

/* ---- surfaces: sheet on desk; hairlines, not boxed cards ---- */
.sheet {
    background-color: var(--color-base-100);
    border: 1px solid var(--color-base-300);
    border-radius: var(--radius-box);
}
.sheet-divider {
    border-top: 1px solid var(--color-base-300);
    height: 0;
}
.app-header {
    background-color: var(--color-base-100);
    border-bottom: 1px solid var(--color-base-300);
}

/* ---- the equalizer motif ---- */
.eq {
    display: inline-flex;
    align-items: flex-end;
    gap: 2px;
    height: 1rem;
    color: var(--color-base-content);
}
.eq span {
    width: 3px;
    border-radius: 1px;
    background-color: currentColor;
}
.eq--lg {
    height: 2rem;
    gap: 3px;
}
.eq--lg span {
    width: 4px;
    border-radius: 2px;
}
.eq--static span:nth-child(1) { height: 40%; }
.eq--static span:nth-child(2) { height: 75%; }
.eq--static span:nth-child(3) { height: 100%; }
.eq--static span:nth-child(4) { height: 55%; }
.eq--static span:nth-child(5) { height: 85%; }
/* the animated variant is the live signal: recording crimson */
.eq:not(.eq--static) {
    color: var(--rec);
}
@keyframes eq-bounce {
    0%, 100% { height: 22%; }
    50% { height: 100%; }
}
.eq:not(.eq--static) span:nth-child(1) { animation: eq-bounce 1.1s ease-in-out infinite; }
.eq:not(.eq--static) span:nth-child(2) { animation: eq-bounce 0.9s ease-in-out 0.12s infinite; }
.eq:not(.eq--static) span:nth-child(3) { animation: eq-bounce 1.3s ease-in-out 0.06s infinite; }
.eq:not(.eq--static) span:nth-child(4) { animation: eq-bounce 0.8s ease-in-out 0.18s infinite; }
.eq:not(.eq--static) span:nth-child(5) { animation: eq-bounce 1.0s ease-in-out 0.03s infinite; }
@media (prefers-reduced-motion: reduce) {
    .eq:not(.eq--static) span {
        animation: none;
        height: 45%;
    }
}

/* ---- speakers: ink text + colored dot/name; color is never the only carrier ---- */
.speaker-dot {
    display: inline-block;
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 9999px;
    flex: none;
}

/* ---- transcript turns: timecode/speaker gutter + document text ---- */
.utterance {
    display: grid;
    grid-template-columns: minmax(5.5rem, 7.5rem) 1fr;
    column-gap: 1rem;
    padding: 0.6rem 0;
    border-top: 1px solid color-mix(in oklch, var(--color-base-300) 70%, transparent);
}
.utterance:first-child {
    border-top: none;
}
.gutter {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    min-width: 0;
}
.speaker-name {
    font-weight: 600;
    font-size: 0.8rem;
    line-height: 1.3;
    overflow-wrap: anywhere;
}
.transcript-text {
    font-family: "Newsreader", Georgia, serif;
    font-size: 1.05rem;
    line-height: 1.6;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    padding-top: 0.05rem;
}
@media (max-width: 30rem) {
    .utterance {
        grid-template-columns: 1fr;
        row-gap: 0.2rem;
    }
    .gutter {
        flex-direction: row;
        align-items: baseline;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
}
.word-chip {
    border: 1px solid var(--color-base-300);
    border-radius: 0.45rem;
    padding: 0.1rem 0.35rem;
    font-size: 0.75rem;
    font-family: "Fragment Mono", ui-monospace, monospace;
    color: var(--color-base-content);
    opacity: 0.75;
}

/* ---- upload dropzone (Quasar QUploader bridging, see new_job.py) ---- */
.dropzone {
    border: 2px dashed color-mix(in oklch, var(--color-base-content) 20%, transparent);
    border-radius: var(--radius-box);
    padding: 2.5rem 1rem;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
.dropzone:hover,
.dropzone-drag {
    border-color: var(--rec);
    background-color: color-mix(in oklch, var(--rec) 5%, transparent);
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
.q-uploader.dropzone .q-uploader__input:focus-visible {
    outline: 2px solid var(--rec);
    outline-offset: -2px;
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
    border-color: var(--rec);
    background-color: color-mix(in oklch, var(--rec) 5%, transparent);
}
.file-chip {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    border: 1px solid var(--color-base-300);
    border-radius: var(--radius-field);
    padding: 0.5rem 0.75rem;
}
.link-quiet {
    background: none;
    border: none;
    padding: 0;
    font-size: 0.8rem;
    color: var(--color-base-content);
    opacity: 0.55;
    cursor: pointer;
    text-decoration: underline dotted;
    text-underline-offset: 3px;
}
.link-quiet:hover {
    opacity: 1;
}
.link-quiet:focus-visible,
.btn:focus-visible {
    outline: 2px solid var(--rec);
    outline-offset: 2px;
}
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
    padding: 2rem 1rem;
    text-align: center;
    opacity: 0.6;
}

/* ---- Quasar blending ---- */
.q-field--outlined .q-field__control {
    border-radius: var(--radius-field);
}
.q-field--outlined .q-field__control:before {
    border-color: color-mix(in oklch, var(--color-base-content) 22%, transparent);
}
.q-field--outlined.q-field--focused .q-field__control:after {
    border-color: var(--rec);
}
.q-btn.btn {
    text-transform: none;
    letter-spacing: normal;
    min-height: 0;
    font-family: "Archivo", system-ui, sans-serif;
}
/* Quasar never sets daisyUI's tab state classes; mirror the active look */
.tabs-line .q-tab.q-tab--active {
    color: var(--color-base-content);
    box-shadow: inset 0 -2px 0 var(--color-base-content);
}
.tabs-box .q-tab.q-tab--active {
    background-color: var(--color-base-100);
    color: var(--color-base-content);
}
.nicegui-log {
    max-height: 32rem;
    overflow: auto;
    padding: 0.8rem;
    border-radius: var(--radius-box);
    border: 1px solid var(--color-base-300);
    background-color: var(--color-base-100);
    font-family: "Fragment Mono", ui-monospace, monospace;
    font-size: 0.78rem;
    line-height: 1.45;
}
.footer-note {
    font-size: 0.8rem;
    opacity: 0.55;
}
"""


def apply_theme() -> None:
    """Load DaisyUI, the design tokens, and apply the theme to the current page."""
    ui.add_head_html(
        f'<link href="{DAISYUI_CSS}" rel="stylesheet" type="text/css" />'
        f'<link href="{DAISYUI_THEMES}" rel="stylesheet" type="text/css" />'
        f'<link href="{FONTS_CSS}" rel="stylesheet" type="text/css" />'
        f"<script>document.documentElement.setAttribute('data-theme', '{THEME}');</script>"
        f"<style>{_CUSTOM_CSS}</style>"
    )
