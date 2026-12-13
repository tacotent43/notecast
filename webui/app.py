"""Notecast web console — 'GO!' theatre lighting desk.

Graphite zones, one acid accent lit only where the machine is alive,
glass panels, cue stack, batch rail with a travelling light.
"""
import atexit
import html
import os
import shutil
import tempfile

import torch
from nicegui import app, ui
from nicegui.events import MultiUploadEventArguments, UploadEventArguments

from transcription.audio_transcription import _fmt_duration
from webui.console import Console
from webui.live import LivePanel
from webui.state import STATE

MODELS = [
    "openai/whisper-large-v3-turbo",
    "openai/whisper-large-v2",
    "openai/whisper-medium",
    "openai/whisper-small",
    "openai/whisper-tiny",
]

UPLOAD_DIR = tempfile.mkdtemp(prefix="notecast_uploads_")
atexit.register(shutil.rmtree, UPLOAD_DIR, True)

_ASSETS = os.path.join(os.path.dirname(__file__), "assets")
app.add_static_files("/notecast-assets", _ASSETS)

FONT_FACES = """
@font-face{font-family:'Iosevka';font-style:normal;font-weight:400;
  font-display:swap;src:url('/notecast-assets/fonts/iosevka-400.woff2') format('woff2')}
@font-face{font-family:'Iosevka';font-style:normal;font-weight:600;
  font-display:swap;src:url('/notecast-assets/fonts/iosevka-600.woff2') format('woff2')}
@font-face{font-family:'Iosevka';font-style:normal;font-weight:700;
  font-display:swap;src:url('/notecast-assets/fonts/iosevka-700.woff2') format('woff2')}
"""

CSS = """
:root {
  /* graphite zone ramp — the only tones this desk ships */
  --z0:#0b0d0e; --z1:#101214; --z2:#15181a; --z3:#1b1e21; --z4:#22262a;
  --z5:#2b3035; --z6:#363c42; --z7:#49515a; --z8:#646d76; --z9:#8a939c;
  --z10:#b3bbc2;
  --acid:#c8fa3c; --acid-ink:#141a06; --acid-dim:rgba(200,250,60,.14);
  --acid-line:rgba(200,250,60,.38); --glow:0 0 16px rgba(200,250,60,.30);
  --ok:#41d98d; --bad:#ff5f45; --warn:#ffb347;
  --font-label:'Iosevka',ui-monospace,monospace;
  --font-body:'Iosevka',ui-monospace,monospace;
  --font-mono:'Iosevka',ui-monospace,monospace;
}
html { background:var(--z0); }
body { font-family:var(--font-body); color:var(--z10); }
::selection { background:var(--acid-line); color:#fff; }
* { scrollbar-width:thin; scrollbar-color:var(--z6) transparent; }

.desk { background:
    radial-gradient(1200px 500px at 50% -10%, var(--z2), transparent 70%),
    var(--z0);
    height:100vh; overflow:hidden; }
/* nicegui wraps pages in q-page with min-height:100vh + q-page-container offset —
   flatten the wrappers so the desk is the exact viewport box */
.q-page-container { padding-top:0 !important; }
.q-page { min-height:100vh !important; }
.nicegui-content { height:100%; padding:0 !important; gap:0; }
.q-layout__section--marginal { background:transparent !important; }
header, footer { background:transparent !important; }

/* top rail */
.railbar { border-bottom:1px solid var(--z4); background:var(--z1); }
.wordmark { font-family:var(--font-label); font-weight:700; font-size:26px;
    letter-spacing:.14em; color:var(--z10); text-transform:uppercase; }
.wordmark em { font-style:normal; color:var(--acid); }
.chip { font-family:var(--font-mono); font-size:11px; color:var(--z9);
    border:1px solid var(--z5); border-radius:3px; padding:2px 8px;
    background:var(--z2); letter-spacing:.04em; }
.led { width:10px; height:10px; border-radius:50%; background:var(--z7); }
.led.on  { background:var(--acid); box-shadow:var(--glow);
    animation:breathe 1.6s ease-in-out infinite; }
.led.ok  { background:var(--ok); }

/* panels (glass) */
.panel { background:linear-gradient(180deg,var(--z3),var(--z2));
    border:1px solid var(--z5); border-radius:6px;
    box-shadow:0 10px 30px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.04);
    overflow-y:auto; overflow-x:hidden; scrollbar-width:thin; }
.panel-label { font-family:var(--font-label); font-weight:600; font-size:12px;
    letter-spacing:.22em; text-transform:uppercase; color:var(--z9); }

/* cue stack */
.cue { display:grid; grid-template-columns:3.2rem 1fr 7.5rem 2.2rem;
    align-items:center; gap:.6rem; padding:.55rem .8rem;
    background:var(--z2); border:1px solid var(--z4); border-radius:5px;
    transition:border-color .2s, background .2s; }
.cue:hover { border-color:var(--z6); }
.cue.running { border-color:var(--acid-line); background:
    linear-gradient(90deg, var(--acid-dim), var(--z2) 40%); }
.cue.failed { border-color:rgba(255,95,69,.4); }
.cue-no { font-family:var(--font-mono); font-weight:700; font-size:13px;
    color:var(--z7); }
.cue.running .cue-no { color:var(--acid); text-shadow:var(--glow); }
.cue-name { font-size:14px; font-weight:500; color:var(--z10);
    overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.cue-state { font-family:var(--font-label); font-weight:600;
    font-size:12px; letter-spacing:.18em; text-transform:uppercase;
    display:flex; align-items:center; justify-content:flex-end; gap:.45rem; }
.dot { width:8px; height:8px; border-radius:50%; border:1.5px solid var(--z8); }
.dot.queued { background:transparent; }
.dot.running { background:var(--acid); border-color:var(--acid);
    box-shadow:var(--glow); animation:breathe 1.6s ease-in-out infinite; }
.dot.done { background:var(--ok); border-color:var(--ok); }
.dot.failed { background:var(--bad); border-color:var(--bad); }
.dot.skipped { background:var(--warn); border-color:var(--warn); }
.st-queued { color:var(--z8); } .st-running { color:var(--acid); }
.st-done { color:var(--ok); } .st-failed { color:var(--bad); }
.st-skipped { color:var(--warn); }

/* batch rail */
.rail { position:relative; height:24px; border:1px solid var(--z5);
    border-radius:4px; background:var(--z1); overflow:hidden;
    padding:6px; }
.rail-inner { display:flex; gap:2px; height:100%; }
.rail .tick { flex:1 1 auto; height:10px; background:var(--z5);
    border-radius:1px; min-width:2px; }
.rail .tick.lit { background:var(--z8); }
.rail .tick.hot { background:var(--acid); box-shadow:var(--glow); }
.rail.live::after { content:''; position:absolute; inset:0; width:18%;
    background:linear-gradient(90deg,transparent,rgba(200,250,60,.16),transparent);
    animation:travel 2.4s linear infinite; }
.railmeter { font-family:var(--font-mono); font-size:12px; color:var(--z9);
    letter-spacing:.05em; font-variant-numeric:tabular-nums; }

/* controls — start/stop: identical geometry, opposite intent */
.go, .stop { flex:1 1 0; min-width:0; min-height:48px; border-radius:5px;
    padding:0 !important;
    font-family:var(--font-label) !important; font-weight:700;
    letter-spacing:.22em !important; font-size:14px !important; }
.go { background:var(--acid) !important; color:var(--acid-ink) !important;
    border:1px solid transparent; }
.go:hover { filter:brightness(1.08); box-shadow:var(--glow); }
.go[disabled] { background:var(--z5) !important; color:var(--z8) !important;
    box-shadow:none; }
.stop { background:transparent !important;
    color:var(--bad) !important; border:1px solid rgba(255,95,69,.5) !important; }
.stop[disabled] { color:var(--z7) !important; border-color:var(--z5) !important; }
.qbtn { font-family:var(--font-label) !important; letter-spacing:.14em; }

/* view switch (segmented) */
.seg { font-family:var(--font-label); font-weight:600; letter-spacing:.18em;
    text-transform:uppercase; font-size:12px; color:var(--z8);
    background:var(--z2); border:1px solid var(--z4); border-radius:999px;
    min-height:30px; padding:0 16px; transition:color .15s, border-color .15s; }
.seg:hover { color:var(--z10); }
.seg .q-btn__content { gap:8px; }
.seg-on { color:var(--acid) !important; border-color:var(--acid-line);
    box-shadow:0 0 14px rgba(200,250,60,.12); }
.cuelist { flex:1 1 auto; min-height:0; overflow-y:auto; scrollbar-width:thin; }

/* quasar restyle */
.q-field__control { color:var(--z10) !important; }
.q-field--outlined .q-field__control { background:var(--z2); }
.q-field--outlined .q-field__control:before { border-color:var(--z5); }
.q-field--focused .q-field__control:before { border-color:var(--acid) !important; }
.q-field__marginal { color:var(--z9) !important; }
.q-field__label { color:var(--z8) !important; font-family:var(--font-label);
    letter-spacing:.12em; text-transform:uppercase; }
.q-uploader { color:var(--z10); border:1px dashed var(--z6);
    background:var(--z2); border-radius:6px; }
.q-uploader__header { background:var(--z3); }
.q-uploader__spinner, .q-uploader__expand-icon, .q-uploader__header { color:var(--z9); }
.q-uploader__filename { color:var(--z9); }
:focus-visible { outline:2px solid var(--acid-line); outline-offset:2px; }

/* log ticker */
.logbox { font-family:var(--font-mono); font-size:12px; line-height:1.55;
    background:var(--z1); border:1px solid var(--z4); border-radius:6px;
    color:var(--z9); padding:8px 12px; }
.console { white-space:pre-wrap; word-break:break-word; overflow-y:auto; }
.logbox .t { color:#ffd93b; font-weight:600; }
.logbox .err { color:var(--bad); } .logbox .warn { color:var(--warn); }
.logbox .ok { color:var(--ok); }
.qbtn.danger { color:var(--bad) !important; letter-spacing:.18em; }

.empty { border:1px dashed var(--z6); border-radius:6px; color:var(--z8);
    font-family:var(--font-label); letter-spacing:.22em; text-transform:uppercase;
    font-size:13px; padding:2.2rem; text-align:center; background:var(--z1); }

@keyframes breathe { 0%,100%{opacity:.5} 50%{opacity:1} }
@keyframes travel { from{transform:translateX(-120%)} to{transform:translateX(680%)} }
@media (prefers-reduced-motion:reduce) {
  .rail.live::after, .led.on, .dot.running { animation:none; } }
"""

STATUS_LABEL = {
    "queued": "STANDBY", "running": "LIVE", "done": "PRINTED",
    "failed": "FAILED", "skipped": "HELD",
}


def _device_options() -> list[str]:
    options = []
    if torch.cuda.is_available():
        options.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        options.append("mps")
    options.append("cpu")
    return options


async def _save_uploads(files) -> None:
    saved = 0
    for upload in files:
        base = os.path.basename(upload.name or "file")
        name, ext = os.path.splitext(base)
        candidate, counter = base, 1
        path = os.path.join(UPLOAD_DIR, candidate)
        while os.path.exists(path):
            candidate = f"{name} ({counter}){ext}"
            path = os.path.join(UPLOAD_DIR, candidate)
            counter += 1
        await upload.save(path)
        STATE.add_item(candidate, path)
        saved += 1
    STATE.append_log(f"Loaded {saved} recording(s) into the stack.")


async def _on_multi_upload(e: MultiUploadEventArguments) -> None:
    await _save_uploads(e.files)


async def _on_upload(e: UploadEventArguments) -> None:
    await _save_uploads([e.file])


def _rail_html(done: int, total: int, live: bool) -> str:
    if total <= 0:
        return '<div class="rail"><div class="railmeter" style="padding:0 4px">— · —</div></div>'
    ticks = "".join(
        f'<div class="tick{" hot" if i == done - 1 else (" lit" if i < done else "")}"></div>'
        for i in range(total)
    )
    return f'<div class="rail{" live" if live else ""}"><div class="rail-inner">{ticks}</div></div>'


def _log_line_html(line: str) -> str:
    time_part, sep, rest = line.partition(" ")
    body = rest if sep else line
    klass = ""
    if " ERROR" in line or "Fatal" in line:
        klass = "err"
    elif "WARNING" in line:
        klass = "warn"
    elif "finished" in line or "Finished" in line:
        klass = "ok"
    return (f'<span class="t">{html.escape(time_part)}</span> '
            f'<span class="{klass}">{html.escape(body)}</span>')


def build() -> None:
    @ui.page("/")
    def index() -> None:
        ui.add_css(FONT_FACES + CSS)
        ui.dark_mode().enable()

        with ui.element("div").classes("desk w-full flex flex-col"):
            # ---------- top rail ----------
            with ui.element("div").classes("railbar flex items-center gap-4 px-5 py-3"):
                ui.html('<span class="wordmark">Note<em>/</em>Cast</span>')
                led = ui.html('<div class="led"></div>')
                ui.space()
                device_opts = _device_options()
                ui.label(device_opts[0]).classes("chip")
                ui.label(f"torch {torch.__version__}").classes("chip")

            # ---------- view switch ----------
            with ui.element("div").classes("px-5 pt-3 flex gap-2"):
                seg_file = ui.button("STT FROM FILE", icon="library_music") \
                    .props("flat no-caps dense").classes("seg seg-on")
                seg_live = ui.button("STT LIVE", icon="graphic_eq") \
                    .props("flat no-caps dense").classes("seg")

            with ui.element("div").classes("w-full flex-grow flex flex-col") \
                    .style("min-height:0") as queue_host:
                with ui.element("div").classes("column w-full flex-grow") \
                        .style("min-height:0"):
                    # ---------- main desk ----------
                    with ui.element("div").classes(
                        "flex-grow flex gap-4 p-5").style("min-height:0"):
                        # left: recordings stack + batch rail
                        with ui.element("div").classes(
                            "flex flex-col gap-3 flex-grow").style("min-height:0"):
                            with ui.row().classes("w-full items-center gap-3"):
                                ui.label("Recordings stack").classes("panel-label")
                                ui.space()
                                ui.button("CLEAR", on_click=STATE.clear_items).props(
                                    "flat dense no-caps color=grey").classes("qbtn")

                            ui.upload(
                                label="Drop lecture recordings",
                                multiple=True,
                                auto_upload=True,
                                on_upload=_on_upload,
                                on_multi_upload=_on_multi_upload,
                            ).props("accept=.wav,.mp3,.m4a,.flac,.ogg,.mp4,.mkv,.avi") \
                             .classes("w-full")

                            cue_box = ui.column().classes("w-full gap-2 cuelist")
                            cue_sig: list = []

                            ui.label("Batch rail").classes("panel-label").style(
                                "margin-top:6px")
                            rail = ui.html(_rail_html(0, 0, False)).style("width:100%")
                            status_line = ui.label("IDLE").classes("railmeter")

                        # right: channel strips + GO pad
                        with ui.element("div").classes(
                            "panel flex flex-col gap-3 p-4"
                        ).style("width:320px;flex-shrink:0"):
                            ui.label("Channel strips").classes("panel-label")

                            def strip(label: str, opts: list[str], value: str):
                                return ui.select(opts, value=value, label=label).props(
                                    "dense outlined dark options-dense").classes("w-full")

                            model = strip("Model", MODELS, MODELS[0])
                            with ui.row().classes("w-full gap-2 no-wrap"):
                                batch = strip(
                                    "Batch", ["8", "16", "32", "4", "2"], "8").classes(
                                    "flex-1 !w-auto")
                                chunk = strip("Chunk s",
                                              ["30", "24", "20", "14", "10", "6"],
                                              "30").classes("flex-1 !w-auto")
                            with ui.row().classes("w-full gap-2 no-wrap"):
                                dtype = strip("Type", ["torch.float16",
                                                       "torch.float32",
                                                       "torch.bfloat16"],
                                              "torch.float16").classes("flex-1 !w-auto")
                                lang = strip("Language", ["ru", "en"], "ru").classes(
                                    "flex-1 !w-auto")
                            device = strip("Device", device_opts, device_opts[0])
                            out_dir = ui.input(
                                label="Output dir (empty = downloads)").props(
                                "dense outlined dark").classes("w-full")
                            ui.space()
                            with ui.row().classes(
                                    "w-full items-center gap-3 no-wrap"):
                                stop_btn = ui.button("stop").classes("stop").props(
                                    "no-caps")
                                go_btn = ui.button("start").classes("go").props(
                                    "no-caps")

                    # ---------- log ticker ----------
                    with ui.element("div").classes(
                        "px-5 pb-5").style("flex-shrink:0"):
                        ui.label("Live log").classes("panel-label").style(
                            "margin-bottom:6px")
                        log_box = Console(
                            max_lines=1500,
                            initial=[_log_line_html(
                                "00:00:00 console ready — waiting for cues")],
                            classes="w-full",
                            style="height:clamp(110px,16vh,180px);flex-shrink:0")

            with ui.element("div").classes("w-full flex-grow flex flex-col") \
                    .style("min-height:0;padding:20px") as live_host:
                live_panel = LivePanel()
                live_panel.build()

            def _show(view: str) -> None:
                queue_host.set_visibility(view == "file")
                live_host.set_visibility(view == "live")
                seg_file.classes(add="seg-on" if view == "file" else None,
                                 remove="seg-on" if view != "file" else None)
                seg_live.classes(add="seg-on" if view == "live" else None,
                                 remove="seg-on" if view != "live" else None)

            seg_file.on_click(lambda: _show("file"))
            seg_live.on_click(lambda: _show("live"))
            live_host.set_visibility(False)

        # ---------------- behavior ----------------
        def start_run() -> None:
            ok = STATE.start(
                config_kwargs={
                    "device": device.value,
                    "modelName": model.value,
                    "batchSize": int(batch.value),
                    "chunkSize": int(chunk.value),
                    "dataType": dtype.value,
                },
                language=lang.value,
                out_dir=out_dir.value.strip(),
            )
            if not ok:
                STATE.append_log("Nothing to run — put recordings in the stack first.")

        def download(name: str) -> None:
            app.download.text(STATE.get_text(name), os.path.splitext(name)[0] + ".txt")

        def render_cues(items: list[dict]) -> None:
            sig = [(i["name"], i["status"], i["downloadable"]) for i in items]
            if sig == cue_sig:
                return
            cue_sig[:] = sig
            cue_box.clear()
            with cue_box:
                if not items:
                    ui.html(
                        '<div class="empty">Stack empty — drop recordings above</div>')
                for n, item in enumerate(items, start=1):
                    extra = ""
                    if item["status"] == "running":
                        extra = " running"
                    elif item["status"] == "failed":
                        extra = " failed"
                    with ui.element("div").classes(f"cue{extra}"):
                        ui.html(f'<span class="cue-no">{n:02d}</span>')
                        ui.label(item["name"]).classes("cue-name").style(
                            "grid-column:2")
                        ui.html(
                            f'<span class="cue-state st-{item["status"]}">'
                            f'<span class="dot {item["status"]}"></span>'
                            f'{STATUS_LABEL[item["status"]]}</span>'
                        ).style("grid-column:3")
                        if item["downloadable"]:
                            ui.button(
                                on_click=lambda nm=item["name"]: download(nm),
                            ).props("flat dense size=sm icon=download color=grey") \
                                .tooltip("Save .txt").style("grid-column:4")
                        else:
                            ui.html("<span></span>").style("grid-column:4")

        last_log = [1]  # the synthetic ready-line is already pushed
        last_rail: list = []

        def refresh() -> None:
            snap = STATE.snapshot()
            render_cues(snap["items"])

            done, total, running = (snap["progress_done"],
                                    snap["progress_total"], snap["running"])
            rail_sig = [done, total, running]
            if rail_sig != last_rail:
                last_rail[:] = rail_sig
                rail.content = _rail_html(done, total, running)
            if running:
                led.content = '<div class="led on"></div>'
                status_line.set_text(
                    f"RUNNING · {snap['current_file'] or 'warming up'} · BATCH "
                    f"{done}/{total} · +{_fmt_duration(snap['elapsed'])}"
                )
            elif done:
                led.content = '<div class="led ok"></div>'
                status_line.set_text(
                    f"LAST RUN · {done}/{total} BATCHES · {_fmt_duration(snap['elapsed'])}")
            go_btn.set_enabled(not running)
            stop_btn.set_enabled(running)

            lines = snap["log"]
            if len(lines) > last_log[0]:
                for line in lines[last_log[0]:]:
                    log_box.push(_log_line_html(line))
                last_log[0] = len(lines)

            live_panel.refresh()

        go_btn.on_click(start_run)
        stop_btn.on_click(STATE.stop)
        ui.timer(0.4, refresh)
