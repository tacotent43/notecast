from __future__ import annotations

import datetime
import threading
import time
from typing import Optional

from nicegui import app as ng_app, ui

from livestt import LiveTranscriber
from webui.console import Console

LIVE_MODELS = ["small", "base", "tiny"]


class LivePanel:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lines: list[tuple[str, str]] = []  # (hh:mm:ss, text)
        self._log: list[str] = []
        self._transcriber: Optional[LiveTranscriber] = None
        self._started_at = 0.0
        self._last_seen = [0, 0]

    _PLACEHOLDER = ('<span style="color:var(--z8)">press start — sentences '
                    'appear as they are spoken</span>')

    # model
    def _on_segment(self, text: str, _start: float, _end: float) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._lines.append((stamp, text))

    def _log_line(self, msg: str) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._log.append(f"{stamp} {msg}")

    @property
    def running(self) -> bool:
        return self._transcriber is not None and self._transcriber.running

    def transcript_text(self) -> str:
        with self._lock:
            return "\n".join(f"[{t}] {text}" for t, text in self._lines)

    # start/stop
    def start(self, device_index: Optional[int], model: str,
              language: str) -> None:
        if self.running:
            return
        with self._lock:
            self._lines.clear()
            self._log.clear()
        tr = LiveTranscriber(
            model_name=model,
            language=None if language == "auto" else language,
            device_index=device_index,
            on_segment=self._on_segment,
            on_log=self._log_line,
        )
        self._transcriber = tr
        self._started_at = time.time()

        def boot() -> None:
            try:
                tr.start()
            except Exception as e:
                self._log_line(f"could not start: {e}")

        threading.Thread(target=boot, daemon=True, name="nc-live-boot").start()

    def stop(self) -> None:
        if self._transcriber is not None:
            self._transcriber.stop()
            self._transcriber = None

    # UI
    def build(self) -> None:
        import sounddevice as sd
        inputs = {
            int(i): str(d["name"])
            for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0
        }
        dev_opts = {-1: "System default", **inputs}

        with ui.element("div").classes("flex gap-4 w-full").style(
                "flex:1 1 auto;min-height:0"):
            # left: live feed
            with ui.element("div").classes("flex flex-col gap-3 flex-grow").style(
                    "min-height:0"):
                with ui.row().classes("w-full items-center gap-3"):
                    ui.label("Live transcript").classes("panel-label")
                    live_led = ui.html('<div class="led"></div>')
                    ui.space()
                    clear_btn = ui.button("CLEAR ALL").props("flat dense no-caps") \
                        .classes("qbtn danger").style("color:var(--bad) !important")
                    dl_btn = ui.button("SAVE .TXT").props("flat dense no-caps") \
                        .classes("qbtn").set_visibility(False)
                feed = Console(
                    max_lines=2000,
                    initial=['<span style="color:var(--z8)">press start — '
                             'sentences appear as they are spoken</span>'],
                    classes="w-full",
                    style="flex:1 1 auto;min-height:160px")
                live_log = Console(
                    max_lines=300, classes="w-full",
                    style="height:clamp(90px,12vh,110px);flex-shrink:0")

            # right: channel strips
            with ui.element("div").classes("panel flex flex-col gap-3 p-4").style(
                "width:320px;flex-shrink:0"
            ):
                ui.label("Meeting input").classes("panel-label")
                device = ui.select(dev_opts, value=-1, label="Input device").props(
                    "dense outlined dark options-dense").classes("w-full")
                model = ui.select(LIVE_MODELS, value="small", label="Live model") \
                    .props("dense outlined dark options-dense").classes("w-full")
                lang = ui.select(["ru", "en", "auto"], value="ru",
                                 label="Language").props(
                    "dense outlined dark options-dense").classes("w-full")
                out_dir = ui.input(label="Also save to dir (optional)").props(
                    "dense outlined dark").classes("w-full")
                ui.html(
                    '<div class="engrave" style="line-height:1.6">'
                    'For online meetings route system audio into the input:'
                    ' BlackHole, Teams Audio, or similar loopback device.'
                    '</div>')
                ui.space()
                with ui.row().classes("w-full items-center gap-3 no-wrap"):
                    stop_btn = ui.button("stop").classes("stop").props("no-caps")
                    start_btn = ui.button("start").classes("go").props("no-caps")

        def do_start() -> None:
            feed.clear(self._PLACEHOLDER)
            live_log.clear()
            self._last_seen[:] = [0, 0]
            self.start(
                None if device.value == -1 else int(device.value),
                model.value, lang.value,
            )

        def do_stop() -> None:
            self.stop()
            text = self.transcript_text()
            if text:
                outdir = out_dir.value.strip()
                if outdir:
                    fname = (datetime.datetime.now().strftime(
                        "notecast-live-%Y%m%d-%H%M%S") + ".txt")
                    try:
                        with open(f"{outdir}/{fname}", "w", encoding="utf-8") as f:
                            f.write(text)
                        self._log_line(f"saved {outdir}/{fname}")
                    except OSError as e:
                        self._log_line(f"save failed: {e}")
                dl_btn.set_visibility(True)

        def do_download() -> None:
            text = self.transcript_text()
            if text:
                ng_app.download.text(
                    text,
                    datetime.datetime.now().strftime("notecast-live-%Y%m%d-%H%M%S")
                    + ".txt")

        def do_clear() -> None:
            with self._lock:
                self._lines.clear()
            self._last_seen[0] = 0
            feed.clear(self._PLACEHOLDER)
            dl_btn.set_visibility(False)

        start_btn.on_click(do_start)
        stop_btn.on_click(do_stop)
        dl_btn.on_click(do_download)
        clear_btn.on_click(do_clear)
        self._widgets = (live_led, feed, live_log, start_btn, stop_btn, dl_btn)

    def refresh(self) -> None:
        live_led, feed, live_log, start_btn, stop_btn, _dl = self._widgets
        running = self.running
        live_led.content = '<div class="led on"></div>' if running \
            else '<div class="led"></div>'
        start_btn.set_enabled(not running)
        stop_btn.set_enabled(running)

        with self._lock:
            lines = list(self._lines)
            logs = list(self._log)
        if len(lines) != self._last_seen[0]:
            for stamp, text in lines[self._last_seen[0]:]:
                feed.push(f'<span class="t">[{stamp}]</span> {text}')
            self._last_seen[0] = len(lines)
        if len(logs) != self._last_seen[1]:
            for line in logs[self._last_seen[1]:]:
                live_log.push(f'<span class="t">{line[:8]}</span> {line[9:]}')
            self._last_seen[1] = len(logs)
