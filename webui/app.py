import os
import tempfile

import torch
from nicegui import app, ui
from nicegui.events import MultiUploadEventArguments, UploadEventArguments

from transcription.audio_transcription import _fmt_duration
from webui.state import STATE

MODELS = [
    "openai/whisper-large-v3-turbo",
    "openai/whisper-large-v2",
    "openai/whisper-medium",
    "openai/whisper-small",
    "openai/whisper-tiny",
]

UPLOAD_DIR = tempfile.mkdtemp(prefix="notecast_uploads_")

STATUS_COLORS = {
    "queued": "grey",
    "running": "primary",
    "done": "positive",
    "failed": "negative",
    "skipped": "warning",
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
    STATE.append_log(f"Added {saved} file(s) to queue.")


async def _on_multi_upload(e: MultiUploadEventArguments) -> None:
    await _save_uploads(e.files)


async def _on_upload(e: UploadEventArguments) -> None:
    await _save_uploads([e.file])


def build() -> None:
    @ui.page("/")
    def index() -> None:
        ui.label("Notecast").classes("text-2xl font-bold")
        ui.label(
            f"torch {torch.__version__} · uploads -> {UPLOAD_DIR}"
        ).classes("text-xs opacity-60")

        # settings row
        with ui.row().classes("w-full gap-3 items-center"):
            model = ui.select(MODELS, value=MODELS[0], label="Model").props("dense").classes("w-72")
            batch = ui.select(["8", "16", "32", "4", "2"], value="8", label="Batch").props("dense").classes("w-24")
            chunk = ui.select(["30", "24", "20", "14", "10", "6"], value="30", label="Chunk (s)").props("dense").classes("w-28")
            dtype = ui.select(
                ["torch.float16", "torch.float32", "torch.bfloat16"],
                value="torch.float16",
                label="Data type",
            ).props("dense").classes("w-36")
            device_opts = _device_options()
            device = ui.select(device_opts, value=device_opts[0], label="Device").props("dense").classes("w-24")
            lang = ui.select(["ru", "en"], value="ru", label="Language").props("dense").classes("w-24")

        # queue
        with ui.row().classes("w-full items-center gap-3"):
            ui.upload(
                label="Add audio/video files",
                multiple=True,
                auto_upload=True,
                on_upload=_on_upload,
                on_multi_upload=_on_multi_upload,
            ).props('accept=.wav,.mp3,.m4a,.flac,.ogg,.mp4,.mkv,.avi rounded')
            ui.button("Clear queue", on_click=STATE.clear_items).props("outline dense")

        queue_box = ui.column().classes("w-full gap-1")
        rendered_names: list[str] = []

        # actions
        with ui.row().classes("w-full items-center gap-3"):
            out_dir = ui.input(label="Output directory (empty = downloads only)").props("dense").classes("flex-grow")
            start_btn = ui.button("Start", color="primary")
            stop_btn = ui.button("Stop", color="negative").props("outline")

        # progress
        progress = ui.linear_progress(value=0, show_value=False).classes("w-full")
        status_line = ui.label("idle").classes("text-sm opacity-80")

        # log console
        log_area = ui.textarea(value="").props("readonly rows=14 filled").classes(
            "w-full text-mono text-xs"
        )

        def start_run() -> None:
            STATE.start(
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

        start_btn.on_click(start_run)
        stop_btn.on_click(STATE.stop)

        def download(name: str) -> None:
            app.download.text(STATE.get_text(name), os.path.splitext(name)[0] + ".txt")

        def render_queue(items: list[dict]) -> None:
            names = [item["name"] for item in items]
            if names == rendered_names:
                return
            rendered_names[:] = names
            queue_box.clear()
            with queue_box:
                for item in items:
                    with ui.row().classes(
                        "w-full items-center gap-2 px-2 py-1 rounded bg-white/5"
                    ):
                        ui.icon("audiotrack").classes("opacity-60")
                        ui.label(item["name"]).classes("flex-grow")
                        ui.badge(item["status"]).props(f"color={STATUS_COLORS[item['status']]}")
                        if item["downloadable"]:
                            ui.button(
                                "download", on_click=lambda n=item["name"]: download(n)
                            ).props("dense flat size=sm")
            queue_box.refresh()

        last_log_len = [0]

        def refresh() -> None:
            snap = STATE.snapshot()

            render_queue(snap["items"])

            total = snap["progress_total"] or 1
            progress.set_value(min(snap["progress_done"] / total, 1.0))
            if snap["running"]:
                status_line.set_text(
                    f"running · {snap['current_file']} · batches "
                    f"{snap['progress_done']}/{snap['progress_total']} · "
                    f"elapsed {_fmt_duration(snap['elapsed'])}"
                )
            elif snap["progress_done"]:
                status_line.set_text(
                    f"last run: batches {snap['progress_done']}/{snap['progress_total']} "
                    f"in {_fmt_duration(snap['elapsed'])}"
                )
            start_btn.set_enabled(not snap["running"])
            stop_btn.set_enabled(snap["running"])

            log = snap["log"]
            if len(log) != last_log_len[0]:
                last_log_len[0] = len(log)
                log_area.set_value("\n".join(log[-500:]))

        ui.timer(0.4, refresh)
