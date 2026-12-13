import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

from transcription.audio_transcription import _fmt_duration
from transcription.audio_transcription import AudioTranscription
from transcription.configuration import Configuration

MAX_LOG_LINES = 3000


@dataclass
class QueueItem:
    name: str
    path: str
    status: str = "queued"  # queued | running | done | failed | skipped
    text: Optional[str] = None

    @property
    def is_done(self) -> bool:
        return self.status == "done"


class _StateLogHandler(logging.Handler):
    def __init__(self, state: "TranscriptionState"):
        super().__init__()
        self._state = state

    def emit(self, record):
        try:
            self._state.append_log(self.format(record), record.levelname)
        except Exception:
            pass


@dataclass
class TranscriptionState:
    items: List[QueueItem] = field(default_factory=list)
    log_lines: List[str] = field(default_factory=list)
    progress_done: int = 0
    progress_total: int = 0
    current_file: str = ""
    running: bool = False
    started_at: float = 0.0

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)
    _active: Optional[AudioTranscription] = field(default=None, repr=False)
    _stop_flag: threading.Event = field(default_factory=threading.Event, repr=False)
    _logger: Optional[logging.Logger] = field(default=None, repr=False)

    # logging
    @property
    def logger(self) -> logging.Logger:
        if self._logger is None:
            logger = logging.Logger("NOTECAST_WEB")
            handler = _StateLogHandler(self)
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s", "%H:%M:%S"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            self._logger = logger
        return self._logger

    def append_log(self, line: str, level: str = "INFO") -> None:
        with self._lock:
            self.log_lines.append(line)
            if len(self.log_lines) > MAX_LOG_LINES:
                del self.log_lines[: len(self.log_lines) - MAX_LOG_LINES]

    # queue
    def add_item(self, name: str, path: str) -> None:
        with self._lock:
            if any(item.path == path for item in self.items):
                return
            self.items.append(QueueItem(name=name, path=path))

    def remove_item(self, name: str) -> None:
        with self._lock:
            self.items = [item for item in self.items if item.name != name]

    def clear_items(self) -> None:
        with self._lock:
            self.items.clear()

    # run control
    def start(self, config_kwargs: dict, language: str, out_dir: str) -> bool:
        with self._lock:
            if self.running or not self.items:
                return False
            self.running = True
            self.progress_done = 0
            self.progress_total = 0
            self.current_file = ""
            self.started_at = time.time()
            paths = [item.path for item in self.items]
            for item in self.items:
                item.status = "queued"
        self._stop_flag.clear()

        self._thread = threading.Thread(
            target=self._worker,
            args=(config_kwargs, language, out_dir, paths),
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_flag.set()
        if self._active is not None:
            self._active.stop()

    def _worker(self, config_kwargs, language, out_dir, paths) -> None:
        try:
            config = Configuration(**config_kwargs)
            self._active = AudioTranscription(
                config=config,
                language=language,
                stop_flag=self._stop_flag,
                logger=self.logger,
                progress_cb=self._on_batch_done,
                file_cb=self._on_file_start,
            )
            self._active.transcribeFiles(
                paths,
                on_file_done=lambda p, t: self._on_file_done(p, t, out_dir),
            )
        except Exception as e:  # noqa: BLE001 — anything must surface in the log
            self.logger.error(f"Fatal: {e}")
        finally:
            with self._lock:
                for item in self.items:
                    if item.status in ("queued", "running"):
                        item.status = "skipped"
                self._active = None
                self.running = False

    # callbacks (worker thread)
    def _on_file_start(self, index: int, total: int, name: str) -> None:
        with self._lock:
            self.current_file = f"{index}/{total} · {name}"
            for item in self.items:
                if item.name == name:
                    item.status = "running"

    def _on_batch_done(self, done: int, total: int) -> None:
        with self._lock:
            self.progress_done = done
            self.progress_total = total

    def _on_file_done(self, path: str, text: str, out_dir: str) -> None:
        name = os.path.basename(path)
        saved_to = ""
        if out_dir:
            target = os.path.join(out_dir, os.path.splitext(name)[0] + ".txt")
            with open(target, "w", encoding="utf-8") as f:
                f.write(text)
            saved_to = f", saved to {target}"
        with self._lock:
            for item in self.items:
                if item.path == path:
                    item.status = "done"
                    item.text = text
        self.logger.info(f"[{name}] finished{saved_to}")

    # UI Snapshot
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "log": list(self.log_lines),
                "items": [
                    {
                        "name": item.name,
                        "status": item.status,
                        "downloadable": item.is_done and item.text is not None,
                        "text": item.text or "",
                    }
                    for item in self.items
                ],
                "progress_done": self.progress_done,
                "progress_total": self.progress_total,
                "current_file": self.current_file,
                "running": self.running,
                "elapsed": time.time() - self.started_at if self.started_at else 0.0,
            }

    def get_text(self, name: str) -> str:
        with self._lock:
            for item in self.items:
                if item.name == name:
                    return item.text or ""
        return ""


STATE = TranscriptionState()
