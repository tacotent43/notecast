import logging
import queue
import tkinter as tk


class UILogHandler(logging.Handler):
    def __init__(self, text_widget: tk.Text):
        super().__init__()
        self.text_widget = text_widget
        self._line_queue: "queue.Queue[str]" = queue.Queue()

    def emit(self, record):
        try:
            self._line_queue.put_nowait(self.format(record))
        except queue.Full:
            pass

    def drain(self) -> int:
        """Flush queued lines into the widget. Call from the main thread."""
        count = 0
        try:
            while True:
                line = self._line_queue.get_nowait()
                self.text_widget.insert(tk.END, line + "\n")
                self.text_widget.see(tk.END)
                count += 1
        except queue.Empty:
            pass
        return count


# TODO: status should be here
def setup_ui_logger(text_widget: tk.Text, level=logging.INFO, poll_ms: int = 100):
    """
    Must be called from the main thread (widget.after scheduling).
    """
    logger = logging.getLogger("UI_LOGGER")
    logger.setLevel(level)
    logger.handlers.clear()

    handler = UILogHandler(text_widget)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)

    def _drain():
        handler.drain()
        text_widget.after(poll_ms, _drain)

    text_widget.after(poll_ms, _drain)

    return logger
