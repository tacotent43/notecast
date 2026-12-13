from nicegui import ui


class Console:
    def __init__(self, max_lines: int = 1500, initial: list[str] | None = None,
                 classes: str = "", style: str = "") -> None:
        self._max = max_lines
        self._lines: list[str] = list(initial or [])
        self.el = ui.html(tag="div").classes(f"logbox console {classes}")
        if style:
            self.el.style(style)
        self._render()

    def push(self, html_line: str) -> None:
        self._lines.append(html_line)
        if len(self._lines) > self._max:
            del self._lines[:-self._max]
        self._render()

    def clear(self, placeholder: str = "") -> None:
        self._lines = [placeholder] if placeholder else []
        self._render()

    def _render(self) -> None:
        self.el.content = "\n".join(self._lines)
        try:
            self.el.run_js("this.scrollTop = this.scrollHeight")
        except Exception: 
            pass
