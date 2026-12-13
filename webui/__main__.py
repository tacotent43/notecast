"""
Entry points:

  python -m webui # local app, native view
  python -m webui --server # headless server 0.0.0.0:8080
  python -m webui --server --port N --host 127.0.0.1
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="notecast-web")
    parser.add_argument(
        "--server",
        action="store_true",
        help="headless mode: serve the UI over HTTP without opening a window",
    )
    parser.add_argument("--host", default="0.0.0.0", help="server mode host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="port (default: 8080)")
    args = parser.parse_args()

    from nicegui import ui

    from webui.app import build

    build()

    if args.server:
        ui.run(
            host=args.host,
            port=args.port,
            title="Notecast",
            reload=False,
            uvicorn_logging_level="warning",
        )
    else:
        ui.run(
            native=True,
            port=args.port,
            title="Notecast",
            reload=False,
            window_size=(1050, 780),
            uvicorn_logging_level="warning",
        )


if __name__ == "__main__":
    main()
