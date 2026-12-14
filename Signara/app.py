"""
Signara - entry point.

Uses the desktop Qt interface when a graphical session is available.
In a headless Linux environment (such as this Codespace), it starts a
small local browser interface instead of exiting with a Qt display error.
"""
from __future__ import annotations

import argparse
import os
import sys


def has_graphical_session() -> bool:
    if sys.platform == "win32" or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Signara signature cleaner")
    parser.add_argument("--web", action="store_true", help="Use the browser interface")
    parser.add_argument("--gui", action="store_true", help="Force the desktop Qt interface")
    parser.add_argument("--host", default="0.0.0.0", help="Web interface bind address")
    parser.add_argument("--port", type=int, default=8000, help="Web interface port")
    args = parser.parse_args()

    if args.web or (not args.gui and not has_graphical_session()):
        from src.web_app import run_web

        run_web(host=args.host, port=args.port)
        return

    from ui.main_window import run

    run()


if __name__ == "__main__":
    main()
