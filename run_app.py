"""Convenience launcher that runs both the Flask API backend and Streamlit dashboard."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "app"


def main() -> None:
    env = os.environ.copy()
    env.setdefault("FLASK_HOST", "127.0.0.1")
    env.setdefault("FLASK_PORT", "5000")
    env.setdefault("FLASK_API_URL", f"http://{env['FLASK_HOST']}:{env['FLASK_PORT']}")

    print(f"Starting Flask API on {env['FLASK_API_URL']} ...")
    flask_proc = subprocess.Popen(
        [sys.executable, str(APP_DIR / "flask_api.py")],
        cwd=str(ROOT),
        env=env,
    )
    time.sleep(2.5)

    print("Starting Streamlit dashboard on http://localhost:8501 ...")
    st_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_DIR / "streamlit_app.py"),
            "--server.port=8501",
            "--server.headless=true",
        ],
        cwd=str(ROOT),
        env=env,
    )

    try:
        st_proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        for proc in (st_proc, flask_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (st_proc, flask_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
