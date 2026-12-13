"""Start the dashboard with one command: ``python run.py`` (or open this file and press Run).

Works on macOS, Windows and Linux. The first run creates a virtual environment in
``~/.venvs/strava`` and installs the requirements (a minute or two); later runs go
straight to opening the app at http://localhost:8501. Stop it with Ctrl+C.

The venv lives outside the project folder because a Desktop or Documents folder
synced by iCloud/OneDrive offloads venv files and makes Python hang.

Uses only the standard library, so any Python 3.12+ interpreter can run it.
"""

import hashlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

MIN_PYTHON = (3, 12)
PROJECT = Path(__file__).resolve().parent
REQUIREMENTS = PROJECT / "requirements.txt"
VENV = Path.home() / ".venvs" / "strava"
STAMP = VENV / ".requirements.sha"
URL = "http://localhost:8501"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def venv_works() -> bool:
    """True if the venv's Python runs on this machine and is new enough."""
    try:
        check = f"import sys; sys.exit(sys.version_info < {MIN_PYTHON!r})"
        return subprocess.call([str(venv_python()), "-c", check],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def main() -> int:
    if sys.version_info < MIN_PYTHON:
        print(f"This app needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer; you are running "
              f"{sys.version.split()[0]}.\nInstall a newer Python from https://www.python.org/"
              "downloads/ and run this again with it.")
        return 1

    if VENV.exists() and not venv_works():
        print(f"Rebuilding the virtual environment in {VENV} ...")
        shutil.rmtree(VENV)
    if not VENV.exists():
        print(f"Creating a virtual environment in {VENV} ...")
        venv.create(VENV, with_pip=True)

    # Reinstall only when requirements.txt has changed since the last install.
    req_sha = hashlib.sha1(REQUIREMENTS.read_bytes()).hexdigest()
    if not STAMP.exists() or STAMP.read_text().strip() != req_sha:
        print("Installing requirements (first run only, takes a minute or two) ...")
        pip = [str(venv_python()), "-m", "pip"]
        subprocess.check_call(pip + ["install", "--upgrade", "pip", "--quiet"])
        subprocess.check_call(pip + ["install", "-r", str(REQUIREMENTS)])
        STAMP.write_text(req_sha)

    print(f"Starting the dashboard at {URL}  (Ctrl+C to stop)")
    threading.Thread(target=open_browser_when_ready, daemon=True).start()
    # Headless skips Streamlit's first-run "Email:" prompt, which would otherwise
    # block a brand-new user in the terminal; the browser is opened above instead.
    return subprocess.call([str(venv_python()), "-m", "streamlit", "run", "app.py",
                            "--server.headless", "true", *sys.argv[1:]], cwd=PROJECT)


def open_browser_when_ready(timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2):
                webbrowser.open(URL)
                return
        except OSError:
            time.sleep(1)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
