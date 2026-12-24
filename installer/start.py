"""Opens Volleyball Highlights on a computer it was installed on. Run by Start.bat."""
import os
import runpy
import subprocess
import urllib.request
import webbrowser
import winreg
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = os.environ.get("PORT", "8765")


def running():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/about", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def videos_folder():
    """The user's own Videos folder, wherever Windows keeps it."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as k:
            return Path(os.path.expandvars(winreg.QueryValueEx(k, "My Video")[0]))
    except OSError:
        return Path.home() / "Videos"


if running():
    print("Already open. Showing it in your browser.")
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    raise SystemExit

print("Starting Volleyball Highlights. Your browser will open in a moment.")
os.environ["PATH"] = f"{HERE / 'bin'}{os.pathsep}{os.environ['PATH']}"
os.environ["TORCH_HOME"] = str(HERE / "models")
os.environ["HIGHLIGHTS_SHARED"] = "1"
os.environ.setdefault("HIGHLIGHTS_OUTPUT", str(videos_folder() / "Volleyball Highlights"))

# YouTube changes often, and an old downloader stops working. Without internet, use the one we have.
try:
    subprocess.run([HERE / "bin" / "uv.exe", "pip", "install", "--quiet", "--no-config", "--no-cache", "--upgrade",
                    "--python", HERE / "venv" / "Scripts" / "python.exe", "yt-dlp", "yt-dlp-ejs"],
                   timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
except (OSError, subprocess.TimeoutExpired):
    pass

print("\nKeep this window open while you use the app. Close it when you are done.")
runpy.run_module("highlights.app", run_name="__main__")
