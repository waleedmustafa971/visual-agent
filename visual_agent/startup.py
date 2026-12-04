"""Start-with-Windows helper (opt-in). Usage:
    python -m visual_agent.startup enable | disable | status
Writes/removes a small VisualAgent.cmd in the user's Startup folder that runs run.bat minimised.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
NAME = "VisualAgent.cmd"


def startup_dir() -> Path:
    return Path(os.environ.get("APPDATA", str(Path.home()))) / "Microsoft/Windows/Start Menu/Programs/Startup"


def is_enabled(folder: Path | None = None) -> bool:
    return ((folder or startup_dir()) / NAME).exists()


def enable(folder: Path | None = None, project: Path = PROJECT) -> Path:
    folder = folder or startup_dir(); folder.mkdir(parents=True, exist_ok=True)
    path = folder / NAME
    path.write_text(f'@echo off\r\ncd /d "{project}"\r\nstart "Visual Agent" /min cmd /c run.bat\r\n', encoding="utf-8")
    return path


def disable(folder: Path | None = None) -> bool:
    path = (folder or startup_dir()) / NAME
    if path.exists(): path.unlink(); return True
    return False


def main(argv=None) -> int:
    cmd = (argv or sys.argv[1:] or ["status"])[0]
    if cmd == "enable": print("enabled:", enable())
    elif cmd == "disable": print("removed" if disable() else "was not enabled")
    else: print("enabled" if is_enabled() else "disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
