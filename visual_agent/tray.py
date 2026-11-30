"""Optional system-tray controller (pystray). Talks to the agent via flag files.

Run: python -m visual_agent.tray   (agent polls .agent_pause / .agent_quit)
"""
from __future__ import annotations
import subprocess, sys
from pathlib import Path

PAUSE=Path(".agent_pause"); QUIT=Path(".agent_quit")

def _icon_image():
    from PIL import Image, ImageDraw
    img=Image.new("RGB",(64,64),(20,120,200)); d=ImageDraw.Draw(img); d.ellipse((14,14,50,50),fill=(255,255,255)); return img

LOCK=Path(".tray.lock")
def main():
    import os
    if LOCK.exists():
        try:
            pid=int(LOCK.read_text().strip()); os.kill(pid, 0); print(f"tray already running (pid {pid})"); return 0
        except Exception: pass
    LOCK.write_text(str(os.getpid()))
    try:
        import pystray
    except ImportError:
        print("pystray not installed; run: pip install pystray"); LOCK.unlink(missing_ok=True); return 1
    def on_settings(icon, item): subprocess.Popen([sys.executable,"-m","visual_agent.settings_ui"])
    def on_pause(icon, item):
        if PAUSE.exists(): PAUSE.unlink()
        else: PAUSE.touch()
    def on_quit_agent(icon, item): QUIT.touch()
    def on_exit(icon, item): icon.stop()
    icon=pystray.Icon("visual_agent", _icon_image(), "Visual Agent", menu=pystray.Menu(
        pystray.MenuItem("Settings", on_settings),
        pystray.MenuItem("Toggle pause (agent)", on_pause),
        pystray.MenuItem("Quit agent", on_quit_agent),
        pystray.MenuItem("Exit tray", on_exit)))
    try: icon.run()
    finally: LOCK.unlink(missing_ok=True)
    return 0

if __name__=="__main__": raise SystemExit(main())
