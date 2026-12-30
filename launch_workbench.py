"""Zero-mojibake native Windows launcher for Embodied AI Unified Workbench (Port 8790)."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

PORT = 8790
URL = f"http://127.0.0.1:{PORT}"
PING_URL = f"{URL}/api/ping"


def _set_console_title(title: str) -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetConsoleTitleW(title)
        except Exception:
            pass


def _is_server_alive(timeout: float = 0.6) -> bool:
    try:
        req = urllib.request.Request(PING_URL, headers={"Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _open_desktop_gui(url: str) -> None:
    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for edge in edge_candidates:
        if edge.exists():
            subprocess.Popen(
                [str(edge), f"--app={url}", "--window-size=1520,960"],
                close_fds=True,
            )
            return
    webbrowser.open(url)


def main() -> int:
    _set_console_title(f"具身智能统一整合工作台 GUI (22/22 全量就绪 · Port {PORT})")

    root_dir = Path(__file__).resolve().parent
    hub_dir = root_dir / "00_统一整合工作台"
    hub_script = hub_dir / "hub_app.py"
    outputs_dir = hub_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    log_path = outputs_dir / "workbench_server.log"

    print("============================================================")
    print("  具身智能统一整合工作台 GUI (RTX A6000 真 3D · 22/22 全满贯)")
    print(f"  专属端口: {PORT} (与 8765 股票监控 / 8788 Tailscale / 8090 视觉识别 零冲突)")
    print(f"  服务地址: {URL}")
    print("============================================================")

    if not hub_script.exists():
        print(f"[错误] 未找到工作台主程序: {hub_script}")
        return 1

    if "--check-only" in sys.argv:
        alive = _is_server_alive()
        print(f"[自检] 后台引擎在线状态: {'在线 (HTTP 200)' if alive else '未运行'}")
        return 0

    if _is_server_alive():
        print("[提示] 后台真 3D 渲染与第一视角 RGB-D 引擎已在运行，正在弹出桌面 GUI 窗口...")
    else:
        print("[启动] 正在后台拉起真 3D 渲染与第一视角 RGB-D 引擎 (无黑框常驻模式)...")
        log_f = open(log_path, "a", encoding="utf-8", errors="replace")
        base_flags = (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            if os.name == "nt"
            else 0
        )
        breakaway_flag = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000) if os.name == "nt" else 0
        try:
            subprocess.Popen(
                [sys.executable, "-u", str(hub_script), "--port", str(PORT)],
                cwd=str(hub_dir),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=base_flags | breakaway_flag,
                close_fds=True,
            )
        except OSError:
            subprocess.Popen(
                [sys.executable, "-u", str(hub_script), "--port", str(PORT)],
                cwd=str(hub_dir),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=base_flags,
                close_fds=True,
            )
        ready = False
        for i in range(60):
            if _is_server_alive(timeout=0.5):
                ready = True
                break
            time.sleep(0.25)
        if not ready:
            print(f"[错误] 等待后台服务响应超时，请查看日志: {log_path}")
            return 1
        print("[就绪] 后台真 3D 引擎启动成功，正在弹出桌面 GUI 窗口...")

    if "--no-browser" not in sys.argv:
        _open_desktop_gui(URL)
        time.sleep(0.8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
