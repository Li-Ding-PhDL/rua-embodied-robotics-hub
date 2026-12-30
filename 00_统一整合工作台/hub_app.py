"""Unified Embodied AI Local Workbench GUI (FastAPI + True-3D Interactive OpenGL Streaming Viewport)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

HUB_DIR = Path(__file__).resolve().parent
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from live3d_engine import get_live3d_engine
from registry import OUTPUTS_DIR, get_catalog_status, get_hardware_telemetry, get_repo_by_id
from sim_engines import DEMO_SPECS, launch_interactive_3d_viewer

app = FastAPI(title="具身智能统一整合工作台 · 真 3D GUI")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

RUN_LOCK = threading.Lock()
RUN_STATE: dict[str, Any] = {
    "running": False,
    "current_demo": None,
    "last_log": "",
    "updated_at": None,
}


@app.on_event("startup")
def _startup() -> None:
    # Start the dedicated real-time 3D OpenGL renderer thread immediately
    get_live3d_engine()


def _load_summary() -> dict[str, Any]:
    p = OUTPUTS_DIR / "summary.json"
    if not p.exists():
        return {"updated_at": None, "results": {}, "overview_chart": None}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"updated_at": None, "results": {}, "overview_chart": None}


def _run_subprocess_demo(demo_id: str) -> None:
    try:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [sys.executable, "-u", str(HUB_DIR / "run_all.py"), "--demo", demo_id]
        proc = subprocess.Popen(
            cmd,
            cwd=str(HUB_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        lines: list[str] = [RUN_STATE.get("last_log", "")]
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line.rstrip("\r\n"))
            joined = "\n".join(lines)
            if len(joined) > 8000:
                joined = joined[-8000:]
                lines = joined.splitlines()
            RUN_STATE["last_log"] = joined
        proc.wait(timeout=600)
    except Exception as exc:
        RUN_STATE["last_log"] = (RUN_STATE.get("last_log", "") + f"\n执行异常: {exc}")[-8000:]
    finally:
        RUN_STATE["running"] = False
        RUN_STATE["current_demo"] = None
        RUN_STATE["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@app.get("/api/ping")
def api_ping() -> dict[str, Any]:
    return {"ok": True, "service": "embodied_ai_workbench"}


@app.post("/api/shutdown")
def api_shutdown() -> dict[str, Any]:
    def _exit_soon():
        time.sleep(0.4)
        os._exit(0)
    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"ok": True, "message": "后台真 3D 渲染服务已安全关闭"}


@app.get("/api/live3d/stream")
def api_live3d_stream():
    eng = get_live3d_engine()

    def gen():
        last_seq = -1
        while True:
            jpg, seq = eng.get_latest_jpeg()
            if jpg is not None and seq != last_seq:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                    + jpg + b"\r\n"
                )
            else:
                time.sleep(0.015)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/live3d/eye_stream")
def api_live3d_eye_stream():
    eng = get_live3d_engine()

    def gen():
        last_seq = -1
        while True:
            jpg, seq = eng.get_latest_eye_jpeg()
            if jpg is not None and seq != last_seq:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                    + jpg + b"\r\n"
                )
            else:
                time.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/live3d/episodes")
def api_live3d_episodes() -> dict[str, Any]:
    eng = get_live3d_engine()
    return {"episodes": eng.list_episodes(), "dir": str(OUTPUTS_DIR / "episodes")}


@app.post("/api/open_episodes_dir")
def api_open_episodes_dir() -> dict[str, Any]:
    ep_dir = OUTPUTS_DIR / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.startfile(str(ep_dir))
        return {"ok": True, "message": f"已打开示教数据集目录: {ep_dir}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


@app.post("/api/live3d/export_ply")
def api_export_ply() -> dict[str, Any]:
    return get_live3d_engine().export_pointcloud_ply()


@app.post("/api/open_pointclouds_dir")
def api_open_pointclouds_dir() -> dict[str, Any]:
    pc_dir = OUTPUTS_DIR / "pointclouds"
    pc_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.startfile(str(pc_dir))
        return {"ok": True, "message": f"已打开三维点云目录: {pc_dir}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


@app.post("/api/open_doc_dir/{doc_key}")
def api_open_doc_dir(doc_key: str) -> dict[str, Any]:
    mapping = {
        "hardware": HUB_DIR.parent / "06_低成本真机Sim2Real硬件与安全方案",
        "papers": HUB_DIR.parent / "07_前沿论文与全栈架构图谱",
    }
    p = mapping.get(doc_key)
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="专题目录不存在")
    try:
        os.startfile(str(p))
        return {"ok": True, "message": f"已打开专题目录: {p}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


@app.get("/api/live3d/snapshot.jpg")
def api_live3d_snapshot(after: int = -1):
    eng = get_live3d_engine()
    jpg, seq = eng.get_latest_jpeg()
    if not jpg:
        for _ in range(100):
            time.sleep(0.03)
            jpg, seq = eng.get_latest_jpeg()
            if jpg:
                break
    if not jpg:
        raise HTTPException(status_code=503, detail="3D 渲染帧尚未就绪")
    headers = {"Cache-Control": "no-store, max-age=0", "X-Frame-Seq": str(seq)}
    if after >= 0 and seq == after:
        return Response(status_code=204, headers=headers)
    return Response(content=jpg, media_type="image/jpeg", headers=headers)


@app.get("/api/live3d/eye_snapshot.jpg")
def api_live3d_eye_snapshot(after: int = -1):
    eng = get_live3d_engine()
    jpg, seq = eng.get_latest_eye_jpeg()
    if not jpg:
        for _ in range(100):
            time.sleep(0.03)
            jpg, seq = eng.get_latest_eye_jpeg()
            if jpg:
                break
    if not jpg:
        raise HTTPException(status_code=503, detail="第一视角 RGB-D 渲染帧尚未就绪")
    headers = {"Cache-Control": "no-store, max-age=0", "X-Frame-Seq": str(seq)}
    if after >= 0 and seq == after:
        return Response(status_code=204, headers=headers)
    return Response(content=jpg, media_type="image/jpeg", headers=headers)


@app.get("/api/live3d/telemetry")
def api_live3d_telemetry() -> dict[str, Any]:
    return get_live3d_engine().get_telemetry()


@app.post("/api/live3d/control")
def api_live3d_control(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return get_live3d_engine().apply_control(payload)


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    repos = get_catalog_status()
    ready_cnt = sum(1 for r in repos if r.get("pkg_ready"))
    return {
        "hardware": get_hardware_telemetry(),
        "run_state": RUN_STATE,
        "demos": DEMO_SPECS,
        "summary": _load_summary(),
        "repos": repos,
        "repos_ready_count": ready_cnt,
    }


@app.post("/api/run/{demo_id}")
def api_run(demo_id: str) -> dict[str, Any]:
    if demo_id != "all" and demo_id not in DEMO_SPECS:
        raise HTTPException(status_code=404, detail=f"未知任务: {demo_id}")
    with RUN_LOCK:
        if RUN_STATE["running"]:
            return {"accepted": False, "message": f"正在运行 {RUN_STATE['current_demo']}，请稍候"}
        RUN_STATE["running"] = True
        RUN_STATE["current_demo"] = demo_id
        RUN_STATE["last_log"] = f"[{datetime.now().strftime('%H:%M:%S')}] 已启动 {demo_id} ..."
        t = threading.Thread(target=_run_subprocess_demo, args=(demo_id,), daemon=True)
        t.start()
    return {"accepted": True, "demo_id": demo_id}


@app.post("/api/viewer/{viewer_id}")
def api_viewer(viewer_id: str) -> dict[str, Any]:
    ok, msg = launch_interactive_3d_viewer(viewer_id)
    return {"ok": ok, "message": msg}


@app.post("/api/open_folder/{repo_id}")
def api_open_folder(repo_id: str) -> dict[str, Any]:
    p = get_repo_by_id(repo_id)
    if p is None:
        raise HTTPException(status_code=404, detail="目录不存在")
    try:
        os.startfile(str(p))
        return {"ok": True, "message": f"已打开目录: {p}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>具身智能统一整合工作台 · 真 3D 交互仿真 GUI</title>
<style>
  :root {
    --bg: #070c18; --panel: #10182b; --panel2: #16223c;
    --text: #eaf0ff; --muted: #8ea2ca; --accent: #38bdf8;
    --green: #34d399; --amber: #fbbf24; --rose: #fb7185; --border: #223357;
  }
  * { box-sizing: border-box; }
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: #0a1020; }
  ::-webkit-scrollbar-thumb { background: #263961; border-radius: 4px; }
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }
  header {
    padding: 15px 24px; background: linear-gradient(90deg, #0b1326, #162650);
    border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap;
    align-items: center; justify-content: space-between; gap: 12px;
  }
  .title h1 { margin: 0; font-size: 19px; letter-spacing: 0.4px; }
  .title p { margin: 4px 0 0; font-size: 12.5px; color: var(--muted); }
  .telemetry { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill {
    background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 5px 11px; border-radius: 999px; font-size: 12px; color: #bae6fd;
  }
  .pill.ok { background: rgba(52, 211, 153, 0.14); border-color: rgba(52, 211, 153, 0.45); color: #a7f3d0; }
  main { max-width: 1520px; margin: 0 auto; padding: 16px 20px 56px; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 9px; margin-bottom: 14px; align-items: center; }
  button {
    cursor: pointer; border: 1px solid var(--border); background: var(--panel2);
    color: var(--text); padding: 8px 13px; border-radius: 8px; font-size: 12.5px; font-weight: 600;
    transition: all 0.15s ease;
  }
  button:hover { border-color: var(--accent); transform: translateY(-1px); }
  button.primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: #38bdf8; }
  button.emerald { background: linear-gradient(135deg, #059669, #0d9488); border-color: #34d399; }
  button.warn { background: linear-gradient(135deg, #d97706, #ea580c); border-color: #fbbf24; }
  button.active { background: #1d4ed8; border-color: #60a5fa; }
  button.mini { padding: 5px 10px; font-size: 11.5px; border-radius: 6px; }
  button:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  h2 { font-size: 16px; margin: 24px 0 12px; color: #dbeafe; }

  /* True-3D Real-Time Viewport Stage */
  .stage3d-wrap {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 14px; margin-bottom: 18px; display: grid; grid-template-columns: 1.65fr 1fr; gap: 16px;
  }
  @media (max-width: 1120px) { .stage3d-wrap { grid-template-columns: 1fr; } }
  .viewport-box {
    position: relative; background: #040812; border: 1px solid #243b69;
    border-radius: 10px; overflow: hidden; user-select: none;
  }
  #live3dImg {
    width: 100%; aspect-ratio: 16 / 9; display: block; object-fit: cover;
    cursor: grab; -webkit-user-drag: none;
  }
  #live3dImg:active { cursor: grabbing; }
  .hud-top {
    position: absolute; top: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; gap: 8px; pointer-events: none;
  }
  .hud-tag {
    background: rgba(7, 12, 24, 0.80); border: 1px solid rgba(56, 189, 248, 0.42);
    border-radius: 8px; padding: 5px 10px; font-size: 12px; color: #e0f2fe; backdrop-filter: blur(4px);
  }
  .hud-bottom {
    position: absolute; bottom: 10px; left: 12px; right: 12px;
    display: flex; flex-wrap: wrap; gap: 8px; pointer-events: none;
  }
  .hud-stat {
    background: rgba(7, 12, 24, 0.82); border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 6px; padding: 4px 9px; font-family: Consolas, monospace; font-size: 11.5px; color: #a7f3d0;
  }
  .scene-tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .ctrl-panel {
    margin-top: 10px; background: #0b1326; border: 1px solid #1f3157;
    border-radius: 10px; padding: 11px 13px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
  }
  .slider-item { display: flex; align-items: center; gap: 7px; font-size: 12px; color: #cbd5e1; }
  .slider-item input[type=range] { width: 110px; accent-color: #38bdf8; }
  .side-col { display: flex; flex-direction: column; gap: 10px; }
  .side-col img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #0b1224; }

  .grid-demos { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px; display: flex; flex-direction: column; gap: 10px;
  }
  .card-head { display: flex; justify-content: space-between; align-items: start; gap: 8px; }
  .card-title { font-weight: 700; font-size: 14px; }
  .badge { font-size: 11px; padding: 3px 9px; border-radius: 999px; font-weight: 600; white-space: nowrap; }
  .b-ok { background: rgba(52, 211, 153, 0.16); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.35); }
  .b-err { background: rgba(251, 113, 133, 0.18); color: var(--rose); }
  .b-wait { background: rgba(251, 191, 36, 0.14); color: var(--amber); }
  .b-ext { background: rgba(96, 165, 250, 0.16); color: #93c5fd; border: 1px solid rgba(96, 165, 250, 0.35); }
  .desc { font-size: 12.5px; color: var(--muted); line-height: 1.5; }
  .metrics {
    background: #0a1020; border: 1px solid #1d2a49; border-radius: 8px;
    padding: 8px 10px; font-family: Consolas, monospace; font-size: 12px; color: #cbd5e1;
    white-space: pre-wrap;
  }
  .media-box { display: flex; flex-direction: column; gap: 8px; }
  .media-box img, .media-box video {
    width: 100%; border-radius: 8px; border: 1px solid #243356; background: #000; display: block;
  }
  .log-box {
    background: #070b15; border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    font-family: Consolas, monospace; font-size: 12px; color: #93c5fd; max-height: 180px; overflow-y: auto;
    white-space: pre-wrap;
  }
  .filters { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  .repo-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 12px; }
  .cmd-box {
    font-family: Consolas, monospace; font-size: 11.5px; background: #090f1e; color: #7dd3fc;
    border: 1px solid #1c2c4d; padding: 7px 9px; border-radius: 7px;
    white-space: pre-wrap; word-break: break-all; line-height: 1.4;
  }
  .card-actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; justify-content: space-between; margin-top: auto; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
</style>
</head>
<body>
<header>
  <div class="title">
    <h1>🤖 具身智能统一整合工作台（RUA 具身大脑 + 双目感知 + 七大真 3D 机器人 GUI）</h1>
    <p>桌面 22 套开源仓库 + 五环全栈造机器人图谱 · Lento 五原语 / RUA-R1 双臂 / CanonMimic 度量衡 · RTX A6000 48GB</p>
  </div>
  <div class="telemetry" id="telemetry">正在读取硬件遥测...</div>
</header>

<main>
  <div class="toolbar">
    <button class="primary" id="btnRunAll" onclick="runDemo('all')">▶ 一键全量重跑 8 项实测</button>
    <button class="emerald" onclick="launchViewer('mujoco_g1')">🦾 独立 3D 窗口：宇树 G1</button>
    <button class="emerald" onclick="launchViewer('mujoco_h1_2')">🚀 独立 3D 窗口：宇树 H1-2</button>
    <button class="emerald" onclick="launchViewer('mujoco_go2')">🐕 独立 3D 窗口：宇树 Go2 机器狗</button>
    <button class="emerald" onclick="launchViewer('genesis_franka')">🎯 独立 3D 窗口：Franka (Genesis)</button>
    <button onclick="refreshAll(true)">🔄 刷新状态</button>
    <button onclick="shutdownServer()" title="关闭后台 Python 渲染进程以彻底释放显存">⏻ 关闭后台</button>
    <span id="runBanner" style="font-size:13px;color:#fbbf24;"></span>
  </div>

  <!-- TRUE 3D REAL-TIME INTERACTIVE OPENGL VIEWPORT -->
  <div class="stage3d-wrap">
    <div>
      <div class="viewport-box" id="vpBox">
        <img id="live3dImg" src="/api/live3d/snapshot.jpg" alt="真 3D 实时仿真画面" draggable="false" />
        <div class="hud-top">
          <div class="hud-tag" id="hudTitle">🧊 真 3D 物理渲染引擎启动中...</div>
          <div class="hud-tag" id="hudFps">FPS: -- · 左键旋转 / 滚轮缩放</div>
        </div>
        <div class="hud-bottom" id="hudStats"></div>
      </div>

      <div class="scene-tabs">
        <button id="tab_g1" class="active" onclick="switchLive3D('g1')">🦾 宇树 G1 人形</button>
        <button id="tab_h1" onclick="switchLive3D('h1')">🤖 宇树 H1 人形</button>
        <button id="tab_h1_2" onclick="switchLive3D('h1_2')">🚀 宇树 H1-2 新人形</button>
        <button id="tab_go2" onclick="switchLive3D('go2')">🐕 宇树 Go2 机器狗</button>
        <button id="tab_franka" onclick="switchLive3D('franka')">🎯 Franka 多目标+键盘</button>
        <button id="tab_aloha" onclick="switchLive3D('aloha')">🤲 ALOHA 双臂协同</button>
        <button id="tab_cartpole_ppo" onclick="switchLive3D('cartpole_ppo')">⚡ PPO 倒立摆</button>
        <button onclick="togglePause3D()" id="btnPause3D">⏸ 暂停</button>
        <button onclick="send3D({reset_sim:true})">🔄 重置</button>
        <button onclick="send3D({reset_cam:true})">🎥 视角</button>
        <button onclick="toggleRecordEp()" id="btnRecEp">🔴 录制示教(LeRobot)</button>
        <button onclick="recordClip5s()" id="btnRecClip">🎬 录5秒视频</button>
        <button onclick="downloadSnap3D()">📸 存3D图</button>
      </div>

      <!-- Dynamic Live Robot Controls -->
      <div class="ctrl-panel" id="ctrlWalk">
        <span style="font-size:12px;font-weight:700;color:#38bdf8;">🎮 神经步态+视觉避障：</span>
        <button class="mini active" id="btnAutoAvoid" onclick="toggleAutoAvoid()">🧭 视觉自动绕障：开</button>
        <button class="mini" id="btnCanon" onclick="toggleCanonMode()" title="开启宾大 CanonMimic 弗劳德无量纲速度 Fr=v/√gh₀ 与 29 关节槽位度量衡面板">⚖️ CanonMimic 度量衡：关</button>
        <label class="slider-item">前进 Vx <input type="range" id="slVx" min="-0.3" max="1.0" step="0.05" value="0.60" oninput="updateWalkCmd()"><span id="valVx">0.60</span></label>
        <label class="slider-item">侧移 Vy <input type="range" id="slVy" min="-0.4" max="0.4" step="0.05" value="0.00" oninput="updateWalkCmd()"><span id="valVy">0.00</span></label>
        <label class="slider-item">转向 Yaw <input type="range" id="slYaw" min="-0.6" max="0.6" step="0.05" value="0.00" oninput="updateWalkCmd()"><span id="valYaw">0.00</span></label>
        <button class="warn mini" onclick="send3D({push:true})">💥 侧向推一把</button>
        <span style="font-size:11px;color:#94a3b8;">⌨️ 支持键盘 W/S 前退 · A/D 侧移 · Q/E 转向</span>
      </div>

      <div class="ctrl-panel" id="ctrlFranka" style="display:none;">
        <span style="font-size:12px;font-weight:700;color:#38bdf8;">🎯 视觉闭环抓取：</span>
        <button class="mini active" id="btnFrAuto" onclick="toggleFrankaAuto()">🤖 视觉自动抓取：开</button>
        <button class="mini" onclick="pickFrankaObj('red_cube')">🔴 抓红方块</button>
        <button class="mini" onclick="pickFrankaObj('green_box')">🟢 抓绿长方体</button>
        <button class="mini" onclick="pickFrankaObj('blue_cyl')">🔵 抓蓝圆柱</button>
        <button class="mini" onclick="pickFrankaObj('cycle')">🔄 三目标轮抓</button>
        <button class="warn mini" onclick="send3D({shuffle_objects:true})">🎲 随机打乱桌面物体</button>
        <label class="slider-item">X <input type="range" id="frX" min="0.28" max="0.68" step="0.02" value="0.55" oninput="updateFrankaCmd()"><span id="vFrX">0.55</span></label>
        <label class="slider-item">Y <input type="range" id="frY" min="-0.32" max="0.32" step="0.02" value="0.00" oninput="updateFrankaCmd()"><span id="vFrY">0.00</span></label>
        <label class="slider-item">Z <input type="range" id="frZ" min="0.14" max="0.55" step="0.02" value="0.28" oninput="updateFrankaCmd()"><span id="vFrZ">0.28</span></label>
        <label class="slider-item">夹爪 <input type="range" id="frG" min="0.0" max="0.04" step="0.04" value="0.04" oninput="updateFrankaCmd()"><span id="vFrG">张开</span></label>
      </div>

      <div class="ctrl-panel" id="ctrlAloha" style="display:none;">
        <span style="font-size:12px;font-weight:700;color:#38bdf8;">🤲 RUA-R1 双臂协同基准（Menagerie ALOHA 14-DOF + 3×RealSense D405）：</span>
        <span style="font-size:12px;color:#a7f3d0;">左右双 6 轴机械臂并行逆解，同步将桌面全部黄色物块归集入中央绿色盘子</span>
        <button class="warn mini" onclick="send3D({shuffle_objects:true})">🎲 随机打乱双臂黄色物块</button>
        <button class="mini" onclick="send3D({reset_sim:true})">🔄 双臂复位</button>
      </div>

      <div class="ctrl-panel" id="ctrlPole" style="display:none;">
        <span style="font-size:12px;font-weight:700;color:#38bdf8;">⚡ PPO 神经网络实时平衡（249.9/250 实训权重）：</span>
        <button class="warn mini" onclick="send3D({push:true})">💥 戳一下摆杆（看 AI 瞬间救稳）</button>
        <button class="mini" onclick="send3D({reset_sim:true})">🔄 重新居中</button>
      </div>

      <!-- RUA Brain: Lento 1.0 Min-ARI 5-Primitive + Local Natural Language + OpenRUA Self-Correction + FlashRUA Stop -->
      <div class="ctrl-panel" style="flex-direction:column;align-items:stretch;gap:9px;border-color:#2563eb;background:linear-gradient(180deg,#0c162e,#091122);">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <span style="font-size:12.5px;font-weight:700;color:#60a5fa;">🧠 RUA 具身智能体大脑（本地零付费 API 自然语言 → Lento 极简 5 原语 + OpenRUA 失败自检重抓）</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;" id="ruaStatsBar">
            <span class="badge b-ok" id="ruaRateBadge">成功率: 100% (0/0)</span>
            <span class="badge b-ext" id="ruaRetryBadge">OpenRUA 自动补抓恢复: 0</span>
            <span class="badge b-wait" id="ruaFailBadge">失败归因: 无</span>
          </div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <input id="nlInput" type="text" placeholder="输入自然语言指令，例如：依次把桌面三个物体全部抓进托盘 / 抓离镜头最近的物体 / 切换机器狗0.7m/s小跑巡检..."
            onkeydown="if(event.key==='Enter')sendNLCommand()"
            style="flex:1;min-width:260px;background:#060b17;border:1px solid #2b4478;color:#f8fafc;padding:8px 12px;border-radius:8px;font-size:12.5px;outline:none;" />
          <button class="primary" onclick="sendNLCommand()">🚀 执行 RUA 指令</button>
          <button class="warn" onclick="triggerFlashStop()" style="background:linear-gradient(135deg,#dc2626,#b91c1c);border-color:#f87171;">🛑 FlashRUA 急停</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <span style="font-size:11.5px;color:#94a3b8;">快捷指令：</span>
          <button class="mini" onclick="quickNL('把桌面三个物体全部依次抓进托盘')">🎯 三目标依次抓入盘</button>
          <button class="mini" onclick="quickNL('在键盘上敲出 HELLO')">⌨️ Lento敲键 HELLO</button>
          <button class="mini" onclick="quickNL('随机打乱桌面物体，然后抓起离相机最近的物体放进托盘')">🎲 打乱并抓最近目标</button>
          <button class="mini" onclick="quickNL('切换到双臂ALOHA，将桌上所有黄色物体放入绿色盘子')">🤲 RUA-R1 双臂黄块入绿盘</button>
          <button class="mini" onclick="quickNL('机械臂向上抬高12cm，再向左移动8cm，张开夹爪')">📐 相对微调 move_delta</button>
          <button class="mini" onclick="quickNL('切换到机器狗，以0.7m/s小跑前进并开启视觉自动绕障')">🐕 机器狗双目巡检绕障</button>
        </div>
        <div id="ruaTraceBox" class="metrics" style="max-height:112px;overflow-y:auto;font-size:11.5px;color:#bae6fd;margin:0;">[RUA 就绪] 等待自然语言指令...</div>
      </div>
    </div>

    <div class="side-col">
      <div style="font-size:14px;font-weight:700;color:#38bdf8;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
        <span>👁️ 第一视角 RGB-D 双目测距传感器</span>
        <div style="display:flex;gap:6px;align-items:center;">
          <span id="eyeMinTag" style="font-size:11.5px;color:#fbbf24;font-family:Consolas,monospace;">最近: -- m</span>
          <button class="mini emerald" onclick="exportPointCloudPly()" title="反投影当前 RGB+米制深度帧为 Open3D/MeshLab 彩色三维点云 .PLY">☁️ 导出3D点云(.ply)</button>
        </div>
      </div>
      <img id="robotEyeImg" src="/api/live3d/eye_snapshot.jpg" alt="机器人第一视角 RGB + 深度热力图" />
      <div id="eyeObjBox" class="metrics" style="font-size:11.5px;">正在读取机器人第一视角双目测距与物体尺寸...</div>

      <div style="font-size:14px;font-weight:700;color:#dbeafe;margin-top:4px;display:flex;justify-content:space-between;align-items:center;">
        <span>📊 RTX A6000 多引擎吞吐 & 示教录制</span>
        <button class="mini" onclick="openEpisodesDir()">📂 打开示教数据集</button>
      </div>
      <img id="overviewImg" src="" alt="多引擎实测对比图" style="display:none;" />
      <div id="overviewPlaceholder" class="metrics">加载实测对比图中...</div>
      <div class="desc" id="epStatusBox" style="background:#0b1326;padding:9px 11px;border-radius:10px;border:1px solid #1e2d4f;font-size:12px;">
        💡 <b>具身视觉+控制闭环已激活</b>：右上实时流为机器人自身搭载的<b>第一视角 RGB 识别 + 真实米制深度热力图</b>，自动测算前方障碍/抓取物距离与物理尺寸，驱动人形绕障与机械臂随机目标抓取。
      </div>
    </div>
  </div>

  <!-- MULTI-TIMESCALE RATE LADDER (1Hz..20kHz) & 6-RING FULL-STACK ROBOTICS MATRIX -->
  <div style="display:grid;grid-template-columns:1fr 1.15fr;gap:14px;margin-bottom:16px;">
    <div class="card" style="gap:8px;">
      <div class="card-head">
        <div class="card-title">⏱️ 跨时间尺度控制阶梯 (1 Hz → 20 kHz Rate Ladder) & 板载总线参考</div>
        <span class="badge b-ok">本地 RTX A6000 零网延</span>
      </div>
      <div class="metrics" style="font-size:11.5px;line-height:1.55;margin:0;">L5 任务大脑 (0.5~2 Hz) │ 本地五原语编译 &lt;1ms · Lento 0.89s · RUA-R1 67.5s (快云端 GPT-6 3.1×)
L4 双目视觉 (30 FPS)   │ MIPI CSI-2 / USB3.2 · 本机 OpenGL 米制深度+目标尺寸分割 ~4.2 ms
L3 动作策略 (50 Hz)    │ VLA / RL Action Chunk (20ms预算) · 本机 PyTorch CUDA 实测 0.29~0.43 ms
L2 逆解力矩 (500~1kHz) │ CAN-FD ×2 (5Mbps) / EtherCAT · 雅可比 DLS IK + PD 步进 0.045 ms/step
L1 电机电流 (20 kHz)   │ 48V 6×MOSFET 三相 FOC 斩波 (0.05ms) · 14-bit 磁编码器 + RS-485 夹爪</div>
    </div>

    <div class="card" style="gap:8px;">
      <div class="card-head">
        <div class="card-title">🔄 五环+RUA 全栈造机器人闭环图谱 (01 Build → 05 Learn → 06 RUA Brain)</div>
        <div style="display:flex;gap:6px;">
          <button class="mini" onclick="openDocDir('hardware')">📂 06_真机BOM与安全手册</button>
          <button class="mini emerald" onclick="openDocDir('papers')">📂 07_前沿论文与架构原图</button>
        </div>
      </div>
      <div class="metrics" style="font-size:11.5px;line-height:1.55;margin:0;">01 Build 造身体 │ FreeCAD · KiCad · ODrive · PlatformIO       [真机 ¥2,850 BOM 已备妥]
02 Boot  驱硬件 │ Zephyr · ESP-IDF · micro-ROS · ros2_control  [WSL2 Ubuntu-22.04 可桥接]
03 See   看世界 │ librealsense · OpenCV · YOLO · Open3D        [双目测距 + .PLY点云已激活]
04 Move  动起来 │ ROS 2 · Nav2 · MoveIt 2 · PX4                [足式视觉绕障 + 双臂IK已激活]
05 Learn 学技能 │ MuJoCo 4.2 · Genesis 1.7 · Newton · LeRobot  [20万~60万步/秒 + CanonMimic]
06 RUA   装大脑 │ Lento 1.0 · RUA-R1 · OpenRUA · FlashRUA      [五原语 + 失败自检重抓 + 急停]</div>
    </div>
  </div>

  <h2>⚡ 本地 RTX A6000 八大具身仿真、强化学习与 RUA/跨本体/全满贯实测模块</h2>
  <div class="grid-demos" id="demoGrid"></div>

  <h2>🧾 实时执行日志</h2>
  <div class="log-box" id="logBox">系统已就绪，点击任意模块或输入 RUA 自然语言指令即可交互。</div>

  <h2 id="repoHeading">📦 桌面 22 套 GitHub 开源资料库统一索引</h2>
  <div class="filters" id="catFilters"></div>
  <div class="repo-grid" id="repoGrid"></div>
</main>

<script>
// ================= True-3D Interactive Mouse & Self-Healing Frame Pump =================
let currentLiveScene = 'g1';
let paused3D = false;
let frankaAuto = true;
let autoAvoidOn = true;
let recordingEp = false;
let dragging = false, dragBtn = 0, lastX = 0, lastY = 0, orbitPending = null, panPending = null;

const img3d = document.getElementById('live3dImg');
const eyeImg = document.getElementById('robotEyeImg');

// Double-buffered HTTP Keep-Alive frame pumps:
// - Never exhausts Chromium's 6-connections-per-origin pool across multiple tabs
// - Never turns black on backend restarts (retains last crisp frame and auto-resumes in 40ms)
// - Pauses automatically when tab is hidden so RTX A6000 enters 0% idle sleep after 8s
let last3dSeq = -1, prev3dBlobUrl = null, pump3dBusy = false;
let lastEyeSeq = -1, prevEyeBlobUrl = null, pumpEyeBusy = false;

async function pumpLive3DFrame() {
  if (pump3dBusy || document.hidden) return;
  pump3dBusy = true;
  try {
    const r = await fetch('/api/live3d/snapshot.jpg?after=' + last3dSeq, { cache: 'no-store' });
    if (r.status === 200) {
      const seq = parseInt(r.headers.get('x-frame-seq') || '0', 10);
      const blob = await r.blob();
      if (blob.size > 500) {
        const nextUrl = URL.createObjectURL(blob);
        await new Promise(resolve => {
          const pre = new Image();
          pre.onload = resolve;
          pre.onerror = resolve;
          pre.src = nextUrl;
        });
        img3d.src = nextUrl;
        if (prev3dBlobUrl) URL.revokeObjectURL(prev3dBlobUrl);
        prev3dBlobUrl = nextUrl;
        if (seq > 0) last3dSeq = seq;
      }
    }
  } catch (e) {
    // Keep last decoded frame visible during transient server restart
  } finally {
    pump3dBusy = false;
  }
}

async function pumpEyeFrame() {
  if (pumpEyeBusy || document.hidden) return;
  pumpEyeBusy = true;
  try {
    const r = await fetch('/api/live3d/eye_snapshot.jpg?after=' + lastEyeSeq, { cache: 'no-store' });
    if (r.status === 200) {
      const seq = parseInt(r.headers.get('x-frame-seq') || '0', 10);
      const blob = await r.blob();
      if (blob.size > 400) {
        const nextUrl = URL.createObjectURL(blob);
        await new Promise(resolve => {
          const pre = new Image();
          pre.onload = resolve;
          pre.onerror = resolve;
          pre.src = nextUrl;
        });
        eyeImg.src = nextUrl;
        if (prevEyeBlobUrl) URL.revokeObjectURL(prevEyeBlobUrl);
        prevEyeBlobUrl = nextUrl;
        if (seq > 0) lastEyeSeq = seq;
      }
    }
  } catch (e) {
  } finally {
    pumpEyeBusy = false;
  }
}

setInterval(pumpLive3DFrame, 40);
setInterval(pumpEyeFrame, 95);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    pumpLive3DFrame();
    pumpEyeFrame();
  }
});
pumpLive3DFrame();
pumpEyeFrame();

async function send3D(payload) {
  try {
    await fetch('/api/live3d/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
  } catch (e) {}
}

img3d.addEventListener('contextmenu', e => e.preventDefault());
img3d.addEventListener('dblclick', () => send3D({ reset_cam: true }));
img3d.addEventListener('mousedown', e => {
  dragging = true; dragBtn = e.button; lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (dragBtn === 2 || e.shiftKey) {
    if (!panPending) {
      panPending = { dx, dy };
      setTimeout(() => {
        if (panPending) { send3D({ pan: panPending }); panPending = null; }
      }, 35);
    } else {
      panPending.dx += dx; panPending.dy += dy;
    }
  } else {
    if (!orbitPending) {
      orbitPending = { d_azim: -dx * 0.45, d_elev: -dy * 0.35 };
      setTimeout(() => {
        if (orbitPending) { send3D({ orbit: orbitPending }); orbitPending = null; }
      }, 35);
    } else {
      orbitPending.d_azim += -dx * 0.45;
      orbitPending.d_elev += -dy * 0.35;
    }
  }
});
img3d.addEventListener('wheel', e => {
  e.preventDefault();
  send3D({ zoom: { factor: e.deltaY > 0 ? 1.09 : 0.91 } });
}, { passive: false });

// Keyboard WASD + QE driving for humanoids & Spacebar pause
window.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA'].includes((e.target && e.target.tagName) || '')) return;
  if (e.code === 'Space') { e.preventDefault(); togglePause3D(); return; }
  if (!['g1', 'h1', 'h1_2', 'go2'].includes(currentLiveScene)) return;
  const slVx = document.getElementById('slVx'), slVy = document.getElementById('slVy'), slYaw = document.getElementById('slYaw');
  let changed = false;
  if (e.key === 'w' || e.key === 'W') { slVx.value = Math.min(1.0, parseFloat(slVx.value) + 0.10).toFixed(2); changed = true; }
  if (e.key === 's' || e.key === 'S') { slVx.value = Math.max(-0.3, parseFloat(slVx.value) - 0.10).toFixed(2); changed = true; }
  if (e.key === 'a' || e.key === 'A') { slVy.value = Math.min(0.4, parseFloat(slVy.value) + 0.10).toFixed(2); changed = true; }
  if (e.key === 'd' || e.key === 'D') { slVy.value = Math.max(-0.4, parseFloat(slVy.value) - 0.10).toFixed(2); changed = true; }
  if (e.key === 'q' || e.key === 'Q') { slYaw.value = Math.min(0.6, parseFloat(slYaw.value) + 0.10).toFixed(2); changed = true; }
  if (e.key === 'e' || e.key === 'E') { slYaw.value = Math.max(-0.6, parseFloat(slYaw.value) - 0.10).toFixed(2); changed = true; }
  if (changed) updateWalkCmd();
});

let canonModeOn = false;

function switchLive3D(sc) {
  currentLiveScene = sc;
  ['g1', 'h1', 'h1_2', 'go2', 'franka', 'aloha', 'cartpole_ppo'].forEach(id => {
    const el = document.getElementById('tab_' + id);
    if (el) el.classList.toggle('active', id === sc);
  });
  document.getElementById('ctrlWalk').style.display = (['g1', 'h1', 'h1_2', 'go2'].includes(sc)) ? 'flex' : 'none';
  document.getElementById('ctrlFranka').style.display = (sc === 'franka') ? 'flex' : 'none';
  document.getElementById('ctrlAloha').style.display = (sc === 'aloha') ? 'flex' : 'none';
  document.getElementById('ctrlPole').style.display = (sc === 'cartpole_ppo') ? 'flex' : 'none';
  send3D({ scene: sc });
}

function toggleCanonMode() {
  canonModeOn = !canonModeOn;
  const btn = document.getElementById('btnCanon');
  btn.textContent = canonModeOn ? '⚖️ CanonMimic 度量衡：开' : '⚖️ CanonMimic 度量衡：关';
  btn.classList.toggle('active', canonModeOn);
  send3D({ canon_mode: canonModeOn });
}

async function sendNLCommand(overrideText) {
  const inp = document.getElementById('nlInput');
  const txt = (overrideText !== undefined ? overrideText : inp.value).trim();
  if (!txt) return;
  if (overrideText !== undefined) inp.value = txt;
  const r = await fetch('/api/live3d/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ nl_command: txt }),
  });
  const d = await r.json();
  if (d.scene && d.scene !== currentLiveScene) {
    currentLiveScene = d.scene;
    ['g1', 'h1', 'h1_2', 'go2', 'franka', 'aloha', 'cartpole_ppo'].forEach(id => {
      const el = document.getElementById('tab_' + id);
      if (el) el.classList.toggle('active', id === d.scene);
    });
    document.getElementById('ctrlWalk').style.display = (['g1', 'h1', 'h1_2', 'go2'].includes(d.scene)) ? 'flex' : 'none';
    document.getElementById('ctrlFranka').style.display = (d.scene === 'franka') ? 'flex' : 'none';
    document.getElementById('ctrlAloha').style.display = (d.scene === 'aloha') ? 'flex' : 'none';
    document.getElementById('ctrlPole').style.display = (d.scene === 'cartpole_ppo') ? 'flex' : 'none';
  }
  document.getElementById('runBanner').textContent = '🧠 RUA 已编译执行: ' + txt;
}

function quickNL(txt) {
  sendNLCommand(txt);
}

async function triggerFlashStop() {
  await fetch('/api/live3d/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ emergency_stop: true }),
  });
  document.getElementById('runBanner').textContent = '🛑 已触发 FlashRUA 1-token 毫秒级安全急停抢占！';
}

async function exportPointCloudPly() {
  const r = await fetch('/api/live3d/export_ply', { method: 'POST' });
  const d = await r.json();
  if (!d.ok) {
    document.getElementById('runBanner').textContent = '⚠ ' + (d.message || '导出失败');
    return;
  }
  document.getElementById('runBanner').textContent =
    `☁️ 已导出彩色三维点云: outputs/pointclouds/${d.filename} (${d.num_points} 点，可用 Open3D/MeshLab 打开)`;
  const a = document.createElement('a');
  a.href = '/outputs/pointclouds/' + d.filename;
  a.download = d.filename;
  a.click();
}

function toggleAutoAvoid() {
  autoAvoidOn = !autoAvoidOn;
  const btn = document.getElementById('btnAutoAvoid');
  btn.textContent = autoAvoidOn ? '🧭 视觉自动绕障：开' : '🧭 视觉自动绕障：关';
  btn.classList.toggle('active', autoAvoidOn);
  send3D({ auto_avoid: autoAvoidOn });
}

function pickFrankaObj(objName) {
  frankaAuto = true;
  const btn = document.getElementById('btnFrAuto');
  btn.textContent = '🤖 视觉自动抓取：开';
  btn.classList.add('active');
  send3D({ franka_cmd: { target_obj: objName, auto: true } });
}

async function toggleRecordEp() {
  recordingEp = !recordingEp;
  const r = await fetch('/api/live3d/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ record_toggle: recordingEp }),
  });
  const d = await r.json();
  const btn = document.getElementById('btnRecEp');
  btn.textContent = recordingEp ? '⏹ 停止并保存(.npz)' : '🔴 录制示教(LeRobot)';
  btn.classList.toggle('warn', recordingEp);
  if (d.saved_episode) {
    document.getElementById('runBanner').textContent = '💾 已保存 LeRobot 示教轨迹: ' + d.saved_episode;
  }
}

async function openEpisodesDir() {
  const r = await fetch('/api/open_episodes_dir', { method: 'POST' });
  const d = await r.json();
  document.getElementById('runBanner').textContent = (d.ok ? '📂 ' : '❌ ') + d.message;
}

async function openDocDir(key) {
  const r = await fetch('/api/open_doc_dir/' + key, { method: 'POST' });
  const d = await r.json();
  document.getElementById('runBanner').textContent = (d.ok ? '📂 ' : '❌ ') + d.message;
}

function togglePause3D() {
  paused3D = !paused3D;
  document.getElementById('btnPause3D').textContent = paused3D ? '▶ 继续' : '⏸ 暂停';
  send3D({ paused: paused3D });
}

function updateWalkCmd() {
  const vx = parseFloat(document.getElementById('slVx').value);
  const vy = parseFloat(document.getElementById('slVy').value);
  const yaw = parseFloat(document.getElementById('slYaw').value);
  document.getElementById('valVx').textContent = vx.toFixed(2);
  document.getElementById('valVy').textContent = vy.toFixed(2);
  document.getElementById('valYaw').textContent = yaw.toFixed(2);
  send3D({ walk_cmd: { vx, vy, yaw } });
}

function toggleFrankaAuto() {
  frankaAuto = !frankaAuto;
  const btn = document.getElementById('btnFrAuto');
  btn.textContent = frankaAuto ? '🤖 自动抓取循环：开' : '✋ 手动 3D 滑块操控';
  btn.classList.toggle('active', frankaAuto);
  send3D({ franka_cmd: { auto: frankaAuto } });
}

function updateFrankaCmd() {
  if (frankaAuto) toggleFrankaAuto();
  const x = parseFloat(document.getElementById('frX').value);
  const y = parseFloat(document.getElementById('frY').value);
  const z = parseFloat(document.getElementById('frZ').value);
  const grip = parseFloat(document.getElementById('frG').value);
  document.getElementById('vFrX').textContent = x.toFixed(2);
  document.getElementById('vFrY').textContent = y.toFixed(2);
  document.getElementById('vFrZ').textContent = z.toFixed(2);
  document.getElementById('vFrG').textContent = grip > 0.02 ? '张开' : '闭合';
  send3D({ franka_cmd: { x, y, z, grip, auto: false } });
}

function downloadSnap3D() {
  const a = document.createElement('a');
  a.href = '/api/live3d/snapshot.jpg?t=' + Date.now();
  a.download = `embodied_3d_${currentLiveScene}.jpg`;
  a.click();
}

function recordClip5s() {
  const btn = document.getElementById('btnRecClip');
  if (!window.MediaRecorder || btn.disabled) return;
  const cvs = document.createElement('canvas');
  cvs.width = img3d.naturalWidth || 896;
  cvs.height = img3d.naturalHeight || 504;
  const ctx = cvs.getContext('2d');
  const stream = cvs.captureStream(25);
  const chunks = [];
  const rec = new MediaRecorder(stream, { mimeType: 'video/webm' });
  rec.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
  rec.onstop = () => {
    const blob = new Blob(chunks, { type: 'video/webm' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `embodied_live3d_${currentLiveScene}_${Date.now()}.webm`;
    a.click();
    btn.disabled = false;
    btn.textContent = '🎬 录5秒视频';
    document.getElementById('runBanner').textContent = '🎬 已导出 5 秒真 3D 交互录像！';
  };
  btn.disabled = true;
  btn.textContent = '⏺ 录制中(5s)...';
  rec.start();
  const timer = setInterval(() => { try { ctx.drawImage(img3d, 0, 0, cvs.width, cvs.height); } catch (e) {} }, 40);
  setTimeout(() => { clearInterval(timer); rec.stop(); }, 5000);
}

async function shutdownServer() {
  if (!confirm('确定安全关闭具身智能后台 3D 渲染服务并释放 GPU 显存吗？')) return;
  await fetch('/api/shutdown', { method: 'POST' });
  document.getElementById('runBanner').textContent = '⏻ 后台服务已安全关闭（可随时双击桌面 .bat 重新启动）';
}

async function pollLive3DTelemetry() {
  try {
    const r = await fetch('/api/live3d/telemetry');
    const t = await r.json();
    document.getElementById('hudTitle').textContent = '🧊 ' + (t.title || '');
    document.getElementById('hudFps').textContent = `实时 3D: ${t.fps || 0} FPS · 左键旋转 / 右键平移 / 滚轮缩放 / 双击复原`;
    const st = t.stats || {};
    document.getElementById('hudStats').innerHTML = Object.entries(st)
      .map(([k, v]) => `<span class="hud-stat">${k}: ${v}</span>`).join('');
    const eye = t.eye || {};
    if (eye.min_depth_m !== undefined) {
      document.getElementById('eyeMinTag').textContent = `最近距离: ${eye.min_depth_m} m`;
    }
    const objs = eye.objects || [];
    document.getElementById('eyeObjBox').textContent = objs.length
      ? '第一视角检出目标：' + objs.map(o => `${o.name}(距${o.dist_m}m, 尺寸${o.size_cm})`).join(' · ')
      : '第一视角双目视野畅通（前方 6.5m 内无近距障碍物）';
    recordingEp = !!t.recording;
    const btnRec = document.getElementById('btnRecEp');
    if (btnRec) {
      btnRec.textContent = recordingEp ? `⏹ 停止保存(${t.recorded_steps || 0}帧)` : '🔴 录制示教(LeRobot)';
      btnRec.classList.toggle('warn', recordingEp);
    }
    if (t.last_saved_ep) {
      document.getElementById('epStatusBox').innerHTML =
        `💾 <b>最新示教数据已归档</b>：<code>outputs/episodes/${t.last_saved_ep}</code>（含关节状态、控制动作与第一视角深度序列，可直接供 LeRobot 模仿学习加载）。`;
    }
    if (t.rua) {
      const rua = t.rua;
      document.getElementById('ruaRateBadge').textContent =
        `任务成功率: ${rua.success_rate_pct}% (${rua.success_tasks}/${rua.total_tasks})`;
      document.getElementById('ruaRetryBadge').textContent =
        `OpenRUA 自动补抓恢复: ${rua.retry_recoveries}`;
      const fails = Object.entries(rua.failure_reasons || {}).filter(([_, c]) => c > 0).map(([k, c]) => `${k}:${c}`).join(' · ');
      document.getElementById('ruaFailBadge').textContent = '归因统计: ' + (fails || '0异常');
      if (rua.trace && rua.trace.length) {
        const tb = document.getElementById('ruaTraceBox');
        tb.textContent = rua.trace.join('\n');
        tb.scrollTop = tb.scrollHeight;
      }
    }
  } catch (e) {}
}
setInterval(pollLive3DTelemetry, 600);
pollLive3DTelemetry();

// ================= Workbench State & 14-Repo Explorer =================
let activeCat = "ALL";
let cachedRepos = [];
let lastSummaryKey = "";
let reposRendered = false;

async function runDemo(id) {
  const res = await fetch('/api/run/' + id, { method: 'POST' });
  const data = await res.json();
  document.getElementById('runBanner').textContent = data.accepted
    ? '⏳ 正在运行: ' + id + '（完成后自动更新）'
    : '⚠ ' + data.message;
  refreshAll(false);
}

async function launchViewer(id) {
  const res = await fetch('/api/viewer/' + id, { method: 'POST' });
  const data = await res.json();
  document.getElementById('runBanner').textContent = (data.ok ? '✅ ' : '❌ ') + data.message;
}

async function openFolder(repoId) {
  const res = await fetch('/api/open_folder/' + repoId, { method: 'POST' });
  const data = await res.json();
  document.getElementById('runBanner').textContent = (data.ok ? '📂 ' : '❌ ') + data.message;
}

function copyCmd(text, btn) {
  navigator.clipboard.writeText(text).then(() => {
    const old = btn.textContent;
    btn.textContent = '✅ 已复制';
    setTimeout(() => btn.textContent = old, 1400);
  });
}

function renderRepos() {
  const grid = document.getElementById('repoGrid');
  const filtered = activeCat === 'ALL' ? cachedRepos : cachedRepos.filter(r => r.category === activeCat);
  grid.innerHTML = filtered.map(r => {
    const badge = r.pkg_ready
      ? `<span class="badge b-ok">✅ 本机 RTX A6000 已就绪 ${r.pkg_version}</span>`
      : `<span class="badge b-ext">📦 源码已归档 · 按需独立部署</span>`;
    const exHtml = (r.example_scripts || []).slice(0, 3).map(s => `<code>${s}</code>`).join(' · ');
    const safeCmd = r.quick_cmd.replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/"/g, '&quot;');
    return `
      <div class="card">
        <div class="card-head">
          <div>
            <div class="card-title">${r.name} <span style="color:#fbbf24;font-size:12px;">★ ${r.stars}</span></div>
            <div style="font-size:11px;color:#64748b;margin-top:2px;">${r.category} · ${r.commit_sha} (${r.commit_date})</div>
          </div>
          ${badge}
        </div>
        <div class="desc">${r.role_cn}</div>
        <div class="desc" style="color:${r.pkg_ready ? '#86efac' : '#93c5fd'};">💡 ${r.status_note}</div>
        <div class="cmd-box">${r.quick_cmd}</div>
        <div style="font-size:11.5px;color:#94a3b8;line-height:1.45;">示例脚本：${exHtml || '详见仓库 README'}</div>
        <div class="card-actions">
          <div style="display:flex;gap:6px;">
            <button class="mini" onclick="openFolder('${r.id}')">📂 打开目录</button>
            <button class="mini" onclick="copyCmd('${safeCmd}', this)">📋 复制命令</button>
          </div>
          <a href="${r.github_url}" target="_blank" style="font-size:12px;">GitHub 主页 ↗</a>
        </div>
      </div>`;
  }).join('');
}

async function refreshAll(force = false) {
  if (force) {
    last3dSeq = -1;
    lastEyeSeq = -1;
    pumpLive3DFrame();
    pumpEyeFrame();
  }
  const res = await fetch('/api/status');
  const data = await res.json();
  const hw = data.hardware;
  const totalRepos = (data.repos || []).length || 20;
  document.getElementById('telemetry').innerHTML = `
    <span class="pill ok">GPU: ${hw.gpu_name}</span>
    <span class="pill">显存: ${hw.vram_used_mb} / ${hw.vram_total_mb} MiB</span>
    <span class="pill">温度: ${hw.gpu_temp_c}°C · 占用 ${hw.gpu_util_pct}%</span>
    <span class="pill ok">引擎就绪: ${data.repos_ready_count}/${totalRepos} 仓库</span>
    <span class="pill ${hw.cuda_available ? 'ok' : ''}">PyTorch ${hw.torch_version}</span>
    ${hw.wsl2_ready ? `<span class="pill ok">WSL2: ${hw.wsl2_distro}</span>` : ''}
  `;

  document.getElementById('repoHeading').textContent =
    `📦 桌面 ${totalRepos} 套 GitHub 开源资料库统一索引（已本机打通 ${data.repos_ready_count}/${totalRepos} 套）`;

  const rs = data.run_state;
  document.getElementById('btnRunAll').disabled = rs.running;
  if (rs.running) {
    document.getElementById('runBanner').textContent = '⏳ 正在后台运行: ' + rs.current_demo + ' ...';
  } else if (document.getElementById('runBanner').textContent.startsWith('⏳')) {
    document.getElementById('runBanner').textContent = '✅ 实测运行完成！';
  }
    if (rs.last_log) {
      const lb = document.getElementById('logBox');
      lb.textContent = rs.last_log;
      if (rs.running) lb.scrollTop = lb.scrollHeight;
    }

  const summary = data.summary || {};
  const summaryKey = `${summary.updated_at || ''}_${rs.running}`;
  if (force || summaryKey !== lastSummaryKey) {
    lastSummaryKey = summaryKey;
    if (summary.overview_chart) {
      const img = document.getElementById('overviewImg');
      img.style.display = 'block';
      document.getElementById('overviewPlaceholder').style.display = 'none';
      img.src = '/outputs/' + summary.overview_chart + '?t=' + Date.now();
    }

    const results = summary.results || {};
    const demoGrid = document.getElementById('demoGrid');
    demoGrid.innerHTML = Object.entries(data.demos).map(([id, spec]) => {
      const r = results[id];
      const badge = !r ? '<span class="badge b-wait">待运行</span>'
        : r.status === 'ok' ? '<span class="badge b-ok">实测通过</span>'
        : '<span class="badge b-err">运行异常</span>';
      let metricText = '尚未运行，点击下方按钮即可在 RTX A6000 上实测。';
      if (r && r.status === 'ok') {
        metricText = Object.entries(r.metrics || {}).map(([k, v]) => `${k}: ${v}`).join('\n');
      } else if (r && r.error) {
        metricText = r.error;
      }
      let mediaHtml = '';
      if (r && r.artifacts) {
        for (const a of r.artifacts) {
          if (a.endsWith('.mp4')) {
            mediaHtml += `<video controls autoplay loop muted playsinline src="/outputs/${a}"></video>`;
          } else if (a.endsWith('.png') || a.endsWith('.gif')) {
            mediaHtml += `<img src="/outputs/${a}" alt="${a}" />`;
          }
        }
      }
      return `
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">${spec.title}</div>
              <div style="font-size:11px;color:#64748b;">关联仓库：${spec.repos.join(' + ')}</div>
            </div>
            ${badge}
          </div>
          <div class="desc">${spec.desc}</div>
          <div class="metrics">${metricText}</div>
          <div class="media-box">${mediaHtml}</div>
          <button onclick="runDemo('${id}')" ${rs.running ? 'disabled' : ''}>▶ 重跑此 3D 实测模块</button>
        </div>`;
    }).join('');
  }

  if (!reposRendered || force) {
    reposRendered = true;
    cachedRepos = data.repos || [];
    const cats = ['ALL', ...Array.from(new Set(cachedRepos.map(r => r.category)))];
    document.getElementById('catFilters').innerHTML = cats.map(c =>
      `<button class="${activeCat === c ? 'active' : ''}" onclick="activeCat='${c}';renderRepos();refreshFilters()">${c === 'ALL' ? `全部 (${cachedRepos.length})` : c}</button>`
    ).join('');
    renderRepos();
  }
}

function refreshFilters() {
  const btns = document.querySelectorAll('#catFilters button');
  btns.forEach(b => b.classList.toggle('active', b.textContent.startsWith(activeCat === 'ALL' ? '全部' : activeCat)));
}

refreshAll(true);
setInterval(() => refreshAll(false), 2000);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790, help="Dedicated port (8790 avoids 8765 stock_predictor & 8788 tailscale)")
    cli_args = ap.parse_args()
    uvicorn.run(app, host=cli_args.host, port=cli_args.port, log_level="warning", access_log=False)
