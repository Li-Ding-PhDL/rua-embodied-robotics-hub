# -*- coding: utf-8 -*-
"""
Bio-JEPA-Rover v1 · Five-Dimension Biomimetic Embodied Robot Co-Design & Simulation Studio (Port 8790).
Dimensions:
  1. Micro Screw-Level & Harmonic/Tendon 3D Exploded Assembly Inspector
  2. Biomimetic 24-DOF 5-Finger Tendon Coupling, Eigengrasps & Minimum-Jerk Trajectory Designer
  3. Cross-Scale Hardware-Algorithm Stack (25kHz STM32G474 FOC -> 1kHz Spinal Reflex -> 200Hz 18.05M Bio-JEPA -> 2Hz RUA)
  4. Active Foveated Stereo + Wrist Eye-in-Hand Vision, .PLY 3D Point Cloud & LeRobot Recorder
  5. Live Physical Fault Injection & Closed-Loop Engineering Troubleshooting Lab
  + Collapsible Drawer preserving all 22/22 Open-Source Repos & 8 RTX A6000 GPU Benchmarks.
"""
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

from bio_jepa_brain import FAULT_CATALOG, HARDWARE_ALGORITHM_STACK, SYNERGY_PRESETS
from bio_robot_spec import CROSS_STAR_ORDER, SCREW_AND_PART_SPECS
from live3d_engine import get_live3d_engine
from registry import OUTPUTS_DIR, get_catalog_status, get_hardware_telemetry, get_repo_by_id
from sim_engines import DEMO_SPECS, launch_interactive_3d_viewer

app = FastAPI(title="Bio-JEPA 仿生轮臂五指机器人 · 五维正向造机工程 Studio")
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
    return {"ok": True, "service": "embodied_ai_workbench", "edition": "bio_jepa_codesign_studio_v2"}


@app.post("/api/shutdown")
def api_shutdown() -> dict[str, Any]:
    def _exit_soon():
        time.sleep(0.4)
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"ok": True, "message": "后台真 3D 渲染服务已安全关闭"}


@app.get("/api/bio/meta")
def api_bio_meta() -> dict[str, Any]:
    eng = get_live3d_engine()
    return {
        "screw_specs": SCREW_AND_PART_SPECS,
        "cross_star_order": [i + 1 for i in CROSS_STAR_ORDER],
        "synergies": {k: {"label": v["label"], "bio_note": v["bio_note"]} for k, v in SYNERGY_PRESETS.items()},
        "hardware_stack": HARDWARE_ALGORITHM_STACK,
        "fault_catalog": FAULT_CATALOG,
        "jepa": {
            "param_millions": eng.bio.param_millions,
            "param_exact": eng.bio.param_count,
            "device": str(eng.bio.device),
            "sadl": eng.bio.last_sadl_metrics,
        },
    }


@app.post("/api/bio/train_sadl")
def api_bio_train_sadl() -> dict[str, Any]:
    eng = get_live3d_engine()
    return eng.bio.run_sadl_live_training(num_trajs=640, steps=24)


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
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode()
                    + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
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
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode()
                    + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
            else:
                time.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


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


@app.post("/api/live3d/export_ply")
def api_export_ply() -> dict[str, Any]:
    return get_live3d_engine().export_pointcloud_ply()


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


@app.post("/api/open_doc_dir/{doc_key}")
def api_open_doc_dir(doc_key: str) -> dict[str, Any]:
    mapping = {
        "hardware": HUB_DIR.parent / "06_低成本真机Sim2Real硬件与安全方案",
        "papers": HUB_DIR.parent / "07_前沿论文与全栈架构图谱",
        "bio_pack": HUB_DIR.parent / "08_自研仿生轮臂机器人Bio-JEPA-Rover设计包",
    }
    p = mapping.get(doc_key)
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="专题目录不存在")
    try:
        os.startfile(str(p))
        return {"ok": True, "message": f"已打开专题目录: {p}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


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
def api_run_demo(demo_id: str) -> dict[str, Any]:
    if demo_id != "all" and demo_id not in DEMO_SPECS:
        raise HTTPException(status_code=404, detail=f"未知实测模块: {demo_id}")
    with RUN_LOCK:
        if RUN_STATE["running"]:
            return {"accepted": False, "message": f"当前正在执行 {RUN_STATE['current_demo']}，请稍候"}
        RUN_STATE["running"] = True
        RUN_STATE["current_demo"] = demo_id
        RUN_STATE["last_log"] = f"[{datetime.now().strftime('%H:%M:%S')}] 开始执行 {demo_id} ...\n"
    t = threading.Thread(target=_run_subprocess_demo, args=(demo_id,), daemon=True)
    t.start()
    return {"accepted": True, "demo_id": demo_id}


@app.post("/api/viewer/{viewer_id}")
def api_launch_viewer(viewer_id: str) -> dict[str, Any]:
    ok, msg = launch_interactive_3d_viewer(viewer_id)
    return {"ok": ok, "message": msg}


@app.post("/api/open_folder/{repo_id}")
def api_open_folder(repo_id: str) -> dict[str, Any]:
    repo = get_repo_by_id(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="未找到该仓库")
    folder = HUB_DIR.parent / repo["rel_path"]
    if not folder.exists():
        return {"ok": False, "message": f"目录不存在: {folder}"}
    try:
        os.startfile(str(folder))
        return {"ok": True, "message": f"已在资源管理器打开: {folder}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    return HTML_STUDIO


HTML_STUDIO = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Bio-JEPA-Rover v1 · 仿生轮臂五指灵巧机器人正向造机工程 Studio</title>
<style>
  :root {
    --bg: #050914;
    --panel: #0b1222;
    --panel2: #101b33;
    --card: #0d162a;
    --border: #1e3158;
    --accent: #38bdf8;
    --cyan: #22d3ee;
    --green: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --violet: #a78bfa;
    --text: #f1f5f9;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  ::-webkit-scrollbar { width: 7px; height: 7px; }
  ::-webkit-scrollbar-track { background: #060b16; }
  ::-webkit-scrollbar-thumb { background: #233863; border-radius: 4px; }
  body {
    margin: 0; font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
    background: var(--bg); color: var(--text); overflow-x: hidden;
  }

  /* Top Engineering Bar */
  header {
    padding: 11px 20px; background: linear-gradient(90deg, #081022, #102044 55%, #0a1630);
    border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap;
    align-items: center; justify-content: space-between; gap: 10px;
  }
  .brand h1 { margin: 0; font-size: 17.5px; letter-spacing: 0.3px; display: flex; align-items: center; gap: 8px; }
  .brand p { margin: 3px 0 0; font-size: 11.5px; color: var(--muted); }
  .top-right { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .pill {
    background: rgba(56, 189, 248, 0.11); border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; color: #bae6fd; white-space: nowrap;
  }
  .pill.ok { background: rgba(52, 211, 153, 0.14); border-color: rgba(52, 211, 153, 0.45); color: #a7f3d0; }
  .pill.warn { background: rgba(251, 191, 36, 0.16); border-color: rgba(251, 191, 36, 0.5); color: #fde68a; }

  button, select {
    cursor: pointer; border: 1px solid var(--border); background: var(--panel2);
    color: var(--text); padding: 6px 11px; border-radius: 7px; font-size: 12px; font-weight: 600;
    transition: all 0.14s ease; font-family: inherit;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: #38bdf8; }
  button.emerald { background: linear-gradient(135deg, #059669, #0d9488); border-color: #34d399; }
  button.warn { background: linear-gradient(135deg, #d97706, #ea580c); border-color: #fbbf24; }
  button.danger { background: linear-gradient(135deg, #dc2626, #991b1b); border-color: #f87171; }
  button.active { background: #1d4ed8; border-color: #60a5fa; box-shadow: 0 0 0 1px rgba(96,165,250,0.35); }
  button.mini { padding: 4px 9px; font-size: 11.5px; border-radius: 6px; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }

  /* Main Studio Two-Column Grid */
  .studio-shell {
    max-width: 1620px; margin: 0 auto; padding: 12px 16px 32px;
    display: grid; grid-template-columns: 1.28fr 1fr; gap: 14px; align-items: start;
  }
  @media (max-width: 1180px) { .studio-shell { grid-template-columns: 1fr; } }

  /* Left Column: Persistent 3D Stage + Live Engineering Oscilloscopes */
  .stage-col {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 11px; display: flex; flex-direction: column; gap: 9px;
  }
  .mode-bar {
    display: flex; flex-wrap: wrap; gap: 6px; align-items: center; justify-content: space-between;
  }
  .viewport-box {
    position: relative; background: #040812; border: 1px solid #253d6e;
    border-radius: 10px; overflow: hidden; user-select: none;
  }
  #live3dImg {
    width: 100%; aspect-ratio: 16 / 9; display: block; object-fit: cover;
    cursor: grab; -webkit-user-drag: none;
  }
  #live3dImg:active { cursor: grabbing; }
  .hud-top {
    position: absolute; top: 8px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; gap: 8px; pointer-events: none; flex-wrap: wrap;
  }
  .hud-tag {
    background: rgba(6, 11, 23, 0.82); border: 1px solid rgba(56, 189, 248, 0.42);
    border-radius: 7px; padding: 4px 9px; font-size: 11.5px; color: #e0f2fe; backdrop-filter: blur(4px);
  }
  .hud-bottom {
    position: absolute; bottom: 8px; left: 10px; right: 10px;
    display: flex; flex-wrap: wrap; gap: 6px; pointer-events: none;
  }
  .hud-stat {
    background: rgba(6, 11, 23, 0.85); border: 1px solid rgba(52, 211, 153, 0.38);
    border-radius: 6px; padding: 3px 8px; font-family: Consolas, monospace; font-size: 11px; color: #a7f3d0;
  }
  .cam-presets { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }

  /* Real-Time Engineering Oscilloscope & 5-Finger Tactile Panel */
  .scope-grid {
    display: grid; grid-template-columns: 1.35fr 1fr; gap: 9px;
  }
  @media (max-width: 760px) { .scope-grid { grid-template-columns: 1fr; } }
  .scope-box {
    background: #070d1b; border: 1px solid #1b2d52; border-radius: 9px; padding: 8px 10px;
  }
  .scope-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11.5px; color: #93c5fd; font-weight: 700; margin-bottom: 5px;
  }
  canvas.osc { width: 100%; height: 96px; display: block; background: #040811; border-radius: 6px; border: 1px solid #152342; }
  .tactile-bars { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; padding-top: 4px; }
  .tac-col {
    background: #040811; border: 1px solid #172646; border-radius: 6px; padding: 5px 4px;
    display: flex; flex-direction: column; align-items: center; gap: 4px;
  }
  .tac-track {
    width: 16px; height: 52px; background: #0c1528; border-radius: 4px;
    display: flex; align-items: flex-end; overflow: hidden; border: 1px solid #1e325c;
  }
  .tac-fill { width: 100%; background: linear-gradient(180deg, #fbbf24, #10b981); transition: height 0.12s ease; }
  .tac-lbl { font-size: 10.5px; color: #cbd5e1; }
  .tac-val { font-size: 10px; font-family: Consolas, monospace; color: #34d399; }

  /* Right Column: 5-Dimension Co-Design Workbench */
  .design-col {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .dim-tabs {
    display: grid; grid-template-columns: repeat(5, 1fr); background: #070d1a;
    border-bottom: 1px solid var(--border);
  }
  .dim-tab {
    border: none; border-right: 1px solid #162443; border-radius: 0; background: transparent;
    padding: 10px 6px; font-size: 11.8px; color: var(--muted); text-align: center; line-height: 1.3;
  }
  .dim-tab:last-child { border-right: none; }
  .dim-tab.active {
    background: linear-gradient(180deg, #162b56, #0b1222); color: #fff;
    border-bottom: 2px solid var(--accent); box-shadow: none;
  }
  .dim-pane { display: none; padding: 12px 13px; flex-direction: column; gap: 10px; max-height: 760px; overflow-y: auto; }
  .dim-pane.active { display: flex; }

  .sec-box {
    background: var(--card); border: 1px solid #1b2c50; border-radius: 9px; padding: 10px 11px;
    display: flex; flex-direction: column; gap: 7px;
  }
  .sec-title {
    font-size: 12.5px; font-weight: 700; color: #7dd3fc;
    display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap;
  }
  .part-list { display: flex; flex-direction: column; gap: 6px; }
  .part-item {
    background: #081020; border: 1px solid #1a2b4e; border-radius: 8px; padding: 8px 10px;
    cursor: pointer; transition: all 0.14s ease;
  }
  .part-item:hover { border-color: #38bdf8; }
  .part-item.active { border-color: #fbbf24; background: #101b35; }
  .part-head { display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-weight: 700; color: #f8fafc; }
  .part-meta { font-size: 11.2px; color: #94a3b8; margin-top: 4px; line-height: 1.48; }
  .part-warn { font-size: 11px; color: #fca5a5; margin-top: 4px; line-height: 1.42; background: rgba(239,68,68,0.09); padding: 4px 7px; border-radius: 5px; }

  .slider-row { display: flex; align-items: center; gap: 8px; font-size: 11.8px; color: #cbd5e1; }
  .slider-row span.lbl { min-width: 112px; }
  .slider-row input[type=range] { flex: 1; accent-color: #38bdf8; }
  .slider-row span.val { min-width: 44px; text-align: right; font-family: Consolas, monospace; color: #7dd3fc; }

  .syn-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }
  .tier-card {
    background: #081020; border-left: 3px solid #38bdf8; border-top: 1px solid #192a4c;
    border-right: 1px solid #192a4c; border-bottom: 1px solid #192a4c;
    border-radius: 7px; padding: 8px 10px; font-size: 11.3px; line-height: 1.48;
  }
  .code-line {
    font-family: Consolas, monospace; font-size: 11px; color: #a7f3d0;
    background: #040812; border: 1px solid #162646; border-radius: 5px; padding: 4px 7px; margin-top: 4px;
    overflow-x: auto; white-space: nowrap;
  }
  .fault-card {
    background: #081020; border: 1px solid #22355e; border-radius: 8px; padding: 9px 10px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .fault-card.fault-on { border-color: #f87171; background: rgba(127, 29, 29, 0.16); }
  .fault-card.fix-on { border-color: #34d399; background: rgba(6, 78, 59, 0.16); }

  .badge { font-size: 10.5px; padding: 2px 8px; border-radius: 999px; font-weight: 700; white-space: nowrap; }
  .b-ok { background: rgba(52, 211, 153, 0.16); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.4); }
  .b-err { background: rgba(251, 113, 133, 0.18); color: var(--rose); border: 1px solid rgba(251, 113, 133, 0.4); }
  .b-wait { background: rgba(251, 191, 36, 0.15); color: var(--amber); border: 1px solid rgba(251, 191, 36, 0.38); }
  .b-ext { background: rgba(56, 189, 248, 0.15); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.38); }

  /* Collapsible Drawer for 22 Repos & 8 GPU Benchmarks */
  .drawer-wrap {
    max-width: 1620px; margin: 0 auto 28px; padding: 0 16px; display: none;
  }
  .drawer-wrap.open { display: block; }
  .drawer-panel {
    background: var(--panel); border: 1px solid #28447a; border-radius: 12px; padding: 14px;
  }
  .grid-demos { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 12px; margin-top: 10px; }
  .repo-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 10px; margin-top: 10px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .metrics {
    background: #060b16; border: 1px solid #19294b; border-radius: 7px;
    padding: 7px 9px; font-family: Consolas, monospace; font-size: 11.3px; color: #cbd5e1; white-space: pre-wrap;
  }
  .media-box img, .media-box video { width: 100%; border-radius: 7px; border: 1px solid #213358; background: #000; display: block; }
</style>
</head>
<body>

<header>
  <div class="brand">
    <h1>🧬 Bio-JEPA-Rover v1 · 仿生轮臂五指灵巧机器人正向造机工程 Studio</h1>
    <p>从 M3×12 法兰螺钉预紧力矩、Dyneema 仿生肌腱耦合、STM32G474 25kHz FOC 到 18.05M Bio-JEPA 多模态小脑与闭环排障实验室</p>
  </div>
  <div class="top-right">
    <div id="telemetry" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
    <button class="mini" onclick="toggleLegacyDrawer()" id="btnDrawer">📦 展开 22仓 & 8引擎基准抽屉</button>
    <button class="mini" onclick="refreshAll(true)">🔄 刷新</button>
    <button class="mini danger" onclick="shutdownServer()" title="安全关闭后台渲染进程">⏻ 关后台</button>
  </div>
</header>

<!-- Collapsible Legacy 22-Repo & 8-Engine Benchmark Drawer -->
<div class="drawer-wrap" id="legacyDrawer">
  <div class="drawer-panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div style="font-size:14.5px;font-weight:700;color:#7dd3fc;">📦 底层算力底座：22 套开源具身仓库索引（已打通 22/22）& RTX A6000 八大物理引擎实测</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="primary mini" id="btnRunAll" onclick="runDemo('all')">▶ 一键重跑 8 项引擎基准</button>
        <button class="emerald mini" onclick="launchViewer('mujoco_g1')">🪟 独立窗口: G1</button>
        <button class="emerald mini" onclick="launchViewer('mujoco_go2')">🪟 独立窗口: Go2</button>
        <button class="emerald mini" onclick="launchViewer('genesis_franka')">🪟 独立窗口: Genesis</button>
        <button class="mini" onclick="openDocDir('hardware')">📂 06_真机BOM手册</button>
        <button class="mini" onclick="openDocDir('papers')">📂 07_前沿论文原图</button>
        <button class="mini" onclick="toggleLegacyDrawer()">✖ 收起抽屉</button>
      </div>
    </div>
    <span id="runBannerDrawer" style="font-size:12px;color:#fbbf24;display:block;margin-top:4px;"></span>
    <img id="overviewImg" style="display:none;width:100%;max-height:260px;object-fit:contain;margin-top:8px;border-radius:8px;border:1px solid #1e3158;" alt="8引擎吞吐总览" />
    <div class="grid-demos" id="demoGrid"></div>
    <h3 id="repoHeading" style="font-size:14px;color:#dbeafe;margin:16px 0 8px;">📦 22 套开源资料库统一索引</h3>
    <div style="display:flex;gap:6px;flex-wrap:wrap;" id="catFilters"></div>
    <div class="repo-grid" id="repoGrid"></div>
  </div>
</div>

<!-- Main Five-Dimension Positive Robot Engineering Studio -->
<div class="studio-shell">

  <!-- LEFT: Persistent Live 3D Engineering Viewport + Real-Time Oscilloscopes -->
  <div class="stage-col">
    <div class="mode-bar">
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        <button id="scene_bio_rover" class="active" onclick="switchScene('bio_rover')">🦾 自研仿生轮臂五指整机 (Bio-JEPA-Rover)</button>
        <button id="scene_bio_exploded_cad" onclick="switchScene('bio_exploded_cad')">🔩 螺丝级谐波关节+肌腱手指 3D 爆炸台</button>
        <select id="baselineSelect" onchange="if(this.value)switchScene(this.value)" title="切换到参考对比机器人本体">
          <option value="">🔁 对比参考机器人本体...</option>
          <option value="g1">宇树 Unitree G1 双足人形</option>
          <option value="h1">宇树 Unitree H1 全尺寸人形</option>
          <option value="h1_2">宇树 Unitree H1-2 二代人形</option>
          <option value="go2">宇树 Unitree Go2 四足机器狗</option>
          <option value="aloha">DeepMind ALOHA 14-DOF 双臂</option>
          <option value="franka">Franka 7轴 + 3D实体敲键</option>
          <option value="cartpole_ppo">PPO 神经网络倒立摆</option>
        </select>
      </div>
      <span id="runBanner" style="font-size:11.5px;color:#fbbf24;"></span>
    </div>

    <div class="viewport-box" id="vpBox">
      <img id="live3dImg" src="/api/live3d/snapshot.jpg" alt="真 3D 正向造机实时仿真视口" draggable="false" />
      <div class="hud-top">
        <div class="hud-tag" id="hudTitle">🧊 Bio-JEPA-Rover v1 真 3D 仿生物理内核启动中...</div>
        <div class="hud-tag" id="hudFps">实时 3D: -- FPS · 左键旋转 / 右键平移 / 滚轮缩放</div>
      </div>
      <div class="hud-bottom" id="hudStats"></div>
    </div>

    <div class="cam-presets">
      <span style="font-size:11.5px;color:#94a3b8;">🎥 工程机位：</span>
      <button class="mini" onclick="setCamPreset('rover_overview')">🔭 整机全局</button>
      <button class="mini emerald" onclick="setCamPreset('hand_closeup')">🖐️ 五指触觉抓握特写</button>
      <button class="mini" onclick="setCamPreset('wrist_flange')">🔩 腕部8×M3法兰特写</button>
      <button class="mini" onclick="switchScene('bio_exploded_cad');setTimeout(()=>setCamPreset('exploded_joint'),150)">⚙️ 谐波电机爆炸特写</button>
      <button class="mini" onclick="switchScene('bio_exploded_cad');setTimeout(()=>setCamPreset('exploded_finger'),150)">🧵 仿生指节肌腱特写</button>
      <div style="margin-left:auto;display:flex;gap:5px;flex-wrap:wrap;">
        <button class="mini" onclick="togglePause3D()" id="btnPause3D">⏸ 暂停</button>
        <button class="mini" onclick="send3D({reset_sim:true})">🔄 复位</button>
        <button class="mini" onclick="send3D({shuffle_objects:true})">🎲 打乱桌面目标</button>
        <button class="mini" onclick="recordClip5s()" id="btnRecClip">🎬 录5s视频</button>
        <button class="mini" onclick="downloadSnap3D()">📸 存3D图</button>
      </div>
    </div>

    <!-- Real-Time Trajectory / Jerk / Error Oscilloscope + 5-Finger Tactile Bar Graph -->
    <div class="scope-grid">
      <div class="scope-box">
        <div class="scope-head">
          <span>📈 五指轨迹动力学 & 末端误差实时示波器</span>
          <span style="font-size:10.5px;font-weight:400;color:#94a3b8;">
            <b style="color:#38bdf8;">━</b> 屈曲位置 s(t) &nbsp;
            <b style="color:#34d399;">━</b> 急动度 Jerk &nbsp;
            <b style="color:#fb7185;">━</b> 末端定位误差(mm)
          </span>
        </div>
        <canvas id="bioScopeCanvas" class="osc" width="520" height="96"></canvas>
      </div>

      <div class="scope-box">
        <div class="scope-head">
          <span>🖐️ 五指硅胶指腹触觉正压力 F_n (N)</span>
          <span id="slipRiskBadge" class="badge b-ok">滑移风险: 0.00</span>
        </div>
        <div class="tactile-bars">
          <div class="tac-col"><div class="tac-track"><div class="tac-fill" id="tf_0" style="height:4%"></div></div><span class="tac-lbl">拇指 TH</span><span class="tac-val" id="tv_0">0.0N</span></div>
          <div class="tac-col"><div class="tac-track"><div class="tac-fill" id="tf_1" style="height:4%"></div></div><span class="tac-lbl">食指 FF</span><span class="tac-val" id="tv_1">0.0N</span></div>
          <div class="tac-col"><div class="tac-track"><div class="tac-fill" id="tf_2" style="height:4%"></div></div><span class="tac-lbl">中指 MF</span><span class="tac-val" id="tv_2">0.0N</span></div>
          <div class="tac-col"><div class="tac-track"><div class="tac-fill" id="tf_3" style="height:4%"></div></div><span class="tac-lbl">无名 RF</span><span class="tac-val" id="tv_3">0.0N</span></div>
          <div class="tac-col"><div class="tac-track"><div class="tac-fill" id="tf_4" style="height:4%"></div></div><span class="tac-lbl">小指 LF</span><span class="tac-val" id="tv_4">0.0N</span></div>
        </div>
      </div>
    </div>
  </div>

  <!-- RIGHT: Five-Dimension Positive Robot Engineering Tabs -->
  <div class="design-col">
    <div class="dim-tabs">
      <button class="dim-tab active" id="dtab_1" onclick="openDimTab(1)">🔩 01_螺丝与<br>微观装配</button>
      <button class="dim-tab" id="dtab_2" onclick="openDimTab(2)">🧬 02_仿生五指<br>与生物轨迹</button>
      <button class="dim-tab" id="dtab_3" onclick="openDimTab(3)">⚡ 03_芯片总线<br>18M-JEPA</button>
      <button class="dim-tab" id="dtab_4" onclick="openDimTab(4)">👁️ 04_主动双目<br>与手眼视觉</button>
      <button class="dim-tab" id="dtab_5" onclick="openDimTab(5)">🛠️ 05_故障注入<br>与工程排障</button>
    </div>

    <!-- ==================== DIMENSION 1: MICRO SCREW & EXPLODED ASSEMBLY ==================== -->
    <div class="dim-pane active" id="dpane_1">
      <div class="sec-box">
        <div class="sec-title">
          <span>💥 关节模组 + 仿生肌腱手指 3D 实时爆炸拆解与螺钉拧紧工序</span>
          <button class="primary mini" onclick="triggerCrossStarAnim()">▶ 3D演示 8×M3 对角十字拧紧</button>
        </div>
        <div class="slider-row">
          <span class="lbl">3D 轴向爆炸拆解度</span>
          <input type="range" id="slExplode" min="0" max="100" step="2" value="72" oninput="onExplodeSlide(this.value)" />
          <span class="val" id="valExplode">72%</span>
        </div>
        <div style="display:grid;grid-template-columns:136px 1fr;gap:10px;align-items:center;background:#060c19;padding:8px;border-radius:8px;border:1px solid #18294c;">
          <svg id="boltSvg" viewBox="0 0 130 130" width="130" height="130"></svg>
          <div style="font-size:11.3px;color:#cbd5e1;line-height:1.52;">
            <div style="color:#fbbf24;font-weight:700;margin-bottom:3px;">📐 ISO 4762 法兰螺钉对角十字序（防谐波柔轮偏心铁律）</div>
            <div>拧紧顺序：<code style="color:#34d399;">#1 → #5 → #3 → #7 → #2 → #6 → #4 → #8</code></div>
            <div>两步扭矩：初拧 <b>0.60 N·m</b> 贴合定心 → 终拧 <b>1.45 N·m</b> + <b>乐泰 Loctite 243</b> 中强度螺纹锁固胶（2.5mm 内六角扭力批）。</div>
            <div style="color:#93c5fd;margin-top:3px;">💡 点击上方按钮将自动切入 3D 爆炸视图逐颗动画锁紧螺钉！</div>
          </div>
        </div>
      </div>

      <div class="sec-box">
        <div class="sec-title">
          <span>🔩 核心紧固件与机电零件逐件安装 SOP（点击条目联动 3D 特写）</span>
          <button class="emerald mini" onclick="openStudioDoc('bio_pack')">📂 打开 08_图纸与螺丝BOM包</button>
        </div>
        <div class="part-list" id="screwSpecList"></div>
      </div>
    </div>

    <!-- ==================== DIMENSION 2: BIOMIMETIC 5-FINGER & TRAJECTORY ==================== -->
    <div class="dim-pane" id="dpane_2">
      <div class="sec-box">
        <div class="sec-title"><span>🎯 仿生轮臂五指闭环操作任务选择</span></div>
        <div class="syn-grid">
          <button class="mini active" id="task_cube_manip" onclick="setBioTask('cube_manip')">🎲 五指包络抓魔方+指尖协同拨转</button>
          <button class="mini" id="task_pen_insert" onclick="setBioTask('pen_insert')">🤏 三指精密捏笔+垂直倒角插孔</button>
          <button class="mini" id="task_sphere_reflex" onclick="setBioTask('sphere_reflex')">🥚 脆弱球体轻柔抓持+防滑反射</button>
          <button class="mini" id="task_manual_pose" onclick="setBioTask('manual_pose')">🖐️ 手动五指协同/单指肌腱调试</button>
        </div>
      </div>

      <div class="sec-box">
        <div class="sec-title"><span>🧠 人类运动神经科学姿态协同基元 (Eigengrasps, Santello)</span></div>
        <div class="syn-grid" id="synergyBtns"></div>
        <div id="synergyBioNote" style="font-size:11.2px;color:#a7f3d0;background:#060c18;padding:6px 8px;border-radius:6px;border:1px solid #18304c;">
          第 1 阶人类协同基元 (PC1)：拇指鞍状关节 CMC 对掌 + 小指掌骨弓起包络 + 四指屈肌腱同步收紧。
        </div>
      </div>

      <div class="sec-box">
        <div class="sec-title"><span>🌊 生物最小急动度轨迹律 vs 工业阶跃轨迹 & 解剖腱膜耦合</span></div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="mini active" id="prof_min_jerk" onclick="setTrajProfile('min_jerk')">🌊 生物最小急动度 s(τ)=10τ³-15τ⁴+6τ⁵ (平滑钟形速度)</button>
          <button class="mini" id="prof_trapezoidal" onclick="setTrajProfile('trapezoidal')">📐 传统梯形阶跃 (加速度突变激振)</button>
        </div>
        <div class="slider-row" style="margin-top:4px;">
          <span class="lbl">远近指节耦合 κ(DIP/PIP)</span>
          <input type="range" id="slCoupling" min="0.35" max="1.05" step="0.02" value="0.67" oninput="onCouplingChange(this.value)" />
          <span class="val" id="valCoupling">0.67</span>
        </div>
        <div style="font-size:11px;color:#94a3b8;">解剖学说明：人手指深屈肌腱与指背腱膜使远端指节满足 θ_DIP ≈ 0.67·θ_PIP 欠驱动耦合，无需指尖塞电机即可自然包络贴合物体曲面。</div>
      </div>

      <div class="sec-box">
        <div class="sec-title">
          <span>🎚️ 单指肌腱独立微调 & 全向底盘/升降脊柱姿态</span>
          <span style="font-size:10.5px;color:#94a3b8;">拖动自动切至手动实时响应</span>
        </div>
        <div class="slider-row"><span class="lbl">拇指对掌 (CMC THJ5)</span><input type="range" id="cf_thumb_opp" min="0" max="1" step="0.03" value="0.85" oninput="onCustomFinger()"><span class="val" id="cv_thumb_opp">0.85</span></div>
        <div class="slider-row"><span class="lbl">拇指屈曲 (THJ4..1)</span><input type="range" id="cf_thumb_flex" min="0" max="1" step="0.03" value="0.80" oninput="onCustomFinger()"><span class="val" id="cv_thumb_flex">0.80</span></div>
        <div class="slider-row"><span class="lbl">食指屈肌腱 (FF)</span><input type="range" id="cf_index" min="0" max="1" step="0.03" value="0.78" oninput="onCustomFinger()"><span class="val" id="cv_index">0.78</span></div>
        <div class="slider-row"><span class="lbl">中指屈肌腱 (MF)</span><input type="range" id="cf_middle" min="0" max="1" step="0.03" value="0.80" oninput="onCustomFinger()"><span class="val" id="cv_middle">0.80</span></div>
        <div class="slider-row"><span class="lbl">无名指屈肌腱 (RF)</span><input type="range" id="cf_ring" min="0" max="1" step="0.03" value="0.82" oninput="onCustomFinger()"><span class="val" id="cv_ring">0.82</span></div>
        <div class="slider-row"><span class="lbl">小指+掌弓对合 (LF)</span><input type="range" id="cf_little" min="0" max="1" step="0.03" value="0.84" oninput="onCustomFinger()"><span class="val" id="cv_little">0.84</span></div>
        <hr style="border:none;border-top:1px solid #1a2b4c;width:100%;margin:2px 0;" />
        <div class="slider-row"><span class="lbl">全向底盘前后 X (m)</span><input type="range" id="rp_x" min="-0.25" max="0.18" step="0.02" value="0.00" oninput="onRoverPose()"><span class="val" id="rv_x">0.00</span></div>
        <div class="slider-row"><span class="lbl">全向底盘横移 Y (m)</span><input type="range" id="rp_y" min="-0.25" max="0.25" step="0.02" value="0.00" oninput="onRoverPose()"><span class="val" id="rv_y">0.00</span></div>
        <div class="slider-row"><span class="lbl">仿生脊柱升降 Z (m)</span><input type="range" id="rp_spine" min="-0.04" max="0.20" step="0.01" value="0.06" oninput="onRoverPose()"><span class="val" id="rv_spine">+0.06</span></div>
      </div>
    </div>

    <!-- ==================== DIMENSION 3: HARDWARE-ALGORITHM & 18M BIO-JEPA ==================== -->
    <div class="dim-pane" id="dpane_3">
      <div class="sec-box" style="border-color:#2563eb;">
        <div class="sec-title">
          <span>🧠 18.05M 参数 Bio-JEPA + SADL 多模态潜空间世界模型小脑</span>
          <button class="primary mini" id="btnTrainSadl" onclick="trainSadlNow()">⚡ 实训 640 条多模态轨迹 (SADL)</button>
        </div>
        <div style="font-size:11.4px;color:#cbd5e1;line-height:1.5;">
          吸收参考资料一核心架构并补齐纯视觉自遮挡短板：<b>不生成背景像素</b>，仅在 768 维潜空间融合<b>双目视觉 + 4路耦合肌腱张力本体感觉 + 5指触觉正压力/滑移裕度</b>，预测下一时刻接触表征 z_{t+1} = f_θ(z_t, a_t)。
        </div>
        <div class="metrics" id="jepaLiveBox">正在读取 18.05M Bio-JEPA 实时推理遥测...</div>
      </div>

      <div class="sec-box">
        <div class="sec-title"><span>⚡ 四级跨时间尺度「算法 → 芯片 → 总线 → 寄存器」硬件落地矩阵</span></div>
        <div id="hwStackList" style="display:flex;flex-direction:column;gap:7px;"></div>
      </div>
    </div>

    <!-- ==================== DIMENSION 4: ACTIVE STEREO & EYE-IN-HAND VISION ==================== -->
    <div class="dim-pane" id="dpane_4">
      <div class="sec-box">
        <div class="sec-title">
          <span>👁️ 双机位机器视觉：头部主动双目 RGB-D vs 腕部手眼近景</span>
          <div style="display:flex;gap:5px;">
            <button class="mini active" id="cam_eye_cam" onclick="setVisionCam('eye_cam')">👀 头部双目 (eye_cam)</button>
            <button class="mini" id="cam_wrist_cam" onclick="setVisionCam('wrist_cam')">🤚 腕部手眼 (wrist_cam)</button>
          </div>
        </div>
        <img id="robotEyeImg" src="/api/live3d/eye_snapshot.jpg" style="width:100%;border-radius:8px;border:1px solid #243b6b;background:#050914;" alt="第一视角 RGB + 米制深度热力图" />
        <div class="metrics" id="eyeObjBox" style="font-size:11.3px;">正在解算第一视角米制深度与目标三维包络尺寸...</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="emerald mini" onclick="exportPointCloudPly()">☁️ 导出当前视角彩色3D点云 (.PLY)</button>
          <button class="mini" onclick="toggleRecordEp()" id="btnRecEp">🔴 录制 LeRobot 多模态示教 (.NPZ)</button>
          <button class="mini" onclick="openEpisodesDir()">📂 打开示教目录</button>
          <span id="eyeMinTag" class="badge b-ext" style="margin-left:auto;">最近深度: -- m</span>
        </div>
      </div>

      <div class="sec-box">
        <div class="sec-title"><span>🦢 仿生颈部双自由度主动注视控制 (Foveated Gaze Pan/Tilt)</span></div>
        <div class="slider-row"><span class="lbl">颈部水平偏航 Pan</span><input type="range" id="rp_hpan" min="-1.0" max="1.0" step="0.04" value="-0.06" oninput="onHeadPose()"><span class="val" id="rv_hpan">-0.06</span></div>
        <div class="slider-row"><span class="lbl">颈部俯仰注视 Tilt</span><input type="range" id="rp_htilt" min="-0.15" max="0.85" step="0.04" value="0.42" oninput="onHeadPose()"><span class="val" id="rv_htilt">0.42</span></div>
      </div>

      <div class="sec-box">
        <div class="sec-title">
          <span>🗣️ 皮层 RUA 自然语言五原语指令接口（本地零 API 编译）</span>
          <button class="danger mini" onclick="triggerFlashStop()">🛑 FlashRUA 急停</button>
        </div>
        <div style="display:flex;gap:6px;">
          <input id="nlInput" type="text" placeholder="输入任务指令，如：三指捏笔垂直插孔 / 五指抓握拨转魔方 / 切到双臂ALOHA归集黄块..."
            onkeydown="if(event.key==='Enter')sendNLCommand()"
            style="flex:1;background:#050a16;border:1px solid #243b6b;color:#f8fafc;padding:6px 10px;border-radius:7px;font-size:12px;outline:none;" />
          <button class="primary mini" onclick="sendNLCommand()">🚀 执行</button>
        </div>
        <div id="ruaTraceBox" class="metrics" style="max-height:92px;overflow-y:auto;font-size:11px;color:#bae6fd;">[RUA 皮层就绪] 可在各工程模块或参考机器人间联动调度。</div>
      </div>
    </div>

    <!-- ==================== DIMENSION 5: FAULT INJECTION & TROUBLESHOOTING LAB ==================== -->
    <div class="dim-pane" id="dpane_5">
      <div class="sec-box">
        <div class="sec-title">
          <span>🛠️ 具身造机四大真实软硬件故障注入与闭环排障实验室</span>
          <button class="emerald mini" onclick="clearAllFaults()">✨ 一键恢复全机健康</button>
        </div>
        <div style="font-size:11.3px;color:#94a3b8;line-height:1.48;">
          造真机最怕“仿真全对、装机全废”。点击<b>「💥 注入物理故障」</b>可在左侧 3D 物理引擎中真实复现螺丝未对角锁紧、肌腱蠕变死区、指尖油污滑脱与视觉自遮挡四大典型事故，并观察左下方示波器波形恶化；再点<b>「🛠️ 启用工程根治方案」</b>验证软硬件协同修复效果。
        </div>
        <div id="faultList" style="display:flex;flex-direction:column;gap:8px;"></div>
      </div>
    </div>

  </div>
</div>

<script>
// ================= Double-Buffered Self-Healing 3D & RGB-D Frame Pumps =================
let currentLiveScene = 'bio_rover';
let paused3D = false;
let recordingEp = false;
let dragging = false, dragBtn = 0, lastX = 0, lastY = 0, orbitPending = null, panPending = null;

const img3d = document.getElementById('live3dImg');
const eyeImg = document.getElementById('robotEyeImg');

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
        await new Promise(res => { const p = new Image(); p.onload = res; p.onerror = res; p.src = nextUrl; });
        img3d.src = nextUrl;
        if (prev3dBlobUrl) URL.revokeObjectURL(prev3dBlobUrl);
        prev3dBlobUrl = nextUrl;
        if (seq > 0) last3dSeq = seq;
      }
    }
  } catch (e) {} finally { pump3dBusy = false; }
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
        await new Promise(res => { const p = new Image(); p.onload = res; p.onerror = res; p.src = nextUrl; });
        eyeImg.src = nextUrl;
        if (prevEyeBlobUrl) URL.revokeObjectURL(prevEyeBlobUrl);
        prevEyeBlobUrl = nextUrl;
        if (seq > 0) lastEyeSeq = seq;
      }
    }
  } catch (e) {} finally { pumpEyeBusy = false; }
}

setInterval(pumpLive3DFrame, 40);
setInterval(pumpEyeFrame, 95);
document.addEventListener('visibilitychange', () => { if (!document.hidden) { pumpLive3DFrame(); pumpEyeFrame(); } });
pumpLive3DFrame();
pumpEyeFrame();

async function send3D(payload) {
  try {
    await fetch('/api/live3d/control', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
  } catch (e) {}
}

function sendBio(bc) { return send3D({ bio_cmd: bc }); }

// Mouse 3D Orbit / Pan / Wheel Zoom
img3d.addEventListener('contextmenu', e => e.preventDefault());
img3d.addEventListener('dblclick', () => send3D({ reset_cam: true }));
img3d.addEventListener('mousedown', e => { dragging = true; dragBtn = e.button; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (dragBtn === 2 || e.shiftKey) {
    if (!panPending) {
      panPending = { dx, dy };
      setTimeout(() => { if (panPending) { send3D({ pan: panPending }); panPending = null; } }, 35);
    } else { panPending.dx += dx; panPending.dy += dy; }
  } else {
    if (!orbitPending) {
      orbitPending = { d_azim: -dx * 0.45, d_elev: -dy * 0.35 };
      setTimeout(() => { if (orbitPending) { send3D({ orbit: orbitPending }); orbitPending = null; } }, 35);
    } else { orbitPending.d_azim += -dx * 0.45; orbitPending.d_elev += -dy * 0.35; }
  }
});
img3d.addEventListener('wheel', e => {
  e.preventDefault();
  send3D({ zoom: { factor: e.deltaY > 0 ? 1.09 : 0.91 } });
}, { passive: false });

// ================= Studio Tabs & Scene Switching =================
let bioMeta = null;
let latestBioSnap = null;

function openDimTab(idx) {
  for (let i = 1; i <= 5; i++) {
    document.getElementById('dtab_' + i).classList.toggle('active', i === idx);
    document.getElementById('dpane_' + i).classList.toggle('active', i === idx);
  }
}

function switchScene(sc) {
  currentLiveScene = sc;
  document.getElementById('scene_bio_rover').classList.toggle('active', sc === 'bio_rover');
  document.getElementById('scene_bio_exploded_cad').classList.toggle('active', sc === 'bio_exploded_cad');
  if (sc === 'bio_rover' || sc === 'bio_exploded_cad') {
    document.getElementById('baselineSelect').value = '';
  }
  send3D({ scene: sc });
}

function setCamPreset(cp) { sendBio({ camera_preset: cp }); }

function toggleLegacyDrawer() {
  const dr = document.getElementById('legacyDrawer');
  const open = dr.classList.toggle('open');
  document.getElementById('btnDrawer').textContent = open ? '✖ 收起 22仓 & 8引擎基准抽屉' : '📦 展开 22仓 & 8引擎基准抽屉';
}

// ================= Dimension 1: Screw & Exploded CAD Controls =================
function drawBoltCircle(seatedStep = 8, animating = false) {
  const svg = document.getElementById('boltSvg');
  if (!svg) return;
  const order = [1, 5, 3, 7, 2, 6, 4, 8];
  const seated = new Set(order.slice(0, seatedStep));
  const activeBolt = animating && seatedStep < 8 ? order[seatedStep] : -1;
  let html = `<circle cx="65" cy="65" r="56" fill="#0b152b" stroke="#29457a" stroke-width="2"/>
              <circle cx="65" cy="65" r="42" fill="none" stroke="#1e3a6e" stroke-dasharray="3,3" stroke-width="1"/>
              <circle cx="65" cy="65" r="22" fill="#070d1c" stroke="#38bdf8" stroke-width="1.5"/>
              <text x="65" y="63" text-anchor="middle" fill="#7dd3fc" font-size="8.5" font-weight="bold">PCD 46</text>
              <text x="65" y="73" text-anchor="middle" fill="#fbbf24" font-size="7.5">1.45 N·m</text>`;
  for (let i = 0; i < 8; i++) {
    const boltNum = i + 1;
    const ang = (i * Math.PI * 2) / 8 - Math.PI / 2;
    const cx = 65 + 42 * Math.cos(ang);
    const cy = 65 + 42 * Math.sin(ang);
    const isAct = boltNum === activeBolt;
    const isDone = seated.has(boltNum);
    const fill = isAct ? '#ef4444' : (isDone ? '#10b981' : '#334155');
    const stroke = isAct ? '#fde047' : '#e2e8f0';
    html += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isAct ? 9.5 : 8}" fill="${fill}" stroke="${stroke}" stroke-width="1.3"/>
             <text x="${cx.toFixed(1)}" y="${(cy + 3.2).toFixed(1)}" text-anchor="middle" fill="#fff" font-size="8.5" font-weight="bold">#${boltNum}</text>`;
  }
  svg.innerHTML = html;
}

function onExplodeSlide(val) {
  document.getElementById('valExplode').textContent = val + '%';
  if (currentLiveScene !== 'bio_exploded_cad') switchScene('bio_exploded_cad');
  sendBio({ explode_ratio: parseFloat(val) / 100.0 });
}

function triggerCrossStarAnim() {
  switchScene('bio_exploded_cad');
  sendBio({ run_cross_star: true });
  document.getElementById('runBanner').textContent = '🔩 正在 3D 视口演示 8×M3×12 法兰螺钉对角十字序 (#1→#5→#3→#7→#2→#6→#4→#8) 拧紧工序...';
}

function selectScrewPart(partId) {
  document.querySelectorAll('#screwSpecList .part-item').forEach(el => {
    el.classList.toggle('active', el.dataset.pid === partId);
  });
  if (currentLiveScene !== 'bio_exploded_cad') switchScene('bio_exploded_cad');
  const camTarget = (partId.includes('finger') || partId.includes('dyneema')) ? 'exploded_finger' : 'exploded_joint';
  sendBio({ active_part_id: partId, camera_preset: camTarget });
}

// ================= Dimension 2: 5-Finger Synergies & Trajectories =================
function setBioTask(taskName) {
  if (currentLiveScene !== 'bio_rover') switchScene('bio_rover');
  ['cube_manip', 'pen_insert', 'sphere_reflex', 'manual_pose'].forEach(k => {
    const b = document.getElementById('task_' + k);
    if (b) b.classList.toggle('active', k === taskName);
  });
  sendBio({ auto_task: taskName });
}

function selectSynergy(synId) {
  if (currentLiveScene !== 'bio_rover') switchScene('bio_rover');
  document.querySelectorAll('#synergyBtns button').forEach(b => b.classList.toggle('active', b.dataset.syn === synId));
  if (bioMeta && bioMeta.synergies[synId]) {
    document.getElementById('synergyBioNote').textContent = bioMeta.synergies[synId].bio_note;
  }
  sendBio({ synergy_id: synId });
}

function setTrajProfile(p) {
  document.getElementById('prof_min_jerk').classList.toggle('active', p === 'min_jerk');
  document.getElementById('prof_trapezoidal').classList.toggle('active', p === 'trapezoidal');
  sendBio({ traj_profile: p });
}

function onCouplingChange(val) {
  document.getElementById('valCoupling').textContent = parseFloat(val).toFixed(2);
  sendBio({ tendon_coupling: parseFloat(val) });
}

function onCustomFinger() {
  const keys = ['thumb_opp', 'thumb_flex', 'index', 'middle', 'ring', 'little'];
  const cf = {};
  keys.forEach(k => {
    const v = parseFloat(document.getElementById('cf_' + k).value);
    document.getElementById('cv_' + k).textContent = v.toFixed(2);
    cf[k] = v;
  });
  setBioTask('manual_pose');
  sendBio({ custom_fingers: cf });
}

function onRoverPose() {
  const x = parseFloat(document.getElementById('rp_x').value);
  const y = parseFloat(document.getElementById('rp_y').value);
  const spine = parseFloat(document.getElementById('rp_spine').value);
  document.getElementById('rv_x').textContent = x.toFixed(2);
  document.getElementById('rv_y').textContent = y.toFixed(2);
  document.getElementById('rv_spine').textContent = (spine >= 0 ? '+' : '') + spine.toFixed(2);
  sendBio({ rover_pose: { x, y, spine } });
}

function onHeadPose() {
  const hp = parseFloat(document.getElementById('rp_hpan').value);
  const ht = parseFloat(document.getElementById('rp_htilt').value);
  document.getElementById('rv_hpan').textContent = hp.toFixed(2);
  document.getElementById('rv_htilt').textContent = ht.toFixed(2);
  sendBio({ rover_pose: { head_pan: hp, head_tilt: ht } });
}

// ================= Dimension 3: 18.05M Bio-JEPA + SADL Live Training =================
async function trainSadlNow() {
  const btn = document.getElementById('btnTrainSadl');
  btn.disabled = true;
  btn.textContent = '⏳ 正在实训 640 条轨迹...';
  try {
    const r = await fetch('/api/bio/train_sadl', { method: 'POST' });
    const d = await r.json();
    document.getElementById('runBanner').textContent = '⚡ ' + d.status;
  } catch (e) {} finally {
    btn.disabled = false;
    btn.textContent = '⚡ 实训 640 条多模态轨迹 (SADL)';
  }
}

// ================= Dimension 4: Active Stereo / Eye-in-Hand Vision =================
function setVisionCam(cn) {
  document.getElementById('cam_eye_cam').classList.toggle('active', cn === 'eye_cam');
  document.getElementById('cam_wrist_cam').classList.toggle('active', cn === 'wrist_cam');
  if (currentLiveScene !== 'bio_rover') switchScene('bio_rover');
  sendBio({ active_camera: cn });
}

async function exportPointCloudPly() {
  const r = await fetch('/api/live3d/export_ply', { method: 'POST' });
  const d = await r.json();
  if (!d.ok) { document.getElementById('runBanner').textContent = '⚠ ' + d.message; return; }
  document.getElementById('runBanner').textContent = `☁️ 已导出三维点云: ${d.filename} (${d.num_points} 点)`;
  const a = document.createElement('a');
  a.href = '/outputs/pointclouds/' + d.filename;
  a.download = d.filename;
  a.click();
}

async function toggleRecordEp() {
  recordingEp = !recordingEp;
  const r = await fetch('/api/live3d/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ record_toggle: recordingEp }),
  });
  const d = await r.json();
  const btn = document.getElementById('btnRecEp');
  btn.textContent = recordingEp ? '⏹ 停止保存(.NPZ)' : '🔴 录制 LeRobot 多模态示教 (.NPZ)';
  btn.classList.toggle('warn', recordingEp);
  if (d.saved_episode) document.getElementById('runBanner').textContent = '💾 已归档 LeRobot 轨迹: ' + d.saved_episode;
}

async function openEpisodesDir() {
  const r = await fetch('/api/open_episodes_dir', { method: 'POST' });
  const d = await r.json();
  document.getElementById('runBanner').textContent = (d.ok ? '📂 ' : '❌ ') + d.message;
}

async function sendNLCommand() {
  const inp = document.getElementById('nlInput');
  const txt = inp.value.trim();
  if (!txt) return;
  if (txt.includes('笔') || txt.includes('插孔')) { setBioTask('pen_insert'); document.getElementById('runBanner').textContent = '🧠 已切换三指精密捏笔垂直插孔'; return; }
  if (txt.includes('魔方') || txt.includes('五指')) { setBioTask('cube_manip'); document.getElementById('runBanner').textContent = '🧠 已切换五指抓握协同拨转魔方'; return; }
  if (txt.includes('球') || txt.includes('防滑')) { setBioTask('sphere_reflex'); document.getElementById('runBanner').textContent = '🧠 已切换脆弱球体触觉防滑保持'; return; }
  const r = await fetch('/api/live3d/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ nl_command: txt }),
  });
  const d = await r.json();
  if (d.scene) currentLiveScene = d.scene;
  document.getElementById('runBanner').textContent = '🧠 RUA 已执行: ' + txt;
}

async function triggerFlashStop() {
  await send3D({ emergency_stop: true });
  document.getElementById('runBanner').textContent = '🛑 已触发 FlashRUA 1-token 安全急停抢占！';
}

// ================= Dimension 5: Live Fault Injection & Remedies =================
function toggleFault(fid, val) {
  if (currentLiveScene !== 'bio_rover') switchScene('bio_rover');
  const o = {}; o[fid] = val;
  sendBio({ fault: o });
}

function toggleFix(fid, val) {
  if (currentLiveScene !== 'bio_rover') switchScene('bio_rover');
  const o = {}; o[fid] = val;
  sendBio({ fix: o });
}

function clearAllFaults() {
  sendBio({ clear_all_faults: true });
  document.getElementById('runBanner').textContent = '✨ 已清除全部注入故障并恢复全链路健康参数';
}

function renderFaultCards(faultState, fixState) {
  if (!bioMeta || !bioMeta.fault_catalog) return;
  const box = document.getElementById('faultList');
  box.innerHTML = Object.values(bioMeta.fault_catalog).map(fc => {
    const fOn = !!(faultState && faultState[fc.id]);
    const xOn = !!(fixState && fixState[fc.id]);
    const cls = fOn ? (xOn ? 'fault-card fix-on' : 'fault-card fault-on') : 'fault-card';
    const stBadge = !fOn
      ? '<span class="badge b-ok">正常未注入</span>'
      : (xOn ? '<span class="badge b-ok">🛠️ 工程根治已生效</span>' : '<span class="badge b-err">⚠ 故障发作中</span>');
    return `
      <div class="${cls}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span style="font-size:12px;font-weight:700;color:#f8fafc;">${fc.title}</span>
          ${stBadge}
        </div>
        <div style="font-size:11.1px;color:#cbd5e1;line-height:1.45;"><b>故障现象：</b>${fc.phenomenon}</div>
        <div style="font-size:11px;color:#94a3b8;line-height:1.42;"><b>物理根因：</b>${fc.root_cause}</div>
        <div style="font-size:11.1px;color:#a7f3d0;line-height:1.45;"><b>根治方案：</b>${fc.solution}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:2px;">
          <button class="mini ${fOn ? 'danger' : 'warn'}" onclick="toggleFault('${fc.id}', ${!fOn})">
            ${fOn ? '✖ 撤除故障' : '💥 注入物理故障'}
          </button>
          <button class="mini ${fOn && xOn ? 'emerald' : ''}" onclick="toggleFix('${fc.id}', ${!xOn})" ${!fOn ? 'disabled' : ''}>
            ${xOn ? '✅ 工程根治方案已开启' : '🛠️ 启用工程根治方案'}
          </button>
        </div>
      </div>`;
  }).join('');
}

// ================= Oscilloscope Canvas Renderer =================
function drawOscilloscope(waves) {
  const cvs = document.getElementById('bioScopeCanvas');
  if (!cvs || !waves) return;
  const ctx = cvs.getContext('2d');
  const W = cvs.width, H = cvs.height;
  ctx.clearRect(0, 0, W, H);

  // Subtle grid lines
  ctx.strokeStyle = '#12203d';
  ctx.lineWidth = 1;
  for (let y = 18; y < H; y += 20) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

  function plotSeries(arr, color, scale, offset) {
    if (!arr || arr.length < 2) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = (i / (arr.length - 1)) * (W - 8) + 4;
      const y = Math.max(4, Math.min(H - 4, H - offset - arr[i] * scale));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  plotSeries(waves.pos, '#38bdf8', 36, 12);
  plotSeries(waves.jerk, '#34d399', 26, 46);
  plotSeries(waves.err_mm, '#fb7185', 1.15, 8);
}

// ================= Init Static Engineering Specs & Telemetry Loop =================
async function loadBioMeta() {
  const r = await fetch('/api/bio/meta');
  bioMeta = await r.json();

  // Render Dimension 1 Screw & Sub-assembly cards
  const sl = document.getElementById('screwSpecList');
  sl.innerHTML = bioMeta.screw_specs.map((sp, i) => `
    <div class="part-item ${i === 0 ? 'active' : ''}" data-pid="${sp.id}" onclick="selectScrewPart('${sp.id}')">
      <div class="part-head"><span>${sp.name}</span><span class="badge b-ext">${sp.torque_nm.split('（')[0]}</span></div>
      <div class="part-meta"><b>规格：</b>${sp.spec}<br><b>工具与工艺：</b>${sp.tool}</div>
      <div class="part-warn">⚠ <b>装错后果：</b>${sp.failure_if_wrong}</div>
    </div>`).join('');

  // Render Dimension 2 Synergy buttons
  const sb = document.getElementById('synergyBtns');
  sb.innerHTML = Object.entries(bioMeta.synergies).map(([k, v]) => `
    <button class="mini ${k === 'power_grasp' ? 'active' : ''}" data-syn="${k}" onclick="selectSynergy('${k}')">${v.label.split(' (')[0]}</button>
  `).join('');

  // Render Dimension 3 Hardware-Algorithm stack
  const hl = document.getElementById('hwStackList');
  hl.innerHTML = bioMeta.hardware_stack.map(t => `
    <div class="tier-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
        <b style="color:#f8fafc;">${t.tier}</b>
        <span class="badge b-ok">${t.freq}</span>
      </div>
      <div style="color:#93c5fd;margin-top:2px;"><b>硬件芯片：</b>${t.chip}</div>
      <div style="color:#94a3b8;"><b>实时总线：</b>${t.bus}</div>
      <div style="color:#e2e8f0;"><b>核心算法：</b>${t.algorithm}</div>
      <div class="code-line">${t.formula}  //  ${t.code_hint}</div>
    </div>`).join('');

  drawBoltCircle(8, false);
  renderFaultCards({}, { low_friction_slip: true, visual_occlusion: true });
}

let lastFaultHash = '';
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
    if (eye.min_depth_m !== undefined) document.getElementById('eyeMinTag').textContent = `最近深度: ${eye.min_depth_m} m`;
    const objs = eye.objects || [];
    document.getElementById('eyeObjBox').textContent = objs.length
      ? '视觉检出目标：' + objs.map(o => `${o.name}(距 ${o.dist_m}m, 包络 ${o.size_cm})`).join(' · ')
      : '视野畅通（无未遮挡高亮目标）';

    if (t.rua && t.rua.trace && t.rua.trace.length) {
      const tb = document.getElementById('ruaTraceBox');
      tb.textContent = t.rua.trace.slice(-6).join('\n');
    }

    if (t.bio) {
      latestBioSnap = t.bio;
      drawOscilloscope(t.bio.waves);
      drawBoltCircle(t.bio.cross_star_step, t.bio.cross_star_animating);

      const ff = t.bio.finger_forces || [0,0,0,0,0];
      for (let i = 0; i < 5; i++) {
        const pct = Math.min(100, Math.max(4, ff[i] * 42));
        document.getElementById('tf_' + i).style.height = pct + '%';
        document.getElementById('tv_' + i).textContent = ff[i].toFixed(2) + 'N';
      }
      const sr = t.bio.slip_risk || 0;
      const sb = document.getElementById('slipRiskBadge');
      sb.textContent = '滑移风险: ' + sr.toFixed(2);
      sb.className = 'badge ' + (sr > 0.75 ? 'b-err' : (sr > 0.4 ? 'b-wait' : 'b-ok'));

      const sadl = t.bio.sadl || {};
      const tl = (t.bio.tendon_lengths || []).map(v => v.toFixed(2)).join(', ');
      document.getElementById('jepaLiveBox').textContent =
        `模型精确参数量: ${t.bio.param_exact.toLocaleString()} (${t.bio.param_millions}M) · 单步实测延迟: ${t.bio.infer_ms} ms\n` +
        `多模态门控权重: 视觉 α_vis = ${t.bio.vis_gate} | 肌腱+五指触觉 (1-α) = ${(1 - t.bio.vis_gate).toFixed(3)}\n` +
        `四指耦合肌腱行程: [${tl}] rad · ${sadl.status || ''}`;

      const fHash = JSON.stringify(t.bio.faults) + JSON.stringify(t.bio.fixes);
      if (fHash !== lastFaultHash) {
        lastFaultHash = fHash;
        renderFaultCards(t.bio.faults, t.bio.fixes);
      }
    }
  } catch (e) {}
}

// ================= Toolbar Utilities & Legacy Drawer Sync =================
function togglePause3D() {
  paused3D = !paused3D;
  document.getElementById('btnPause3D').textContent = paused3D ? '▶ 继续' : '⏸ 暂停';
  send3D({ paused: paused3D });
}

function downloadSnap3D() {
  const a = document.createElement('a');
  a.href = '/api/live3d/snapshot.jpg?t=' + Date.now();
  a.download = `bio_jepa_studio_${currentLiveScene}.jpg`;
  a.click();
}

function recordClip5s() {
  const btn = document.getElementById('btnRecClip');
  if (!window.MediaRecorder || btn.disabled) return;
  const cvs = document.createElement('canvas');
  cvs.width = img3d.naturalWidth || 896; cvs.height = img3d.naturalHeight || 504;
  const ctx = cvs.getContext('2d');
  const stream = cvs.captureStream(25);
  const chunks = [];
  const rec = new MediaRecorder(stream, { mimeType: 'video/webm' });
  rec.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
  rec.onstop = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(chunks, { type: 'video/webm' }));
    a.download = `bio_jepa_${currentLiveScene}_${Date.now()}.webm`;
    a.click();
    btn.disabled = false; btn.textContent = '🎬 录5s视频';
  };
  btn.disabled = true; btn.textContent = '⏺ 录制中...';
  rec.start();
  const timer = setInterval(() => { try { ctx.drawImage(img3d, 0, 0, cvs.width, cvs.height); } catch (e) {} }, 40);
  setTimeout(() => { clearInterval(timer); rec.stop(); }, 5000);
}

async function shutdownServer() {
  if (!confirm('确定关闭后台真 3D 仿生仿真引擎并释放资源吗？')) return;
  await fetch('/api/shutdown', { method: 'POST' });
  document.getElementById('runBanner').textContent = '⏻ 后台已安全关闭';
}

let activeCat = 'ALL', cachedRepos = [], lastSummaryKey = '', reposRendered = false;

async function runDemo(id) {
  const res = await fetch('/api/run/' + id, { method: 'POST' });
  const d = await res.json();
  document.getElementById('runBannerDrawer').textContent = d.accepted ? ('⏳ 正在后台运行: ' + id) : ('⚠ ' + d.message);
  refreshAll(false);
}

async function launchViewer(id) {
  const r = await fetch('/api/viewer/' + id, { method: 'POST' });
  const d = await r.json();
  document.getElementById('runBannerDrawer').textContent = (d.ok ? '✅ ' : '❌ ') + d.message;
}

async function openDocDir(key) {
  const r = await fetch('/api/open_doc_dir/' + key, { method: 'POST' });
  const d = await r.json();
  document.getElementById('runBannerDrawer').textContent = (d.ok ? '📂 ' : '❌ ') + d.message;
}

async function openStudioDoc(key) {
  const r = await fetch('/api/open_doc_dir/' + key, { method: 'POST' });
  const d = await r.json();
  document.getElementById('runBanner').textContent = (d.ok ? '📂 ' : '❌ ') + d.message;
}

async function openFolder(repoId) {
  const r = await fetch('/api/open_folder/' + repoId, { method: 'POST' });
  const d = await r.json();
  document.getElementById('runBannerDrawer').textContent = (d.ok ? '📂 ' : '❌ ') + d.message;
}

function renderRepos() {
  const grid = document.getElementById('repoGrid');
  const filtered = activeCat === 'ALL' ? cachedRepos : cachedRepos.filter(r => r.category === activeCat);
  grid.innerHTML = filtered.map(r => `
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:start;gap:6px;">
        <div>
          <div style="font-weight:700;font-size:13px;">${r.name} <span style="color:#fbbf24;font-size:11.5px;">★ ${r.stars}</span></div>
          <div style="font-size:10.5px;color:#64748b;">${r.category} · ${r.commit_sha}</div>
        </div>
        ${r.pkg_ready ? `<span class="badge b-ok">✅ 已就绪 ${r.pkg_version}</span>` : `<span class="badge b-ext">📦 已归档</span>`}
      </div>
      <div style="font-size:11.5px;color:#94a3b8;">${r.role_cn}</div>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:auto;">
        <button class="mini" onclick="openFolder('${r.id}')">📂 打开目录</button>
        <a href="${r.github_url}" target="_blank" style="font-size:11.5px;color:#38bdf8;">GitHub ↗</a>
      </div>
    </div>`).join('');
}

async function refreshAll(force = false) {
  if (force) { last3dSeq = -1; lastEyeSeq = -1; pumpLive3DFrame(); pumpEyeFrame(); }
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    const hw = data.hardware;
    const totalRepos = (data.repos || []).length || 22;
    const jepaTag = latestBioSnap ? `${latestBioSnap.param_millions}M JEPA: ${latestBioSnap.infer_ms}ms` : '18.05M Bio-JEPA';
    document.getElementById('telemetry').innerHTML = `
      <span class="pill ok">${hw.gpu_name} (${hw.gpu_temp_c}°C)</span>
      <span class="pill ok">${jepaTag}</span>
      <span class="pill ok">底座: ${data.repos_ready_count}/${totalRepos} 仓就绪</span>
    `;
    document.getElementById('repoHeading').textContent =
      `📦 桌面 ${totalRepos} 套 GitHub 开源资料库统一索引（已本机打通 ${data.repos_ready_count}/${totalRepos} 套）`;

    const rs = data.run_state;
    const summary = data.summary || {};
    const summaryKey = `${summary.updated_at || ''}_${rs.running}`;
    if (force || summaryKey !== lastSummaryKey) {
      lastSummaryKey = summaryKey;
      if (summary.overview_chart) {
        const img = document.getElementById('overviewImg');
        img.style.display = 'block';
        img.src = '/outputs/' + summary.overview_chart + '?t=' + Date.now();
      }
      const results = summary.results || {};
      document.getElementById('demoGrid').innerHTML = Object.entries(data.demos).map(([id, spec]) => {
        const r = results[id];
        const badge = !r ? '<span class="badge b-wait">待运行</span>'
          : r.status === 'ok' ? '<span class="badge b-ok">实测通过</span>' : '<span class="badge b-err">异常</span>';
        let metricText = r && r.status === 'ok'
          ? Object.entries(r.metrics || {}).map(([k, v]) => `${k}: ${v}`).join('\n')
          : (r && r.error ? r.error : '待运行');
        let mediaHtml = '';
        if (r && r.artifacts) {
          for (const a of r.artifacts) {
            if (a.endsWith('.png')) mediaHtml += `<img src="/outputs/${a}" alt="${a}" />`;
          }
        }
        return `<div class="card">
          <div style="display:flex;justify-content:space-between;gap:6px;"><b style="font-size:13px;">${spec.title}</b>${badge}</div>
          <div class="metrics">${metricText}</div>
          <div class="media-box">${mediaHtml}</div>
          <button class="mini" onclick="runDemo('${id}')">▶ 重跑此实测</button>
        </div>`;
      }).join('');
    }
    if (!reposRendered || force) {
      reposRendered = true;
      cachedRepos = data.repos || [];
      const cats = ['ALL', ...Array.from(new Set(cachedRepos.map(r => r.category)))];
      document.getElementById('catFilters').innerHTML = cats.map(c =>
        `<button class="mini ${activeCat === c ? 'active' : ''}" onclick="activeCat='${c}';renderRepos()">${c === 'ALL' ? `全部 (${cachedRepos.length})` : c}</button>`
      ).join('');
      renderRepos();
    }
  } catch (e) {}
}

loadBioMeta();
pollLive3DTelemetry();
setInterval(pollLive3DTelemetry, 450);
refreshAll(true);
setInterval(() => refreshAll(false), 3500);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    cli_args = ap.parse_args()
    uvicorn.run(app, host=cli_args.host, port=cli_args.port, log_level="warning", access_log=False)

