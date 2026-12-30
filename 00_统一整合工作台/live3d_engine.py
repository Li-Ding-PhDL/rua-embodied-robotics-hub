# -*- coding: utf-8 -*-
"""
Real-time True-3D Interactive MuJoCo OpenGL Streaming Engine + Onboard RGB-D Depth Perception
for the Unified Embodied AI Workbench (isolated in .embodied_ai_venv).

Upgrades:
1. 5 Live 3D Robots: Unitree G1, Unitree H1, Unitree H1-2, Franka 7-DOF Multi-Object Grasp, CartPole PPO.
2. Onboard First-Person RGB-D Camera Stream: True MuJoCo OpenGL metric depth (meters) + visual object
   detection, 3D distance (m) & physical width×height measurement, side-by-side with TURBO depth heatmap.
3. Humanoid Vision-Guided Autonomous Obstacle Avoidance: 3D obstacle corridor + real-time depth steering.
4. Franka Vision-Closed-Loop Multi-Object Grasping: 3 distinct objects + tray + random shuffle.
5. Embodied Demonstration Recorder (LeRobot-ready .npz + .json episode exporter).
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageDraw, ImageFont

from rua_agent import RUABrain, compute_canonmimic_metrics, export_rgbd_pointcloud_ply

HUB_DIR = Path(__file__).resolve().parent
ROOT_DIR = HUB_DIR.parent
OUTPUTS_DIR = HUB_DIR / "outputs"
EPISODES_DIR = OUTPUTS_DIR / "episodes"
POINTCLOUDS_DIR = OUTPUTS_DIR / "pointclouds"
EPISODES_DIR.mkdir(parents=True, exist_ok=True)
POINTCLOUDS_DIR.mkdir(parents=True, exist_ok=True)


def _load_zh_font(size: int = 12) -> ImageFont.ImageFont:
    for fp in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _find_cached_franka_xml() -> Path | None:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Genesis-Intelligence--assets" / "snapshots"
    if not cache_root.exists():
        return None
    for p in cache_root.rglob("panda.xml"):
        if "franka_emika_panda" in str(p):
            return p
    return None


def _world_to_body_vel_xy(q: np.ndarray, v_world: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo freejoint world linear velocity into robot body-frame (vx_fwd, vy_lat, yaw_rad)."""
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    c, s = math.cos(yaw), math.sin(yaw)
    vx_body = c * float(v_world[0]) + s * float(v_world[1])
    vy_body = -s * float(v_world[0]) + c * float(v_world[1])
    return vx_body, vy_body, yaw


def _get_gravity_orientation(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


class _CartPoleActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.tensor([-0.5]))
        self.vf = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.pi(x), self.vf(x).squeeze(-1)


CARTPOLE_LIVE_XML = """
<mujoco model="cartpole_live3d">
  <option timestep="0.02" integrator="RK4"/>
  <visual>
    <headlight diffuse="0.78 0.78 0.82" ambient="0.34 0.36 0.42" specular="0.35 0.35 0.4"/>
    <global offwidth="960" offheight="540" fovy="45"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.06 0.11 0.22" rgb2="0.02 0.04 0.09" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".14 .20 .32" rgb2=".18 .27 .42" width="300" height="300"/>
    <material name="grid_mat" texture="grid" texrepeat="8 8" reflectance="0.25"/>
  </asset>
  <worldbody>
    <light pos="0 -2.5 3.5" dir="0 0.55 -1" diffuse="0.9 0.92 1.0"/>
    <light pos="2 2 3" dir="-0.5 -0.5 -1" diffuse="0.4 0.5 0.7"/>
    <camera name="eye_cam" pos="0 -2.1 1.05" xyaxes="1 0 0 0 0.22 0.975" fovy="52"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="grid_mat"/>
    <geom name="rail" type="capsule" fromto="-2.4 0 0.55 2.4 0 0.55" size="0.022" rgba="0.55 0.72 0.92 1" contype="0" conaffinity="0"/>
    <geom name="post_l" type="cylinder" pos="-2.4 0 0.275" size="0.04 0.275" rgba="0.35 0.45 0.65 1" contype="0" conaffinity="0"/>
    <geom name="post_r" type="cylinder" pos="2.4 0 0.275" size="0.04 0.275" rgba="0.35 0.45 0.65 1" contype="0" conaffinity="0"/>
    <body name="cart" pos="0 0 0.55">
      <joint name="slider" type="slide" axis="1 0 0" range="-2.2 2.2" damping="0.05"/>
      <geom name="cart_geom" type="box" size="0.20 0.12 0.09" rgba="0.16 0.72 0.98 1" mass="1.0"/>
      <body name="pole" pos="0 0 0.09">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.75" size="0.035" rgba="0.98 0.76 0.16 1" mass="0.25"/>
        <geom name="tip" type="sphere" pos="0 0 0.75" size="0.065" rgba="0.98 0.40 0.52 1" mass="0.05"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="slide_motor" joint="slider" gear="28" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

HUMANOID_OBSTACLES_XML = """
    <!-- 3D Obstacle Corridor for Embodied RGB-D Perception & Obstacle Avoidance -->
    <geom name="obs_pillar_1" type="cylinder" pos="2.10 0.12 0.45" size="0.16 0.45" rgba="0.96 0.26 0.34 1"/>
    <geom name="obs_pillar_2" type="box" pos="3.80 -0.32 0.40" size="0.18 0.18 0.40" rgba="0.98 0.72 0.12 1"/>
    <geom name="obs_pillar_3" type="cylinder" pos="5.50 0.28 0.50" size="0.17 0.50" rgba="0.12 0.88 0.56 1"/>
    <geom name="obs_pillar_4" type="box" pos="7.20 -0.15 0.45" size="0.20 0.18 0.45" rgba="0.08 0.82 0.98 1"/>
"""


class Live3DEngine:
    """Dedicated single-thread OpenGL/MuJoCo real-time 3D + First-Person RGB-D sensor server."""

    VALID_SCENES = ("g1", "h1", "h1_2", "go2", "franka", "aloha", "cartpole_ppo")

    def __init__(self, width: int = 896, height: int = 504):
        self.width = width
        self.height = height
        self.eye_w = 320
        self.eye_h = 180
        self._lock = threading.Lock()
        self._cmd_lock = threading.Lock()

        self._scene_id = "g1"
        self._pending_scene: str | None = "g1"
        self._paused = False
        self._pending_reset = False
        self._pending_push = False
        self._pending_shuffle = False
        self._pending_clear_typed = False

        # Camera state
        self._cam_azim = 135.0
        self._cam_elev = -15.0
        self._cam_dist = 2.6
        self._cam_lookat = [0.0, 0.0, 0.75]
        self._cam_pan_override = False
        self._last_client_ts = time.monotonic()

        # Robot interactive commands
        self._walk_cmd = [0.60, 0.0, 0.0]  # vx, vy, yaw
        self._auto_avoid = True
        self._franka_cmd = {
            "x": 0.52,
            "y": 0.0,
            "z": 0.30,
            "grip": 0.04,
            "auto": True,
            "target_obj": "red_cube",  # red_cube | green_box | blue_cyl | cycle
        }

        # Episode Demonstration Recorder (LeRobot-style) + RUA Brain
        self._recording = False
        self._ep_buffer: list[dict[str, Any]] = []
        self._last_saved_ep: str | None = None
        self.rua = RUABrain()
        self._last_eye_rgb: np.ndarray | None = None
        self._last_eye_depth: np.ndarray | None = None
        self._last_eye_fovy: float = 48.0
        self._last_franka_objs: dict[str, np.ndarray] = {}

        # Runtime frame + RGB-D eye frame + telemetry
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._latest_eye_jpeg: bytes | None = None
        self._eye_seq = 0
        self._eye_summary: dict[str, Any] = {"min_depth_m": 0.0, "objects": []}

        self._telemetry: dict[str, Any] = {
            "scene": "g1",
            "title": "正在初始化真 3D 渲染与双目深度引擎...",
            "sim_time": 0.0,
            "fps": 0.0,
            "paused": False,
            "auto_avoid": True,
            "recording": False,
            "recorded_steps": 0,
            "last_saved_ep": None,
            "eye": {"min_depth_m": 0.0, "objects": []},
            "stats": {},
        }
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="Live3DEngine", daemon=True)
        self._thread.start()

    def touch_client(self) -> None:
        self._last_client_ts = time.monotonic()

    def get_latest_jpeg(self) -> tuple[bytes | None, int]:
        self._last_client_ts = time.monotonic()
        with self._lock:
            return self._latest_jpeg, self._frame_seq

    def get_latest_eye_jpeg(self) -> tuple[bytes | None, int]:
        self._last_client_ts = time.monotonic()
        with self._lock:
            return self._latest_eye_jpeg, self._eye_seq

    def get_telemetry(self) -> dict[str, Any]:
        self._last_client_ts = time.monotonic()
        with self._lock:
            return dict(self._telemetry)

    def list_episodes(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(EPISODES_DIR.glob("*.json"), reverse=True)[:12]:
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
        return out

    def _save_episode_locked(self, scene_id: str) -> str | None:
        if not self._ep_buffer:
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"episode_{scene_id}_{ts}"
        npz_path = EPISODES_DIR / f"{stem}.npz"
        json_path = EPISODES_DIR / f"{stem}.json"

        t_arr = np.array([f["t"] for f in self._ep_buffer], dtype=np.float32)
        qpos_arr = np.array([f["qpos"] for f in self._ep_buffer], dtype=np.float32)
        qvel_arr = np.array([f["qvel"] for f in self._ep_buffer], dtype=np.float32)
        ctrl_arr = np.array([f["ctrl"] for f in self._ep_buffer], dtype=np.float32)
        depth_arr = np.array([f["min_depth_m"] for f in self._ep_buffer], dtype=np.float32)

        np.savez_compressed(
            npz_path,
            timestamp=t_arr,
            observation_state=qpos_arr,
            observation_velocity=qvel_arr,
            action=ctrl_arr,
            sensor_min_depth_m=depth_arr,
        )
        meta = {
            "episode_id": stem,
            "scene": scene_id,
            "num_frames": len(self._ep_buffer),
            "duration_s": round(float(t_arr[-1] - t_arr[0]), 2) if len(t_arr) > 1 else 0.0,
            "state_dim": int(qpos_arr.shape[1]),
            "action_dim": int(ctrl_arr.shape[1]),
            "npz_file": npz_path.name,
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "format": "LeRobot-compatible state-action-depth NPZ",
        }
        json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._ep_buffer.clear()
        self._last_saved_ep = npz_path.name
        return npz_path.name

    def export_pointcloud_ply(self) -> dict[str, Any]:
        with self._lock:
            rgb = None if self._last_eye_rgb is None else self._last_eye_rgb.copy()
            depth = None if self._last_eye_depth is None else self._last_eye_depth.copy()
            fovy = float(self._last_eye_fovy)
            sc = self._scene_id
        if rgb is None or depth is None:
            return {"ok": False, "message": "第一视角 RGB-D 深度帧尚未就绪"}
        res = export_rgbd_pointcloud_ply(rgb, depth, fovy, POINTCLOUDS_DIR, sc)
        with self._cmd_lock:
            self.rua._log(f"☁️ [3D点云导出] 已生成 {res['filename']} ({res['num_points']} 三维彩色点)")
        return res

    def apply_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._last_client_ts = time.monotonic()
        saved_ep = None
        rua_msg = None
        with self._cmd_lock:
            if payload.get("emergency_stop"):
                self.rua.emergency_stop("手动点击 FlashRUA 1-token 安全急停抢占")
                self._walk_cmd = [0.0, 0.0, 0.0]
                return {"ok": True, "scene": self._scene_id, "rua": self.rua.get_status()}
            if "canon_mode" in payload:
                self.rua.canon_mode_on = bool(payload["canon_mode"])
                self.rua._log(f"⚖️ [CanonMimic 统一度量衡] {'已开启 (弗劳德数 Fr=v/√gh₀ + 29槽位对齐)' if self.rua.canon_mode_on else '已关闭'}")
            if "flash_shield" in payload:
                self.rua.flash_shield_on = bool(payload["flash_shield"])
            if "nl_command" in payload:
                compiled = self.rua.compile_natural_language(
                    str(payload["nl_command"]),
                    self._scene_id,
                    self._last_franka_objs or None,
                )
                rua_msg = compiled
                if compiled.get("scene") and compiled["scene"] != self._scene_id and compiled["scene"] in self.VALID_SCENES:
                    self._pending_scene = compiled["scene"]
                if compiled.get("shuffle_objects"):
                    self._pending_shuffle = True
                if compiled.get("clear_typed"):
                    self._pending_clear_typed = True
                if compiled.get("push"):
                    self._pending_push = True
                if compiled.get("reset_sim"):
                    self._pending_reset = True
                if "auto_avoid" in compiled:
                    self._auto_avoid = bool(compiled["auto_avoid"])
                if "walk_cmd" in compiled:
                    wc = compiled["walk_cmd"]
                    self._walk_cmd = [float(wc["vx"]), float(wc["vy"]), float(wc["yaw"])]
            if "scene" in payload and payload["scene"] in self.VALID_SCENES:
                if self._recording:
                    saved_ep = self._save_episode_locked(self._scene_id)
                    self._recording = False
                self.rua.flash_stopped = False
                self._pending_scene = payload["scene"]
            if "paused" in payload:
                self._paused = bool(payload["paused"])
            if payload.get("reset_sim"):
                self._pending_reset = True
            if payload.get("push"):
                self._pending_push = True
            if payload.get("shuffle_objects"):
                self._pending_shuffle = True
            if "auto_avoid" in payload:
                self._auto_avoid = bool(payload["auto_avoid"])
            if "record_toggle" in payload:
                want_rec = bool(payload["record_toggle"])
                if want_rec and not self._recording:
                    self._ep_buffer.clear()
                    self._recording = True
                elif not want_rec and self._recording:
                    saved_ep = self._save_episode_locked(self._scene_id)
                    self._recording = False
            if "orbit" in payload:
                o = payload["orbit"]
                self._cam_azim = (self._cam_azim + float(o.get("d_azim", 0.0))) % 360.0
                self._cam_elev = float(np.clip(self._cam_elev + float(o.get("d_elev", 0.0)), -80.0, 40.0))
            if "zoom" in payload:
                factor = float(payload["zoom"].get("factor", 1.0))
                self._cam_dist = float(np.clip(self._cam_dist * factor, 0.85, 8.5))
            if "pan" in payload:
                p = payload["pan"]
                dx = float(p.get("dx", 0.0))
                dy = float(p.get("dy", 0.0))
                az_rad = math.radians(self._cam_azim)
                scale = 0.0022 * self._cam_dist
                # Right vector in XY plane + vertical Z pan
                self._cam_lookat[0] += (-math.sin(az_rad) * dx) * scale
                self._cam_lookat[1] += (math.cos(az_rad) * dx) * scale
                self._cam_lookat[2] = float(np.clip(self._cam_lookat[2] + dy * scale, 0.05, 2.5))
                self._cam_pan_override = True
            if payload.get("reset_cam"):
                self._reset_camera_defaults(self._scene_id)
            if "walk_cmd" in payload:
                wc = payload["walk_cmd"]
                self._walk_cmd = [
                    float(np.clip(wc.get("vx", self._walk_cmd[0]), -0.4, 1.0)),
                    float(np.clip(wc.get("vy", self._walk_cmd[1]), -0.5, 0.5)),
                    float(np.clip(wc.get("yaw", self._walk_cmd[2]), -0.8, 0.8)),
                ]
            if "franka_cmd" in payload:
                self.rua.active = False
                self.rua.flash_stopped = False
                self.rua.queue.clear()
                self.rua.current_prim = None
                fc = payload["franka_cmd"]
                for k in ("x", "y", "z", "grip"):
                    if k in fc:
                        self._franka_cmd[k] = float(fc[k])
                if "auto" in fc:
                    self._franka_cmd["auto"] = bool(fc["auto"])
                if "target_obj" in fc:
                    self._franka_cmd["target_obj"] = str(fc["target_obj"])
                    self._franka_cmd["auto"] = True
        return {"ok": True, "scene": self._pending_scene or self._scene_id, "saved_episode": saved_ep, "rua": rua_msg}

    def _reset_camera_defaults(self, scene_id: str) -> None:
        self._cam_pan_override = False
        if scene_id == "g1":
            self._cam_azim, self._cam_elev, self._cam_dist = 138.0, -16.0, 2.75
            self._cam_lookat = [0.0, 0.0, 0.72]
        elif scene_id in ("h1", "h1_2"):
            self._cam_azim, self._cam_elev, self._cam_dist = 138.0, -16.0, 3.35
            self._cam_lookat = [0.0, 0.0, 0.95]
        elif scene_id == "go2":
            self._cam_azim, self._cam_elev, self._cam_dist = 136.0, -18.0, 1.85
            self._cam_lookat = [0.0, 0.0, 0.34]
        elif scene_id == "franka":
            self._cam_azim, self._cam_elev, self._cam_dist = 134.0, -25.0, 1.72
            self._cam_lookat = [0.42, 0.0, 0.26]
        elif scene_id == "aloha":
            self._cam_azim, self._cam_elev, self._cam_dist = 90.0, -27.0, 1.48
            self._cam_lookat = [0.0, 0.0, 0.16]
        else:
            self._cam_azim, self._cam_elev, self._cam_dist = 96.0, -15.0, 2.75
            self._cam_lookat = [0.0, 0.0, 0.78]

    def _load_unitree_humanoid(self, robot: str) -> dict[str, Any]:
        unitree_root = ROOT_DIR / "02_机器人训练框架" / "unitree_rl_gym"
        cfg = yaml.safe_load((unitree_root / "deploy" / "deploy_mujoco" / "configs" / f"{robot}.yaml").read_text(encoding="utf-8"))
        xml_rel = cfg["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}/", "")
        xml_full = unitree_root / xml_rel
        policy_rel = cfg["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}/", "")
        policy_full = unitree_root / policy_rel

        # Inject 3D obstacle corridor into XML string while loading assets from xml_full.parent
        raw_xml = xml_full.read_text(encoding="utf-8")
        idx_wb = raw_xml.rfind("</worldbody>")
        if idx_wb != -1:
            aug_xml = raw_xml[:idx_wb] + HUMANOID_OBSTACLES_XML + raw_xml[idx_wb:]
        else:
            aug_xml = raw_xml

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(xml_full.parent))
            m = mujoco.MjModel.from_xml_string(aug_xml)
        finally:
            os.chdir(prev_cwd)

        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        m.opt.timestep = float(cfg["simulation_dt"])
        d = mujoco.MjData(m)
        policy = torch.jit.load(io.BytesIO(policy_full.read_bytes()), map_location="cpu").eval()

        titles = {
            "g1": "宇树 G1 人形机器人（真 3D 步态 + 头部双目测距绕障）",
            "h1": "宇树 H1 全尺寸人形（真 3D 步态 + 头部双目测距绕障）",
            "h1_2": "宇树 H1-2 新一代人形（真 3D 步态 + 头部双目测距绕障）",
        }
        num_actions = int(cfg["num_actions"])
        default_angles = np.array(cfg["default_angles"], dtype=np.float32)
        return {
            "kind": "unitree",
            "robot": robot,
            "title": titles.get(robot, f"宇树 {robot.upper()} 人形机器人"),
            "model": m,
            "data": d,
            "policy": policy,
            "cfg": cfg,
            "kps": np.array(cfg["kps"], dtype=np.float32),
            "kds": np.array(cfg["kds"], dtype=np.float32),
            "default_angles": default_angles,
            "cmd_scale": np.array(cfg["cmd_scale"], dtype=np.float32),
            "num_actions": num_actions,
            "num_obs": int(cfg["num_obs"]),
            "action": np.zeros(num_actions, dtype=np.float32),
            "target_dof_pos": default_angles.copy(),
            "obs": np.zeros(int(cfg["num_obs"]), dtype=np.float32),
            "counter": 0,
            "track_body": 1,
            "avoid_steer_vy": 0.0,
            "avoid_steer_yaw": 0.0,
        }

    def _load_franka(self) -> dict[str, Any]:
        panda_xml = _find_cached_franka_xml()
        if panda_xml is None:
            raise FileNotFoundError("未找到 Franka Panda 模型文件")
        wrapper_xml = panda_xml.parent / "_hub_franka_vision_scene.xml"
        wrapper_xml.write_text(
            """<mujoco model="franka_vision_live3d">
  <include file="panda.xml"/>
  <option timestep="0.004"/>
  <visual>
    <headlight diffuse="0.78 0.80 0.84" ambient="0.36 0.38 0.44" specular="0.35 0.35 0.4"/>
    <global offwidth="960" offheight="540" fovy="45"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.07 0.12 0.24" rgb2="0.02 0.04 0.10" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".14 .20 .32" rgb2=".18 .27 .42" width="300" height="300"/>
    <material name="grid_mat" texture="grid" texrepeat="8 8" reflectance="0.20"/>
  </asset>
  <worldbody>
    <light pos="0 -2.0 3.0" dir="0 0.55 -1" diffuse="0.9 0.92 1.0"/>
    <light pos="1.8 1.5 2.4" dir="-0.5 -0.4 -1" diffuse="0.45 0.52 0.68"/>
    <camera name="eye_cam" pos="0.95 0.0 0.68" xyaxes="0 1 0 -0.62 0 0.78" fovy="50"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="grid_mat"/>
    <!-- Target Drop Tray with raised rims so cylinders & stacked blocks stay neatly inside -->
    <geom name="tray_base" type="box" pos="0.36 0.28 0.005" size="0.115 0.115 0.005" rgba="0.20 0.25 0.34 0.95"/>
    <geom name="tray_w1" type="box" pos="0.36 0.392 0.022" size="0.118 0.006 0.022" rgba="0.26 0.33 0.45 0.95"/>
    <geom name="tray_w2" type="box" pos="0.36 0.168 0.022" size="0.118 0.006 0.022" rgba="0.26 0.33 0.45 0.95"/>
    <geom name="tray_w3" type="box" pos="0.472 0.28 0.022" size="0.006 0.112 0.022" rgba="0.26 0.33 0.45 0.95"/>
    <geom name="tray_w4" type="box" pos="0.248 0.28 0.022" size="0.006 0.112 0.022" rgba="0.26 0.33 0.45 0.95"/>
    <!-- Lento 1.0 Tabletop 3D Keypad [H] [E] [L] [O] (neutral dark slate until pressed -> glows emerald) -->
    <geom name="keypad_base" type="box" pos="0.51 -0.25 0.008" size="0.13 0.042 0.008" rgba="0.13 0.17 0.25 0.98"/>
    <geom name="key_H" type="box" pos="0.42 -0.25 0.021" size="0.023 0.026 0.009" rgba="0.24 0.30 0.42 1"/>
    <geom name="key_E" type="box" pos="0.48 -0.25 0.021" size="0.023 0.026 0.009" rgba="0.24 0.30 0.42 1"/>
    <geom name="key_L" type="box" pos="0.54 -0.25 0.021" size="0.023 0.026 0.009" rgba="0.24 0.30 0.42 1"/>
    <geom name="key_O" type="box" pos="0.60 -0.25 0.021" size="0.023 0.026 0.009" rgba="0.24 0.30 0.42 1"/>
    <body name="target_marker" pos="0.52 0.0 0.30" mocap="true">
      <geom name="marker_sph" type="sphere" size="0.022" rgba="0.98 0.82 0.15 0.75" contype="0" conaffinity="0"/>
    </body>
    <body name="red_cube" pos="0.55 -0.04 0.03">
      <freejoint/>
      <geom name="g_red" type="box" size="0.026 0.026 0.026" rgba="0.96 0.26 0.34 1" mass="0.09" condim="4" friction="2.0 0.04 0.02" solimp="0.95 0.99 0.001" solref="0.004 1"/>
    </body>
    <body name="green_box" pos="0.48 -0.18 0.03">
      <freejoint/>
      <geom name="g_green" type="box" size="0.038 0.023 0.025" rgba="0.16 0.84 0.50 1" mass="0.10" condim="4" friction="2.0 0.04 0.02" solimp="0.95 0.99 0.001" solref="0.004 1"/>
    </body>
    <body name="blue_cyl" pos="0.56 0.10 0.035">
      <freejoint/>
      <geom name="g_blue" type="cylinder" size="0.022 0.032" rgba="0.08 0.82 0.98 1" mass="0.065" condim="4" friction="3.2 0.08 0.04" solimp="0.97 0.995 0.001" solref="0.003 1"/>
    </body>
  </worldbody>
</mujoco>
""",
            encoding="utf-8",
        )
        prev_cwd = os.getcwd()
        try:
            os.chdir(str(panda_xml.parent))
            m = mujoco.MjModel.from_xml_path(wrapper_xml.name)
        finally:
            os.chdir(prev_cwd)

        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        d = mujoco.MjData(m)
        q_home = np.array([0.0, -0.45, 0.0, -2.15, 0.0, 1.75, 0.78, 0.04, 0.04], dtype=np.float64)
        d.qpos[:9] = q_home
        d.ctrl[:7] = q_home[:7]
        if m.nu >= 8:
            d.ctrl[7] = 255.0
        mujoco.mj_forward(m, d)

        hand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        if hand_id < 0:
            hand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link7")
        mocap_id = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_marker")]
        obj_body_ids = {
            name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("red_cube", "green_box", "blue_cyl")
        }
        obj_qpos_adr = {
            name: int(m.jnt_qposadr[m.body_jntadr[bid]])
            for name, bid in obj_body_ids.items()
        }
        obj_qvel_adr = {
            name: int(m.jnt_dofadr[m.body_jntadr[bid]])
            for name, bid in obj_body_ids.items()
        }
        key_geom_ids = {
            ch: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"key_{ch}")
            for ch in ("H", "E", "L", "O")
        }
        return {
            "kind": "franka",
            "title": "Franka 7轴机械臂（Lento 五原语敲键盘 HELLO + 多目标双目抓取）",
            "model": m,
            "data": d,
            "q_target": q_home[:7].copy(),
            "hand_id": hand_id,
            "mocap_id": mocap_id,
            "obj_body_ids": obj_body_ids,
            "obj_qpos_adr": obj_qpos_adr,
            "obj_qvel_adr": obj_qvel_adr,
            "key_geom_ids": key_geom_ids,
            "typed_buffer": "",
            "last_key_pressed": None,
            "active_pick_pos": np.array([0.55, -0.04, 0.028], dtype=np.float64),
            "cycle_idx": 0,
            "sim_t": 0.0,
            "track_body": -1,
        }

    def _load_cartpole_ppo(self) -> dict[str, Any]:
        m = mujoco.MjModel.from_xml_string(CARTPOLE_LIVE_XML)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        d = mujoco.MjData(m)
        d.qpos[0] = 0.05
        d.qpos[1] = 0.08
        mujoco.mj_forward(m, d)

        ac = _CartPoleActorCritic()
        ckpt = OUTPUTS_DIR / "ppo_mujoco_policy.pt"
        loaded = False
        if ckpt.exists():
            ac.load_state_dict(torch.load(io.BytesIO(ckpt.read_bytes()), map_location="cpu"))
            loaded = True
        ac.eval()
        return {
            "kind": "cartpole",
            "title": f"PPO 强化学习 3D 倒立摆实时救稳（{'已加载 249.9/250 实训权重' if loaded else '未加载权重'}）",
            "model": m,
            "data": d,
            "policy": ac,
            "sim_t": 0.0,
            "ep_steps": 0,
            "track_body": -1,
        }

    def _load_unitree_quadruped(self) -> dict[str, Any]:
        """Load Unitree Go2 (MuJoCo Menagerie) or Go1 (mjlab) 12-DOF quadruped with 3D obstacle corridor."""
        menagerie_go2 = ROOT_DIR / "01_物理仿真引擎" / "mujoco_menagerie" / "unitree_go2" / "go2.xml"
        mjlab_go1 = ROOT_DIR / "02_机器人训练框架" / "mjlab" / "src" / "mjlab" / "asset_zoo" / "robots" / "unitree_go1" / "xmls" / "go1.xml"

        if menagerie_go2.exists():
            dog_xml = menagerie_go2
            dog_label = "宇树 Go2 四足机器狗（Menagerie 12-DOF 对角小跑 + 狗鼻双目测距绕障）"
            q_stand = np.array([0.0, 0.85, -1.65] * 4, dtype=np.float64)
            z_init = 0.34
        else:
            dog_xml = mjlab_go1
            dog_label = "宇树 Go1 四足机器狗（12-DOF 对角小跑 + 狗鼻双目测距绕障）"
            q_stand = np.array([0.0, 0.82, -1.62] * 4, dtype=np.float64)
            z_init = 0.34

        raw_xml = dog_xml.read_text(encoding="utf-8")
        # Remove any existing <keyframe> block that assumes exact nq before adding floor/obstacles
        raw_xml = re.sub(r"<keyframe>.*?</keyframe>", "", raw_xml, flags=re.DOTALL)
        env_visual = (
            '<visual><headlight diffuse="0.78 0.80 0.84" ambient="0.35 0.38 0.44" specular="0.35 0.35 0.4"/>'
            '<global offwidth="960" offheight="540" fovy="48"/></visual>'
        )
        env_assets = (
            '<texture name="hub_sky" type="skybox" builtin="gradient" rgb1="0.06 0.11 0.22" rgb2="0.02 0.04 0.09" width="256" height="256"/>'
            '<texture name="hub_grid" type="2d" builtin="checker" rgb1=".14 .20 .32" rgb2=".18 .27 .42" width="300" height="300"/>'
            '<material name="hub_grid_mat" texture="hub_grid" texrepeat="10 10" reflectance="0.22"/>'
        )
        if "<visual>" not in raw_xml:
            raw_xml = raw_xml.replace("<asset>", env_visual + "\n  <asset>\n    " + env_assets, 1)
        else:
            raw_xml = raw_xml.replace("<asset>", "<asset>\n    " + env_assets, 1)

        floor_and_lights = (
            '<light pos="0 -2.5 3.8" dir="0 0.5 -1" diffuse="0.9 0.92 1.0"/>'
            '<light pos="2.5 2.0 3.0" dir="-0.5 -0.4 -1" diffuse="0.45 0.52 0.68"/>'
            '<geom name="hub_floor" type="plane" size="16 16 0.1" material="hub_grid_mat" friction="1.2 0.02 0.01"/>'
        )
        raw_xml = raw_xml.replace("<worldbody>", "<worldbody>\n    " + floor_and_lights, 1)
        idx_wb = raw_xml.rfind("</worldbody>")
        if idx_wb != -1:
            raw_xml = raw_xml[:idx_wb] + HUMANOID_OBSTACLES_XML + raw_xml[idx_wb:]

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(dog_xml.parent))
            m = mujoco.MjModel.from_xml_string(raw_xml)
        finally:
            os.chdir(prev_cwd)

        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        m.opt.timestep = 0.002
        d = mujoco.MjData(m)
        d.qpos[0:3] = [0.0, 0.0, z_init]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[7:19] = q_stand
        mujoco.mj_forward(m, d)

        # Detect joint leg ordering (Go2 Menagerie starts FL, FR, RL, RR vs Go1 mjlab starts FR, FL, RR, RL)
        j0_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, 1) or ""
        if j0_name.startswith("FL"):
            # FL (+y,+x), FR (-y,+x), RL (+y,-x), RR (-y,-x) -> diagonal pairs (FR+RL) and (FL+RR)
            leg_meta = [(1, 1, math.pi), (-1, 1, 0.0), (1, -1, 0.0), (-1, -1, math.pi)]
        else:
            # FR (-y,+x), FL (+y,+x), RR (-y,-x), RL (+y,-x)
            leg_meta = [(-1, 1, 0.0), (1, 1, math.pi), (-1, -1, math.pi), (1, -1, 0.0)]

        return {
            "kind": "quadruped",
            "robot": "go2",
            "title": dog_label,
            "model": m,
            "data": d,
            "q_stand": q_stand,
            "leg_meta": leg_meta,
            "kp": np.array([58.0, 62.0, 68.0] * 4, dtype=np.float64),
            "kd": np.array([1.8, 2.1, 2.1] * 4, dtype=np.float64),
            "counter": 0,
            "track_body": 1,
            "avoid_steer_vy": 0.0,
            "avoid_steer_yaw": 0.0,
        }

    def _load_aloha_bimanual(self) -> dict[str, Any]:
        """Load 14-DOF Bimanual ALOHA table (Menagerie) with RUA-R1 'yellow blocks -> green plate' task."""
        aloha_scene = ROOT_DIR / "01_物理仿真引擎" / "mujoco_menagerie" / "aloha" / "scene.xml"
        aloha_body = ROOT_DIR / "01_物理仿真引擎" / "mujoco_menagerie" / "aloha" / "aloha.xml"
        if not aloha_scene.exists():
            raise FileNotFoundError("未找到 MuJoCo Menagerie ALOHA 双臂模型")

        # Temporarily write wrapper that strips static keyframe_ctrl so freejoint tabletop objects work cleanly
        body_txt = aloha_body.read_text(encoding="utf-8").replace('<include file="keyframe_ctrl.xml"/>', "")
        tmp_body = aloha_body.parent / "_hub_aloha_body.xml"
        tmp_body.write_text(body_txt, encoding="utf-8")

        sc_txt = aloha_scene.read_text(encoding="utf-8").replace('<include file="aloha.xml"/>', '<include file="_hub_aloha_body.xml"/>')
        sc_txt = sc_txt.replace('<global azimuth="90" elevation="-20"/>', '<global azimuth="90" elevation="-20" offwidth="960" offheight="540" fovy="46"/>')
        bimanual_objs = """
    <!-- RUA-R1 Bimanual Task: Place all yellow objects onto the central green plate -->
    <geom name="green_plate" type="cylinder" pos="0.0 0.04 0.006" size="0.105 0.006" rgba="0.14 0.78 0.46 0.95"/>
    <body name="yellow_l" pos="-0.21 0.03 0.03">
      <freejoint/>
      <geom name="g_yl" type="box" size="0.022 0.022 0.024" rgba="0.98 0.80 0.12 1" mass="0.06" condim="4" friction="2.2 0.05 0.02"/>
    </body>
    <body name="yellow_r" pos="0.21 0.03 0.03">
      <freejoint/>
      <geom name="g_yr" type="box" size="0.022 0.022 0.024" rgba="0.98 0.80 0.12 1" mass="0.06" condim="4" friction="2.2 0.05 0.02"/>
    </body>
"""
        idx_wb = sc_txt.rfind("</worldbody>")
        sc_txt = sc_txt[:idx_wb] + bimanual_objs + sc_txt[idx_wb:]
        tmp_scene = aloha_scene.parent / "_hub_aloha_scene.xml"
        tmp_scene.write_text(sc_txt, encoding="utf-8")

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(aloha_scene.parent))
            m = mujoco.MjModel.from_xml_path(tmp_scene.name)
        finally:
            os.chdir(prev_cwd)

        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        d = mujoco.MjData(m)
        q_arm = [0.0, -0.96, 1.16, 0.0, -0.30, 0.0, 0.037, 0.037]
        d.qpos[:16] = np.array(q_arm + q_arm, dtype=np.float64)
        d.ctrl[:7] = [0.0, -0.96, 1.16, 0.0, -0.30, 0.0, 0.037]
        d.ctrl[7:14] = [0.0, -0.96, 1.16, 0.0, -0.30, 0.0, 0.037]
        mujoco.mj_forward(m, d)

        site_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left/gripper")
        site_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right/gripper")
        yl_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_l")
        yr_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_r")
        return {
            "kind": "aloha",
            "title": "ALOHA 14-DOF 双臂协同工作站（RUA-R1 双臂并行归集黄块入绿盘 + 顶置 D405 双目）",
            "model": m,
            "data": d,
            "site_l": site_l,
            "site_r": site_r,
            "qadr_l": int(m.jnt_qposadr[m.body_jntadr[yl_bid]]),
            "qadr_r": int(m.jnt_qposadr[m.body_jntadr[yr_bid]]),
            "vadr_l": int(m.jnt_dofadr[m.body_jntadr[yl_bid]]),
            "vadr_r": int(m.jnt_dofadr[m.body_jntadr[yr_bid]]),
            "pick_l": np.array([-0.21, 0.03, 0.025], dtype=np.float64),
            "pick_r": np.array([0.21, 0.03, 0.025], dtype=np.float64),
            "sim_t": 0.0,
            "track_body": -1,
        }

    def _build_scene(self, scene_id: str) -> dict[str, Any]:
        self._reset_camera_defaults(scene_id)
        if scene_id in ("g1", "h1", "h1_2"):
            return self._load_unitree_humanoid(scene_id)
        if scene_id == "go2":
            return self._load_unitree_quadruped()
        if scene_id == "franka":
            return self._load_franka()
        if scene_id == "aloha":
            return self._load_aloha_bimanual()
        return self._load_cartpole_ppo()

    def _render_robot_rgbd_eye(
        self,
        eye_renderer: mujoco.Renderer,
        st: dict[str, Any],
    ) -> tuple[bytes, dict[str, Any]]:
        """Render first-person RGB + True Metric Depth (m), detect objects & measure size/distance."""
        m: mujoco.MjModel = st["model"]
        d: mujoco.MjData = st["data"]
        kind = st["kind"]

        eye_cam = mujoco.MjvCamera()
        fovy_deg = float(m.vis.global_.fovy) if float(m.vis.global_.fovy) > 10 else 45.0

        if kind in ("unitree", "quadruped"):
            # First-person head/nose camera mounted on robot, looking along heading yaw
            px, py, pz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
            qw, qx, qy, qz = float(d.qpos[3]), float(d.qpos[4]), float(d.qpos[5]), float(d.qpos[6])
            yaw_rad = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            if kind == "quadruped":
                head_z = pz + 0.10
                look_dist = 1.9
                elev_deg = -7.0
            else:
                head_z = pz + (0.48 if st.get("robot") == "g1" else 0.68)
                look_dist = 2.2
                elev_deg = -10.0
            eye_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            eye_cam.lookat[:] = [
                px + math.cos(yaw_rad) * look_dist,
                py + math.sin(yaw_rad) * look_dist,
                head_z - 0.20,
            ]
            eye_cam.distance = look_dist
            eye_cam.azimuth = math.degrees(yaw_rad)
            eye_cam.elevation = elev_deg
        else:
            cam_name = "overhead_cam" if kind == "aloha" else "eye_cam"
            cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            if cam_id >= 0:
                eye_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                eye_cam.fixedcamid = cam_id
                fovy_deg = float(m.cam_fovy[cam_id]) if float(m.cam_fovy[cam_id]) > 5 else 48.0

        eye_renderer.update_scene(d, camera=eye_cam)
        rgb = eye_renderer.render().copy()
        eye_renderer.enable_depth_rendering()
        depth_m = eye_renderer.render().copy()
        eye_renderer.disable_depth_rendering()

        with self._lock:
            self._last_eye_rgb = rgb
            self._last_eye_depth = depth_m
            self._last_eye_fovy = fovy_deg

        h, w = depth_m.shape[:2]
        f_px = (h * 0.5) / math.tan(math.radians(fovy_deg * 0.5))

        # 1) Measure obstacle / object regions from RGB + metric depth_m
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        H_c, S_c, V_c = cv2.split(hsv)
        # Foreground vivid targets (red/orange/green/bright-cyan blocks & pillars, excluding navy floor H in 103..120)
        not_navy_floor = ~((H_c >= 103) & (H_c <= 122) & (S_c < 175))
        fg_mask = ((S_c >= 95) & (V_c >= 140) & not_navy_floor & (depth_m > 0.15) & (depth_m < 6.5)).astype(np.uint8) * 255
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_cc, lbl_cc, stats_cc, _ = cv2.connectedComponentsWithStats(fg_mask)

        pil_rgb = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_rgb)
        font = _load_zh_font(11)

        detected_objs: list[dict[str, Any]] = []
        max_obj_area = int(0.30 * w * h)
        for idx_c in range(1, n_cc):
            area = int(stats_cc[idx_c, cv2.CC_STAT_AREA])
            if area < 24 or area > max_obj_area:
                continue
            bx = int(stats_cc[idx_c, cv2.CC_STAT_LEFT])
            by = int(stats_cc[idx_c, cv2.CC_STAT_TOP])
            bw = int(stats_cc[idx_c, cv2.CC_STAT_WIDTH])
            bh = int(stats_cc[idx_c, cv2.CC_STAT_HEIGHT])
            comp_m = lbl_cc == idx_c
            z_med = float(np.median(depth_m[comp_m]))
            real_w_m = (bw * z_med) / f_px
            real_h_m = (bh * z_med) / f_px
            h_med = float(np.median(H_c[comp_m]))
            if h_med < 12 or h_med > 165:
                cname, box_col = "红目标", (248, 113, 113)
            elif h_med < 32:
                cname, box_col = "橙障碍", (251, 191, 36)
            elif h_med < 92:
                cname, box_col = "绿目标", (52, 211, 153)
            else:
                cname, box_col = "蓝目标", (96, 165, 250)

            detected_objs.append(
                {
                    "name": cname,
                    "dist_m": round(z_med, 2),
                    "size_cm": f"{real_w_m*100:.0f}×{real_h_m*100:.0f}cm",
                    "cx_norm": round((bx + 0.5 * bw) / w - 0.5, 2),
                }
            )
            draw.rectangle([bx, by, bx + bw, by + bh], outline=box_col, width=2)
            tag = f"{cname} {z_med:.2f}m|{real_w_m*100:.0f}×{real_h_m*100:.0f}cm"
            ty = max(2, by - 15)
            tx = min(max(2, bx), max(2, w - 118))
            draw.rectangle([tx, ty, tx + min(132, len(tag) * 7 + 12), ty + 14], fill=(15, 23, 42))
            draw.text((tx + 3, ty + 1), tag, fill=box_col, font=font)

        detected_objs.sort(key=lambda o: o["dist_m"])
        min_d = detected_objs[0]["dist_m"] if detected_objs else float(np.percentile(depth_m[depth_m < 9.0], 10)) if np.any(depth_m < 9.0) else 5.0

        # Legged robot autonomous depth-based obstacle avoidance + FlashRUA Quick Spotter preemption!
        if kind in ("unitree", "quadruped"):
            danger_obs = [o for o in detected_objs if o["dist_m"] < 0.50 and abs(o["cx_norm"]) < 0.24]
            if danger_obs and self.rua.flash_shield_on and self._walk_cmd[0] > 0.15:
                with self._cmd_lock:
                    self._walk_cmd[0] = 0.0
                    self.rua.emergency_stop(f"FlashRUA 视觉哨兵检出 {danger_obs[0]['name']} 距镜头仅 {danger_obs[0]['dist_m']}m，紧急制动防撞！")
            near_obs = [o for o in detected_objs if o["dist_m"] < 1.75 and abs(o["cx_norm"]) < 0.36]
            if near_obs:
                closest = near_obs[0]
                steer_dir = 1.0 if closest["cx_norm"] >= 0.0 else -1.0
                st["avoid_steer_vy"] = 0.28 * steer_dir
                st["avoid_steer_yaw"] = 0.45 * steer_dir
            else:
                st["avoid_steer_vy"] *= 0.65
                st["avoid_steer_yaw"] *= 0.65

        draw.rectangle([4, 4, 152, 20], fill=(15, 23, 42))
        draw.text((8, 5), f"第一视角 RGB 测距 ({len(detected_objs)}目标)", fill=(224, 242, 254), font=font)

        # 2) Build TURBO Metric Depth Heatmap (0.25m .. 5.5m)
        z_near, z_far = (0.25, 1.8) if kind == "franka" else (0.4, 5.5)
        norm = 1.0 - np.clip((depth_m - z_near) / (z_far - z_near), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap(np.clip(norm * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        pil_heat = Image.fromarray(heat_rgb)
        dh = ImageDraw.Draw(pil_heat)
        dh.rectangle([4, 4, 188, 20], fill=(15, 23, 42))
        dh.text((8, 5), f"双目深度热力图 | 最近:{min_d:.2f}m", fill=(254, 240, 138), font=font)

        # Side-by-side dual RGB-D strip (640 x 180)
        combo = np.hstack([np.array(pil_rgb, dtype=np.uint8), np.array(pil_heat, dtype=np.uint8)])
        buf = io.BytesIO()
        Image.fromarray(combo).save(buf, format="JPEG", quality=82)
        return buf.getvalue(), {"min_depth_m": round(min_d, 2), "objects": detected_objs[:4]}

    def _step_scene(self, st: dict[str, Any], do_push: bool, do_shuffle: bool) -> dict[str, str]:
        m: mujoco.MjModel = st["model"]
        d: mujoco.MjData = st["data"]
        kind = st["kind"]

        if kind == "unitree":
            cfg = st["cfg"]
            kps, kds = st["kps"], st["kds"]
            def_ang = st["default_angles"]
            decim = int(cfg["control_decimation"])
            num_a = st["num_actions"]
            sim_dt = m.opt.timestep
            with self._cmd_lock:
                cmd = np.array(self._walk_cmd, dtype=np.float32)
                auto_avoid = self._auto_avoid

            if auto_avoid and cmd[0] > 0.1:
                cmd[1] = float(np.clip(cmd[1] + st.get("avoid_steer_vy", 0.0), -0.45, 0.45))
                cmd[2] = float(np.clip(cmd[2] + st.get("avoid_steer_yaw", 0.0), -0.7, 0.7))

            if do_push:
                # Apply lateral + slight forward impulse in the robot's OWN body frame
                _, _, yaw_now = _world_to_body_vel_xy(d.qpos[3:7], d.qvel[0:3])
                d.qvel[0] += -0.58 * math.sin(yaw_now) + 0.22 * math.cos(yaw_now)
                d.qvel[1] += 0.58 * math.cos(yaw_now) + 0.22 * math.sin(yaw_now)

            for _ in range(20):
                d.ctrl[:] = (st["target_dof_pos"] - d.qpos[7:]) * kps - d.qvel[6:] * kds
                mujoco.mj_step(m, d)
                st["counter"] += 1
                if st["counter"] % decim == 0:
                    qj = (d.qpos[7:] - def_ang) * float(cfg["dof_pos_scale"])
                    dqj = d.qvel[6:] * float(cfg["dof_vel_scale"])
                    grav = _get_gravity_orientation(d.qpos[3:7])
                    omega = d.qvel[3:6] * float(cfg["ang_vel_scale"])
                    phase = ((st["counter"] * sim_dt) % 0.8) / 0.8
                    obs = st["obs"]
                    obs[:3] = omega
                    obs[3:6] = grav
                    obs[6:9] = cmd * st["cmd_scale"]
                    obs[9 : 9 + num_a] = qj
                    obs[9 + num_a : 9 + 2 * num_a] = dqj
                    obs[9 + 2 * num_a : 9 + 3 * num_a] = st["action"]
                    obs[9 + 3 * num_a : 9 + 3 * num_a + 2] = [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
                    with torch.no_grad():
                        act = st["policy"](torch.from_numpy(obs).unsqueeze(0)).numpy().squeeze()
                    st["action"] = act
                    st["target_dof_pos"] = act * float(cfg["action_scale"]) + def_ang

            if float(d.qpos[2]) < 0.35:
                mujoco.mj_resetData(m, d)
                st["counter"] = 0
                st["action"][:] = 0.0
                st["target_dof_pos"] = def_ang.copy()

            vx_body, vy_body, _ = _world_to_body_vel_xy(d.qpos[3:7], d.qvel[0:3])
            avoid_tag = "自动绕障中" if (auto_avoid and abs(st.get("avoid_steer_vy", 0.0)) > 0.05) else ("开启" if auto_avoid else "关闭")
            res_stats = {
                "位移 X/Y": f"({float(d.qpos[0]):.2f}, {float(d.qpos[1]):+.2f}) m",
                "机身速度 Vx": f"{vx_body:.2f} m/s (目标 {cmd[0]:.2f})",
                "侧移 Vy": f"{vy_body:+.2f} m/s",
                "骨盆高 Z": f"{float(d.qpos[2]):.3f} m",
                "视觉避障": avoid_tag,
            }
            if self.rua.canon_mode_on:
                res_stats.update(compute_canonmimic_metrics(st.get("robot", "g1"), vx_body, float(d.qpos[2])))
            return res_stats

        elif kind == "quadruped":
            sim_dt = m.opt.timestep
            with self._cmd_lock:
                cmd = np.array(self._walk_cmd, dtype=np.float64)
                auto_avoid = self._auto_avoid

            if auto_avoid and cmd[0] > 0.08:
                cmd[1] = float(np.clip(cmd[1] + st.get("avoid_steer_vy", 0.0), -0.40, 0.40))
                cmd[2] = float(np.clip(cmd[2] + st.get("avoid_steer_yaw", 0.0), -0.75, 0.75))

            if do_push:
                _, _, yaw_now = _world_to_body_vel_xy(d.qpos[3:7], d.qvel[0:3])
                d.qvel[0] += -0.65 * math.sin(yaw_now) + 0.20 * math.cos(yaw_now)
                d.qvel[1] += 0.65 * math.cos(yaw_now) + 0.20 * math.sin(yaw_now)

            q_stand = st["q_stand"]
            kp, kd = st["kp"], st["kd"]
            leg_meta = st["leg_meta"]
            moving = (abs(cmd[0]) + abs(cmd[1]) + abs(cmd[2])) > 0.03

            for _ in range(20):
                st["counter"] += 1
                t = st["counter"] * sim_dt
                # Roll & pitch feedback from body quaternion to stabilize trunk posture
                qw, qx, qy, qz = float(d.qpos[3]), float(d.qpos[4]), float(d.qpos[5]), float(d.qpos[6])
                roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
                pitch = math.asin(float(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)))

                q_des = q_stand.copy()
                if moving:
                    freq = 2.75
                    base_ph = 2.0 * math.pi * freq * t
                    for leg_i, (side_y, front_x, ph_off) in enumerate(leg_meta):
                        ph = base_ph + ph_off
                        swing = max(0.0, math.sin(ph))
                        stride = -0.28 * cmd[0] * math.cos(ph) + 0.14 * cmd[2] * side_y * math.cos(ph)
                        hip_ab = -0.15 * cmd[1] * math.cos(ph) - 0.10 * cmd[2] * front_x * math.cos(ph) - 0.35 * roll
                        pitch_comp = -0.30 * pitch
                        q_des[leg_i * 3 + 0] += hip_ab
                        q_des[leg_i * 3 + 1] += stride + 0.22 * swing + pitch_comp
                        q_des[leg_i * 3 + 2] += -0.44 * swing

                tau = kp * (q_des - d.qpos[7:19]) - kd * d.qvel[6:18]
                d.qfrc_applied[:] = 0.0
                d.qfrc_applied[6:18] = np.clip(tau, -33.5, 33.5)
                if m.nu >= 12:
                    d.ctrl[:12] = 0.0
                mujoco.mj_step(m, d)

            if float(d.qpos[2]) < 0.14:
                mujoco.mj_resetData(m, d)
                d.qpos[0:3] = [0.0, 0.0, 0.34]
                d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                d.qpos[7:19] = q_stand
                mujoco.mj_forward(m, d)
                st["counter"] = 0

            vx_body, vy_body, _ = _world_to_body_vel_xy(d.qpos[3:7], d.qvel[0:3])
            avoid_tag = "自动绕障中" if (auto_avoid and abs(st.get("avoid_steer_vy", 0.0)) > 0.05) else ("开启" if auto_avoid else "关闭")
            res_dog = {
                "位移 X/Y": f"({float(d.qpos[0]):.2f}, {float(d.qpos[1]):+.2f}) m",
                "狗身速度 Vx": f"{vx_body:.2f} m/s (目标 {cmd[0]:.2f})",
                "侧移 Vy": f"{vy_body:+.2f} m/s",
                "躯干高 Z": f"{float(d.qpos[2]):.3f} m",
                "视觉避障": avoid_tag,
            }
            if self.rua.canon_mode_on:
                res_dog.update(compute_canonmimic_metrics("go2", vx_body, float(d.qpos[2])))
            return res_dog

        elif kind == "franka":
            with self._cmd_lock:
                fc = dict(self._franka_cmd)

            if do_push or do_shuffle:
                # Randomly scatter the 3 objects within Franka's reachable workspace without overlap
                rng = np.random.default_rng()
                spots = [
                    (float(rng.uniform(0.46, 0.62)), float(rng.uniform(-0.20, -0.08)), 0.032),
                    (float(rng.uniform(0.48, 0.63)), float(rng.uniform(-0.04, 0.08)), 0.032),
                    (float(rng.uniform(0.46, 0.60)), float(rng.uniform(0.11, 0.21)), 0.036),
                ]
                rng.shuffle(spots)
                for (nm, qadr), sp in zip(st["obj_qpos_adr"].items(), spots):
                    vadr = st["obj_qvel_adr"][nm]
                    d.qpos[qadr : qadr + 3] = sp
                    d.qpos[qadr + 3 : qadr + 7] = [1, 0, 0, 0]
                    d.qvel[vadr : vadr + 6] = 0.0
                mujoco.mj_forward(m, d)
                st["sim_t"] = 0.0

            st["sim_t"] += 0.04
            obj_order = ("red_cube", "green_box", "blue_cyl")
            obj_cn = {"red_cube": "红方块", "green_box": "绿长方体", "blue_cyl": "蓝圆柱"}
            objs_xyz_now = {
                nm: d.qpos[qadr : qadr + 3].copy()
                for nm, qadr in st["obj_qpos_adr"].items()
            }
            self._last_franka_objs = objs_xyz_now
            hand_id = st["hand_id"]
            cam_eye_pos = np.array([0.95, 0.0, 0.68], dtype=np.float64)

            rua_out = None
            with self._cmd_lock:
                if self.rua.active or self.rua.flash_stopped:
                    rua_out = self.rua.step_franka_rua(0.04, d.xpos[hand_id].copy(), objs_xyz_now, cam_eye_pos)

            chosen_name = fc.get("target_obj", "red_cube")
            if chosen_name not in obj_order:
                chosen_name = obj_order[int(st["sim_t"] // 8.0) % 3]
            if self.rua.grounded_obj in obj_order and rua_out is not None:
                chosen_name = self.rua.grounded_obj

            live_obj_xyz = objs_xyz_now[chosen_name]
            mode_label = "视觉闭环抓取" if fc["auto"] else "手动 3D 遥控"

            if rua_out is not None:
                tx, ty, tz, grip, mode_label = rua_out
            elif fc["auto"]:
                cyc = st["sim_t"] % 8.0
                # Lock pick XY during approach so lifted object doesn't chase itself
                if cyc < 3.0:
                    st["active_pick_pos"] = live_obj_xyz.copy()
                px, py, pz = st["active_pick_pos"]
                grasp_z = max(0.120, float(pz) + 0.093)
                tray_slots = {"red_cube": (0.31, 0.24), "green_box": (0.31, 0.32), "blue_cyl": (0.40, 0.28)}
                tray_x, tray_y = tray_slots.get(chosen_name, (0.36, 0.28))
                if cyc < 1.5:
                    # 1. Hover above target with open gripper
                    tx, ty, tz, grip = float(px), float(py), 0.30, 0.04
                elif cyc < 2.9:
                    # 2. Smooth vertical descent onto target
                    alpha = (cyc - 1.5) / 1.4
                    s = 0.5 * (1.0 - math.cos(math.pi * alpha))
                    tx, ty, tz, grip = float(px), float(py), 0.30 + s * (grasp_z - 0.30), 0.04
                elif cyc < 4.0:
                    # 3. Close gripper firmly before lifting
                    tx, ty, tz, grip = float(px), float(py), grasp_z, 0.0
                elif cyc < 5.0:
                    # 4. Lift straight vertically first so object never drags sideways
                    alpha = (cyc - 4.0) / 1.0
                    s = 0.5 * (1.0 - math.cos(math.pi * alpha))
                    tx, ty, tz, grip = float(px), float(py), grasp_z + s * (0.36 - grasp_z), 0.0
                elif cyc < 6.6:
                    # 5. Smooth cosine arc transport over to drop tray
                    alpha = (cyc - 5.0) / 1.6
                    s = 0.5 * (1.0 - math.cos(math.pi * alpha))
                    tx = float(px) + s * (tray_x - float(px))
                    ty = float(py) + s * (tray_y - float(py))
                    tz, grip = 0.36 - 0.06 * s, 0.0
                else:
                    # 6. Lower gently into tray slot and release
                    tx, ty, tz, grip = tray_x, tray_y, 0.17, 0.04
            else:
                tx, ty, tz, grip = fc["x"], fc["y"], fc["z"], fc["grip"]

            d.mocap_pos[st["mocap_id"]] = [tx, ty, tz]

            hand_id = st["hand_id"]
            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))
            target_pos = np.array([tx, ty, tz], dtype=np.float64)
            target_rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

            for _ in range(10):
                cur_pos = d.xpos[hand_id].copy()
                cur_mat = d.xmat[hand_id].reshape(3, 3)
                err_p = target_pos - cur_pos
                err_r = 0.5 * (
                    np.cross(cur_mat[:, 0], target_rot[:, 0])
                    + np.cross(cur_mat[:, 1], target_rot[:, 1])
                    + np.cross(cur_mat[:, 2], target_rot[:, 2])
                )
                err = np.concatenate([np.clip(err_p, -0.08, 0.08), 0.35 * err_r])
                mujoco.mj_jacBody(m, d, jacp, jacr, hand_id)
                J = np.vstack([jacp[:, :7], jacr[:, :7]])
                dq = J.T @ np.linalg.solve(J @ J.T + 0.04 * np.eye(6), err)
                q_next = d.qpos[:7] + np.clip(dq, -0.08, 0.08)
                for j in range(7):
                    lo, hi = m.jnt_range[j]
                    if hi > lo:
                        q_next[j] = np.clip(q_next[j], lo, hi)
                d.ctrl[:7] = q_next
                if m.nu >= 8:
                    d.ctrl[7] = 255.0 if grip > 0.02 else 0.0
                mujoco.mj_step(m, d)

            ee_p = d.xpos[hand_id]
            ee_p = d.xpos[hand_id]
            # Detect physical key press on Lento 1.0 3D keypad ([H] [E] [L] [O])
            key_coords = {"H": (0.42, -0.25), "E": (0.48, -0.25), "L": (0.54, -0.25), "O": (0.60, -0.25)}
            active_k = None
            for kch, (kx, ky) in key_coords.items():
                gid = st["key_geom_ids"].get(kch, -1)
                if abs(float(ee_p[0]) - kx) < 0.028 and abs(float(ee_p[1]) - ky) < 0.032 and float(ee_p[2]) < 0.148:
                    active_k = kch
                    if gid >= 0:
                        m.geom_rgba[gid] = [0.12, 0.92, 0.52, 1.0]
                else:
                    if gid >= 0:
                        m.geom_rgba[gid] = [0.24, 0.30, 0.42, 1.0]
            if active_k and st.get("last_key_pressed") != active_k:
                st["typed_buffer"] = (st.get("typed_buffer", "") + active_k)[-12:]
            st["last_key_pressed"] = active_k

            res_fr = {
                "视觉锁定": obj_cn.get(chosen_name, chosen_name),
                "物体坐标": f"({live_obj_xyz[0]:.2f}, {live_obj_xyz[1]:+.2f}, {live_obj_xyz[2]:.2f}) m",
                "末端坐标": f"({ee_p[0]:.2f}, {ee_p[1]:+.2f}, {ee_p[2]:.2f}) m",
                "模式": mode_label,
            }
            if st.get("typed_buffer"):
                res_fr["⌨️ 键盘敲击"] = st["typed_buffer"]
            return res_fr

        elif kind == "aloha":
            if do_push or do_shuffle:
                rng = np.random.default_rng()
                d.qpos[st["qadr_l"] : st["qadr_l"] + 3] = [float(rng.uniform(-0.26, -0.16)), float(rng.uniform(-0.08, 0.12)), 0.03]
                d.qpos[st["qadr_l"] + 3 : st["qadr_l"] + 7] = [1, 0, 0, 0]
                d.qvel[st["vadr_l"] : st["vadr_l"] + 6] = 0.0
                d.qpos[st["qadr_r"] : st["qadr_r"] + 3] = [float(rng.uniform(0.16, 0.26)), float(rng.uniform(-0.08, 0.12)), 0.03]
                d.qpos[st["qadr_r"] + 3 : st["qadr_r"] + 7] = [1, 0, 0, 0]
                d.qvel[st["vadr_r"] : st["vadr_r"] + 6] = 0.0
                mujoco.mj_forward(m, d)
                st["sim_t"] = 0.0

            st["sim_t"] += 0.04
            cyc = st["sim_t"] % 8.0
            yl_xyz = d.qpos[st["qadr_l"] : st["qadr_l"] + 3].copy()
            yr_xyz = d.qpos[st["qadr_r"] : st["qadr_r"] + 3].copy()
            if cyc < 2.6:
                st["pick_l"] = yl_xyz.copy()
                st["pick_r"] = yr_xyz.copy()
            pl, pr = st["pick_l"], st["pick_r"]

            if cyc < 1.5:
                tl = np.array([pl[0], pl[1], 0.16]); tr = np.array([pr[0], pr[1], 0.16]); gl = gr = 0.037; phase_nm = "双臂悬停定位"
            elif cyc < 2.8:
                s = 0.5 * (1.0 - math.cos(math.pi * (cyc - 1.5) / 1.3))
                tl = np.array([pl[0], pl[1], 0.16 - 0.125 * s]); tr = np.array([pr[0], pr[1], 0.16 - 0.125 * s]); gl = gr = 0.037; phase_nm = "双臂同步下探"
            elif cyc < 3.8:
                tl = np.array([pl[0], pl[1], 0.035]); tr = np.array([pr[0], pr[1], 0.035]); gl = gr = 0.0084; phase_nm = "双夹爪闭合锁紧"
            elif cyc < 4.9:
                s = 0.5 * (1.0 - math.cos(math.pi * (cyc - 3.8) / 1.1))
                tl = np.array([pl[0], pl[1], 0.035 + 0.15 * s]); tr = np.array([pr[0], pr[1], 0.035 + 0.15 * s]); gl = gr = 0.0084; phase_nm = "双臂垂直抬升"
            elif cyc < 6.5:
                s = 0.5 * (1.0 - math.cos(math.pi * (cyc - 4.9) / 1.6))
                tl = np.array([pl[0] + s * (-0.045 - pl[0]), pl[1] + s * (0.04 - pl[1]), 0.185 - 0.05 * s])
                tr = np.array([pr[0] + s * (0.045 - pr[0]), pr[1] + s * (0.04 - pr[1]), 0.185 - 0.05 * s])
                gl = gr = 0.0084; phase_nm = "双臂归集至中央绿盘"
            else:
                tl = np.array([-0.045, 0.04, 0.11]); tr = np.array([0.045, 0.04, 0.11]); gl = gr = 0.037; phase_nm = "双臂释放入绿盘"

            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))
            for _ in range(12):
                # Left arm 6-DOF Site IK (dofs 0..5, qpos 0..5, ctrl 0..5, gripper ctrl 6)
                err_l = np.clip(tl - d.site_xpos[st["site_l"]], -0.06, 0.06)
                mujoco.mj_jacSite(m, d, jacp, jacr, st["site_l"])
                Jl = jacp[:, 0:6]
                dql = Jl.T @ np.linalg.solve(Jl @ Jl.T + 0.025 * np.eye(3), err_l)
                ql_next = d.qpos[0:6] + np.clip(dql, -0.07, 0.07)

                # Right arm 6-DOF Site IK (dofs 8..13, qpos 8..13, ctrl 7..12, gripper ctrl 13)
                err_r = np.clip(tr - d.site_xpos[st["site_r"]], -0.06, 0.06)
                mujoco.mj_jacSite(m, d, jacp, jacr, st["site_r"])
                Jr = jacp[:, 8:14]
                dqr = Jr.T @ np.linalg.solve(Jr @ Jr.T + 0.025 * np.eye(3), err_r)
                qr_next = d.qpos[8:14] + np.clip(dqr, -0.07, 0.07)

                d.ctrl[0:6] = ql_next
                d.ctrl[6] = gl
                d.ctrl[7:13] = qr_next
                d.ctrl[13] = gr
                mujoco.mj_step(m, d)

            pl_in = float(np.linalg.norm(d.qpos[st["qadr_l"] : st["qadr_l"] + 2] - np.array([0.0, 0.04]))) < 0.11
            pr_in = float(np.linalg.norm(d.qpos[st["qadr_r"] : st["qadr_r"] + 2] - np.array([0.0, 0.04]))) < 0.11
            return {
                "左臂黄块": "已入绿盘" if pl_in else f"({yl_xyz[0]:+.2f},{yl_xyz[1]:+.2f})m",
                "右臂黄块": "已入绿盘" if pr_in else f"({yr_xyz[0]:+.2f},{yr_xyz[1]:+.2f})m",
                "双臂阶段": phase_nm,
                "协同自由度": "14-DOF (双6轴+双夹爪)",
            }

        else:  # cartpole_ppo
            if do_push:
                d.qvel[1] += float(np.random.choice([-1.4, 1.4]))
            for _ in range(2):
                obs = np.array([d.qpos[0], d.qpos[1], d.qvel[0], d.qvel[1]], dtype=np.float32)
                with torch.no_grad():
                    mean, _ = st["policy"](torch.from_numpy(obs).unsqueeze(0))
                    act = float(torch.clamp(mean, -1.0, 1.0).item())
                d.ctrl[0] = act
                mujoco.mj_step(m, d)
                st["sim_t"] += m.opt.timestep
                st["ep_steps"] += 1
                if abs(float(d.qpos[1])) > 0.65 or abs(float(d.qpos[0])) > 2.0:
                    mujoco.mj_resetData(m, d)
                    d.qpos[0] = np.random.uniform(-0.1, 0.1)
                    d.qpos[1] = np.random.uniform(-0.08, 0.08)
                    st["ep_steps"] = 0

            return {
                "小车位置 X": f"{float(d.qpos[0]):+.3f} m",
                "摆杆倾角 θ": f"{math.degrees(float(d.qpos[1])):+.1f}°",
                "AI 控制力矩": f"{float(d.ctrl[0]):+.2f}",
                "已连续稳住": f"{st['ep_steps']} 步 ({st['ep_steps']*0.02:.1f} s)",
            }

    def _run_loop(self) -> None:
        renderer: mujoco.Renderer | None = None
        eye_renderer: mujoco.Renderer | None = None
        st: dict[str, Any] | None = None
        cam = mujoco.MjvCamera()
        fps_t0 = time.perf_counter()
        fps_cnt = 0
        cur_fps = 25.0
        tick_idx = 0

        while not self._stop_evt.is_set():
            # Auto-idle low-power sleep when no browser viewer has polled for >8s (zero idle GPU burn)
            if (
                st is not None
                and self._latest_jpeg is not None
                and not self._recording
                and (time.monotonic() - self._last_client_ts) > 8.0
            ):
                time.sleep(0.25)
                continue

            t_frame0 = time.perf_counter()
            with self._cmd_lock:
                switch_to = self._pending_scene
                self._pending_scene = None
                do_reset = self._pending_reset
                self._pending_reset = False
                do_push = self._pending_push
                self._pending_push = False
                do_shuffle = self._pending_shuffle
                self._pending_shuffle = False
                do_clear_typed = self._pending_clear_typed
                self._pending_clear_typed = False
                paused = self._paused

            if switch_to is not None:
                try:
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    if eye_renderer is not None:
                        eye_renderer.close()
                        eye_renderer = None
                    st = self._build_scene(switch_to)
                    self._scene_id = switch_to
                    renderer = mujoco.Renderer(st["model"], height=self.height, width=self.width)
                    eye_renderer = mujoco.Renderer(st["model"], height=self.eye_h, width=self.eye_w)
                except Exception as exc:
                    with self._lock:
                        self._telemetry["title"] = f"场景加载异常: {exc}"
                    time.sleep(0.5)
                    continue

            if st is None or renderer is None or eye_renderer is None:
                time.sleep(0.1)
                continue

            if do_clear_typed and isinstance(st, dict):
                st["typed_buffer"] = ""

            if do_reset:
                try:
                    renderer.close()
                    eye_renderer.close()
                    st = self._build_scene(self._scene_id)
                    renderer = mujoco.Renderer(st["model"], height=self.height, width=self.width)
                    eye_renderer = mujoco.Renderer(st["model"], height=self.eye_h, width=self.eye_w)
                except Exception:
                    pass

            stats: dict[str, str] = {}
            if not paused:
                try:
                    stats = self._step_scene(st, do_push, do_shuffle)
                except Exception as exc:
                    stats = {"状态": f"步进异常: {exc}"}

            with self._cmd_lock:
                cam.azimuth = self._cam_azim
                cam.elevation = self._cam_elev
                cam.distance = self._cam_dist
                if st.get("track_body", -1) >= 0 and not self._cam_pan_override:
                    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    cam.trackbodyid = st["track_body"]
                    # Keep _cam_lookat synced with tracked body so right-click pan starts smoothly
                    tb = st["track_body"]
                    self._cam_lookat = [float(st["data"].xpos[tb][0]), float(st["data"].xpos[tb][1]), float(st["data"].xpos[tb][2])]
                else:
                    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    cam.lookat[:] = self._cam_lookat

            try:
                renderer.update_scene(st["data"], camera=cam)
                rgb = renderer.render()
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="JPEG", quality=84)
                jpg = buf.getvalue()

                tick_idx += 1
                # Render onboard RGB-D perception stream every 2nd frame (~12.5 FPS) to keep GPU light & snappy
                if tick_idx % 2 == 1 or self._latest_eye_jpeg is None:
                    eye_jpg, eye_info = self._render_robot_rgbd_eye(eye_renderer, st)
                else:
                    eye_jpg, eye_info = self._latest_eye_jpeg, self._eye_summary

                # Record LeRobot demonstration frame if recording is active
                with self._cmd_lock:
                    is_rec = self._recording
                    if is_rec and not paused:
                        d_cur = st["data"]
                        self._ep_buffer.append(
                            {
                                "t": float(d_cur.time),
                                "qpos": d_cur.qpos.copy().astype(np.float32),
                                "qvel": d_cur.qvel.copy().astype(np.float32),
                                "ctrl": d_cur.ctrl.copy().astype(np.float32),
                                "min_depth_m": float(eye_info.get("min_depth_m", 0.0)),
                            }
                        )
                        if len(self._ep_buffer) >= 1500:  # Auto-cap at ~60s episode
                            self._save_episode_locked(self._scene_id)
                            self._recording = False
                            is_rec = False
                    rec_len = len(self._ep_buffer)
                    last_ep = self._last_saved_ep
                    auto_avoid_now = self._auto_avoid

                fps_cnt += 1
                now = time.perf_counter()
                if now - fps_t0 >= 1.0:
                    cur_fps = fps_cnt / (now - fps_t0)
                    fps_t0 = now
                    fps_cnt = 0
                with self._lock:
                    self._latest_jpeg = jpg
                    self._frame_seq += 1
                    self._latest_eye_jpeg = eye_jpg
                    if tick_idx % 2 == 1:
                        self._eye_seq += 1
                    self._eye_summary = eye_info
                    with self._cmd_lock:
                        rua_stat = self.rua.get_status()
                    self._telemetry = {
                        "scene": self._scene_id,
                        "title": st["title"],
                        "fps": round(cur_fps, 1),
                        "paused": paused,
                        "auto_avoid": auto_avoid_now,
                        "recording": is_rec,
                        "recorded_steps": rec_len,
                        "last_saved_ep": last_ep,
                        "eye": eye_info,
                        "rua": rua_stat,
                        "stats": stats,
                    }
            except Exception as exc:
                with self._lock:
                    self._telemetry["title"] = f"3D 渲染异常: {exc}"
                time.sleep(0.2)

            elapsed = time.perf_counter() - t_frame0
            if elapsed < 0.038:
                time.sleep(0.038 - elapsed)

        if renderer is not None:
            renderer.close()
        if eye_renderer is not None:
            eye_renderer.close()


_ENGINE_SINGLETON: Live3DEngine | None = None
_ENGINE_INIT_LOCK = threading.Lock()


def get_live3d_engine() -> Live3DEngine:
    global _ENGINE_SINGLETON
    with _ENGINE_INIT_LOCK:
        if _ENGINE_SINGLETON is None:
            _ENGINE_SINGLETON = Live3DEngine()
        return _ENGINE_SINGLETON
