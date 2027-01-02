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

from bio_jepa_brain import (
    BioRoboticsCoordinator,
    FAULT_CATALOG,
    HAND_ACTUATOR_SUFFIXES,
    HARDWARE_ALGORITHM_STACK,
    SYNERGY_PRESETS,
    min_jerk_alpha,
    step_trap_alpha,
)
from bio_robot_spec import (
    CROSS_STAR_ORDER,
    SCREW_AND_PART_SPECS,
    build_bio_jepa_rover_model,
    build_exploded_joint_and_finger_model,
)
from rgb_to_3d_engine import (
    build_3d_from_orthographic_3views,
    build_3d_from_single_rgb,
    compute_monocular_motion_parallax,
    compute_true_stereo_rgb_sgbm,
    make_preset_rgb_image,
)
from rua_agent import RUABrain, compute_canonmimic_metrics, export_rgbd_pointcloud_ply
from universal_robot_anatomy import RobotAnatomyRuntime, inject_internal_anatomy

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

    VALID_SCENES = ("bio_rover", "bio_exploded_cad", "g1", "h1", "h1_2", "go2", "franka", "aloha", "cartpole_ppo")

    def __init__(self, width: int = 896, height: int = 504):
        self.width = width
        self.height = height
        self.eye_w = 320
        self.eye_h = 180
        self._lock = threading.Lock()
        self._cmd_lock = threading.Lock()

        self._scene_id = "bio_rover"
        self._pending_scene: str | None = "bio_rover"
        self._paused = False
        self._pending_reset = False
        self._pending_push = False
        self._pending_shuffle = False
        self._pending_clear_typed = False

        # Camera state
        self._cam_azim = 136.0
        self._cam_elev = -21.0
        self._cam_dist = 1.50
        self._cam_lookat = [0.42, 0.0, 0.58]
        self._cam_pan_override = False
        self._last_client_ts = time.monotonic()

        # Bio-JEPA Cerebellum & 5-Dimension Co-Design Coordinator
        self.bio = BioRoboticsCoordinator()
        self._rover_pose = [0.0, 0.0, 0.0, 0.08, -0.06, 0.42]  # x, y, yaw, spine_lift, head_pan, head_tilt
        self._custom_obj_boxes: list[dict[str, Any]] | None = None
        self._custom_obj_half_z: float = 0.024
        self._custom_obj_grasp_xy: list[float] = [0.0, 0.0]
        self._custom_obj_label: str = ""
        self._vision_req: dict[str, Any] | None = None
        self._vision_res: dict[str, Any] | None = None
        self._vision_evt = threading.Event()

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
        self._active_anatomy: RobotAnatomyRuntime | None = None
        self._pending_anatomy_cmds: list[dict[str, Any]] = []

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

    def get_anatomy_catalog(self) -> dict[str, Any]:
        self._last_client_ts = time.monotonic()
        with self._lock:
            anat = self._active_anatomy
            if anat is None:
                return {"scene_id": self._scene_id, "total_parts": 0, "parts": []}
            return anat.get_catalog_payload()

    def apply_anatomy_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        self._last_client_ts = time.monotonic()
        if "scene" in cmd and str(cmd["scene"]) in self.VALID_SCENES:
            with self._cmd_lock:
                if str(cmd["scene"]) != self._scene_id:
                    self._pending_scene = str(cmd["scene"])
        with self._cmd_lock:
            self._pending_anatomy_cmds.append(dict(cmd))
        # Give _run_loop up to ~90ms to apply & return fresh catalog
        time.sleep(0.085)
        return self.get_anatomy_catalog()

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

    def request_rgb_3d_vision_op(self, op_name: str) -> dict[str, Any]:
        """Thread-safely execute pure-RGB Stereo SGBM or Monocular Motion Parallax inside the OpenGL thread."""
        self._last_client_ts = time.monotonic()
        with self._cmd_lock:
            if self._scene_id != "bio_rover":
                self._pending_scene = "bio_rover"
            self._vision_evt.clear()
            self._vision_res = None
            self._vision_req = {"op": op_name}
        self._vision_evt.wait(timeout=3.5)
        with self._cmd_lock:
            res = self._vision_res
            self._vision_res = None
        if not res:
            return {"ok": False, "message": "OpenGL 渲染线程繁忙，请重试"}
        return res

    def spawn_custom_3d_from_rgb(
        self,
        img_rgb: np.ndarray,
        label: str = "三色图生成实体",
        target_span_m: float = 0.046,
    ) -> dict[str, Any]:
        self._last_client_ts = time.monotonic()
        res = build_3d_from_single_rgb(img_rgb, target_span_m=target_span_m)
        with self._cmd_lock:
            self._custom_obj_boxes = res["mj_boxes"]
            self._custom_obj_half_z = float(res["half_z_m"])
            self._custom_obj_grasp_xy = list(res.get("grasp_offset_xy", [0.0, 0.0]))
            self._custom_obj_label = label
            self.bio.auto_task = "cube_manip"
            self._pending_scene = "bio_rover"
        return res

    def spawn_custom_3d_from_3views(
        self,
        front_rgb: np.ndarray,
        top_rgb: np.ndarray,
        side_rgb: np.ndarray,
        label: str = "三视图体素零件",
        target_span_m: float = 0.046,
    ) -> dict[str, Any]:
        self._last_client_ts = time.monotonic()
        res = build_3d_from_orthographic_3views(front_rgb, top_rgb, side_rgb, target_span_m=target_span_m)
        with self._cmd_lock:
            self._custom_obj_boxes = res["mj_boxes"]
            self._custom_obj_half_z = float(res["half_z_m"])
            self._custom_obj_grasp_xy = list(res.get("grasp_offset_xy", [0.0, 0.0]))
            self._custom_obj_label = label
            self.bio.auto_task = "cube_manip"
            self._pending_scene = "bio_rover"
        return res

    def clear_custom_3d_object(self) -> dict[str, Any]:
        with self._cmd_lock:
            self._custom_obj_boxes = None
            self._custom_obj_label = ""
            self._pending_scene = "bio_rover"
        return {"ok": True, "message": "已恢复默认红黄魔方操作台"}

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
                self._cam_dist = float(np.clip(self._cam_dist * factor, 0.24, 8.5))
            if "bio_cmd" in payload:
                bc = payload["bio_cmd"]
                with self.bio.lock:
                    if "explode_ratio" in bc:
                        self.bio.explode_ratio = float(np.clip(bc["explode_ratio"], 0.0, 1.0))
                    if "active_part_id" in bc:
                        self.bio.active_part_id = str(bc["active_part_id"])
                    if bc.get("run_cross_star"):
                        self.bio.cross_star_animating = True
                        self.bio.cross_star_step = 0
                        if self._scene_id != "bio_exploded_cad":
                            self._pending_scene = "bio_exploded_cad"
                    if "synergy_id" in bc and str(bc["synergy_id"]) in SYNERGY_PRESETS:
                        self.bio.synergy_id = str(bc["synergy_id"])
                        self.bio.use_custom_sliders = False
                    if "traj_profile" in bc:
                        self.bio.traj_profile = str(bc["traj_profile"])
                    if "tendon_coupling" in bc:
                        self.bio.tendon_coupling = float(np.clip(bc["tendon_coupling"], 0.35, 1.10))
                    if "custom_fingers" in bc and isinstance(bc["custom_fingers"], dict):
                        for fk, fv in bc["custom_fingers"].items():
                            if fk in self.bio.custom_fingers:
                                self.bio.custom_fingers[fk] = float(np.clip(fv, 0.0, 1.0))
                        self.bio.use_custom_sliders = True
                    if "auto_task" in bc:
                        self.bio.auto_task = str(bc["auto_task"])
                    if "active_camera" in bc:
                        self.bio.active_camera = str(bc["active_camera"])
                    if "fault" in bc and isinstance(bc["fault"], dict):
                        for fk, fv in bc["fault"].items():
                            if fk in self.bio.faults:
                                self.bio.faults[fk] = bool(fv)
                                if bool(fv):
                                    # Turn off corresponding fix initially so user clearly sees the fault symptom!
                                    self.bio.fixes[fk] = False
                    if "fix" in bc and isinstance(bc["fix"], dict):
                        for fk, fv in bc["fix"].items():
                            if fk in self.bio.fixes:
                                self.bio.fixes[fk] = bool(fv)
                    if bc.get("clear_all_faults"):
                        for fk in self.bio.faults:
                            self.bio.faults[fk] = False
                        self.bio.fixes["low_friction_slip"] = True
                        self.bio.fixes["visual_occlusion"] = True
                if "rover_pose" in bc and isinstance(bc["rover_pose"], dict):
                    rp = bc["rover_pose"]
                    keys = ("x", "y", "yaw", "spine", "head_pan", "head_tilt")
                    bounds = ((-0.45, 0.22), (-0.35, 0.35), (-0.6, 0.6), (-0.05, 0.22), (-1.2, 1.2), (-0.25, 0.95))
                    for idx_k, (kn, (lo, hi)) in enumerate(zip(keys, bounds)):
                        if kn in rp:
                            self._rover_pose[idx_k] = float(np.clip(rp[kn], lo, hi))
                if "camera_preset" in bc:
                    cp = str(bc["camera_preset"])
                    self._cam_pan_override = True
                    if cp == "rover_overview":
                        self._cam_azim, self._cam_elev, self._cam_dist = 136.0, -21.0, 1.50
                        self._cam_lookat = [0.42, 0.0, 0.58]
                    elif cp == "hand_closeup":
                        self._cam_azim, self._cam_elev, self._cam_dist = 46.0, -17.0, 0.40
                        self._cam_lookat = [0.60, 0.01, 0.73]
                    elif cp == "wrist_flange":
                        self._cam_azim, self._cam_elev, self._cam_dist = 148.0, -18.0, 0.32
                        self._cam_lookat = [0.50, -0.02, 0.74]
                    elif cp == "exploded_joint":
                        self._cam_azim, self._cam_elev, self._cam_dist = 116.0, -18.0, 0.88
                        self._cam_lookat = [-0.02, 0.0, 0.34]
                    elif cp == "exploded_finger":
                        self._cam_azim, self._cam_elev, self._cam_dist = 125.0, -16.0, 0.54
                        self._cam_lookat = [0.58, 0.04, 0.32]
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
        if scene_id == "bio_rover":
            self._cam_azim, self._cam_elev, self._cam_dist = 136.0, -21.0, 1.50
            self._cam_lookat = [0.42, 0.0, 0.58]
        elif scene_id == "bio_exploded_cad":
            self._cam_azim, self._cam_elev, self._cam_dist = 115.0, -18.0, 1.05
            self._cam_lookat = [0.18, 0.0, 0.32]
        elif scene_id == "g1":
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
            sp = mujoco.MjSpec.from_string(aug_xml)
            anat_bps = inject_internal_anatomy(sp, robot)
            m = sp.compile()
        finally:
            os.chdir(prev_cwd)

        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        m.opt.timestep = float(cfg["simulation_dt"])
        d = mujoco.MjData(m)
        policy = torch.jit.load(io.BytesIO(policy_full.read_bytes()), map_location="cpu").eval()

        titles = {
            "g1": "宇树 G1 人形机器人（真 3D 步态 + 内部 QDD 关节解剖拆装）",
            "h1": "宇树 H1 全尺寸人形（真 3D 步态 + 内部 QDD 关节解剖拆装）",
            "h1_2": "宇树 H1-2 新一代人形（真 3D 步态 + 全身电机与灵巧手解剖拆装）",
        }
        num_actions = int(cfg["num_actions"])
        default_angles = np.array(cfg["default_angles"], dtype=np.float32)
        if d.qpos.shape[0] >= 7 + num_actions:
            d.qpos[7 : 7 + num_actions] = default_angles
        mujoco.mj_forward(m, d)
        anatomy = RobotAnatomyRuntime(robot, m, anat_bps)
        return {
            "kind": "unitree",
            "robot": robot,
            "title": titles.get(robot, f"宇树 {robot.upper()} 人形机器人"),
            "model": m,
            "data": d,
            "anatomy": anatomy,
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
            sp = mujoco.MjSpec.from_file(wrapper_xml.name)
            anat_bps = inject_internal_anatomy(sp, "franka")
            m = sp.compile()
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
        anatomy = RobotAnatomyRuntime("franka", m, anat_bps)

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
            "title": "Franka 7轴力控机械臂（内部谐波+关节扭矩传感器解剖拆装 & Lento敲键抓取）",
            "model": m,
            "data": d,
            "anatomy": anatomy,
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
        sp = mujoco.MjSpec.from_string(CARTPOLE_LIVE_XML)
        anat_bps = inject_internal_anatomy(sp, "cartpole_ppo")
        m = sp.compile()
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        d = mujoco.MjData(m)
        d.qpos[0] = 0.05
        d.qpos[1] = 0.08
        mujoco.mj_forward(m, d)
        anatomy = RobotAnatomyRuntime("cartpole_ppo", m, anat_bps)

        ac = _CartPoleActorCritic()
        ckpt = OUTPUTS_DIR / "ppo_mujoco_policy.pt"
        loaded = False
        if ckpt.exists():
            ac.load_state_dict(torch.load(io.BytesIO(ckpt.read_bytes()), map_location="cpu"))
            loaded = True
        ac.eval()
        return {
            "kind": "cartpole",
            "title": f"PPO 强化学习 3D 倒立摆（导轨滑车内部伺服/编码器解剖拆装 · {'已加载 249.9/250 权重' if loaded else '未加载权重'}）",
            "model": m,
            "data": d,
            "anatomy": anatomy,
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
            sp = mujoco.MjSpec.from_string(raw_xml)
            anat_bps = inject_internal_anatomy(sp, "go2")
            m = sp.compile()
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
        anatomy = RobotAnatomyRuntime("go2", m, anat_bps)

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
            "anatomy": anatomy,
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
            sp = mujoco.MjSpec.from_file(tmp_scene.name)
            anat_bps = inject_internal_anatomy(sp, "aloha")
            m = sp.compile()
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
        anatomy = RobotAnatomyRuntime("aloha", m, anat_bps)

        site_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left/gripper")
        site_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right/gripper")
        yl_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_l")
        yr_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_r")
        return {
            "kind": "aloha",
            "title": "ALOHA 14-DOF 双臂协同工作站（Dynamixel 四级齿轮内部解剖拆装 + RUA-R1 双臂归集）",
            "model": m,
            "data": d,
            "anatomy": anatomy,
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

    def _load_bio_jepa_rover(self) -> dict[str, Any]:
        with self._cmd_lock:
            c_boxes = list(self._custom_obj_boxes) if self._custom_obj_boxes else None
            c_half_z = float(self._custom_obj_half_z)
            c_label = str(self._custom_obj_label)
        m, anat_bps = build_bio_jepa_rover_model(custom_obj_boxes=c_boxes, custom_obj_half_z=c_half_z, inject_anatomy=True)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        d = mujoco.MjData(m)

        arm_jnames = [
            "arm_shoulder_pan_joint",
            "arm_shoulder_lift_joint",
            "arm_elbow_joint",
            "arm_wrist_1_joint",
            "arm_wrist_2_joint",
            "arm_wrist_3_joint",
        ]
        arm_anames = [
            "arm_shoulder_pan",
            "arm_shoulder_lift",
            "arm_elbow",
            "arm_wrist_1",
            "arm_wrist_2",
            "arm_wrist_3",
        ]
        arm_home = [-0.247, -1.04, 2.542, -1.575, 1.335, -0.118]
        d.joint("spine_lift").qpos = self._rover_pose[3]
        d.joint("head_pan").qpos = self._rover_pose[4]
        d.joint("head_tilt").qpos = self._rover_pose[5]
        for jn, an, val in zip(arm_jnames, arm_anames, arm_home):
            d.joint(jn).qpos = val
            d.actuator(an).ctrl = val
        d.actuator("act_spine_lift").ctrl = self._rover_pose[3]
        d.actuator("act_head_pan").ctrl = self._rover_pose[4]
        d.actuator("act_head_tilt").ctrl = self._rover_pose[5]

        hand_act_ids = [m.actuator(f"arm_sh_rh_A_{suf}").id for suf in HAND_ACTUATOR_SUFFIXES]
        init_hand = SYNERGY_PRESETS["rest"]["ctrl"]
        for aid, hval in zip(hand_act_ids, init_hand):
            d.ctrl[aid] = hval

        mujoco.mj_forward(m, d)
        anatomy = RobotAnatomyRuntime("bio_rover", m, anat_bps)
        return {
            "kind": "bio_rover",
            "title": "自研仿生轮臂五指机器人 Bio-JEPA-Rover v1（全机内部电机/丝杠/肌腱绞盘逐件拆装 + 18M Bio-JEPA）",
            "model": m,
            "data": d,
            "anatomy": anatomy,
            "arm_dof_idx": [int(m.joint(jn).dofadr[0]) for jn in arm_jnames],
            "arm_q_idx": [int(m.joint(jn).qposadr[0]) for jn in arm_jnames],
            "arm_act_ids": [int(m.actuator(an).id) for an in arm_anames],
            "hand_act_ids": hand_act_ids,
            "grasp_site_id": int(m.site("arm_sh_grasp_site").id),
            "palm_bid": int(m.body("arm_sh_rh_palm").id),
            "pad_gids": [int(m.geom(f"arm_sh_pad_{fn}").id) for fn in ("thumb", "index", "middle", "ring", "little")],
            "touch_sids": [int(m.sensor(f"sens_touch_{fn}").adr[0]) for fn in ("thumb", "index", "middle", "ring", "little")],
            "tendon_sids": [int(m.sensor(f"sens_tendon_{tc}").adr[0]) for tc in ("FFJ0", "MFJ0", "RFJ0", "LFJ0")],
            "has_custom_obj": bool(c_boxes),
            "custom_half_z": c_half_z,
            "custom_grasp_xy": list(self._custom_obj_grasp_xy),
            "custom_label": c_label,
            "sim_t": 0.0,
            "prev_vel": 0.0,
            "prev_acc": 0.0,
            "slip_boost": 0.0,
            "track_body": -1,
        }

    def _load_exploded_cad(self) -> dict[str, Any]:
        m = build_exploded_joint_and_finger_model()
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        anatomy = RobotAnatomyRuntime("bio_exploded_cad", m, {})
        return {
            "kind": "bio_exploded_cad",
            "title": "螺丝级谐波关节模组 + 三指节仿生肌腱手指 3D 爆炸装配台（8×M3×12 对角十字工序 & Dyneema 滑轮走线）",
            "model": m,
            "data": d,
            "anatomy": anatomy,
            "anim_t": 0.0,
            "track_body": -1,
        }

    def _build_scene(self, scene_id: str) -> dict[str, Any]:
        self._reset_camera_defaults(scene_id)
        if scene_id == "bio_rover":
            return self._load_bio_jepa_rover()
        if scene_id == "bio_exploded_cad":
            return self._load_exploded_cad()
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

        pure_rgb_sgbm_mode = kind == "bio_rover" and self.bio.active_camera == "pure_rgb_sgbm"
        if pure_rgb_sgbm_mode:
            cid_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "eye_cam_left")
            cid_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "eye_cam_right")
            fovy_deg = float(m.cam_fovy[cid_l]) if cid_l >= 0 else 52.0
            eye_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            eye_cam.fixedcamid = cid_l
            eye_renderer.update_scene(d, camera=eye_cam)
            rgb = eye_renderer.render().copy()
            eye_cam.fixedcamid = cid_r
            eye_renderer.update_scene(d, camera=eye_cam)
            rgb_r = eye_renderer.render().copy()

            # Compute metric depth 100% from Left & Right RGB three-color disparity (ZERO simulator depth buffer!)
            h_s, w_s = rgb.shape[:2]
            f_px_s = (h_s * 0.5) / math.tan(math.radians(fovy_deg * 0.5))
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
            gl = clahe.apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            gr = clahe.apply(cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY))
            sgbm = cv2.StereoSGBM_create(
                minDisparity=1, numDisparities=64, blockSize=5, P1=200, P2=800,
                disp12MaxDiff=2, uniquenessRatio=8, speckleWindowSize=40, speckleRange=2,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )
            disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
            valid_d = (disp > 1.2) & (np.arange(w_s)[None, :] >= 64)
            depth_m = np.full((h_s, w_s), 5.0, dtype=np.float32)
            depth_m[valid_d] = np.clip((f_px_s * 0.096) / disp[valid_d], 0.22, 4.5)
        else:
            if kind in ("unitree", "quadruped"):
                px, py, pz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
                qw, qx, qy, qz = float(d.qpos[3]), float(d.qpos[4]), float(d.qpos[5]), float(d.qpos[6])
                yaw_rad = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                if kind == "quadruped":
                    head_z, look_dist, elev_deg = pz + 0.10, 1.9, -7.0
                else:
                    head_z = pz + (0.48 if st.get("robot") == "g1" else 0.68)
                    look_dist, elev_deg = 2.2, -10.0
                eye_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                eye_cam.lookat[:] = [px + math.cos(yaw_rad) * look_dist, py + math.sin(yaw_rad) * look_dist, head_z - 0.20]
                eye_cam.distance = look_dist
                eye_cam.azimuth = math.degrees(yaw_rad)
                eye_cam.elevation = elev_deg
            else:
                if kind == "bio_rover":
                    with self.bio.lock:
                        cam_name = self.bio.active_camera
                elif kind == "aloha":
                    cam_name = "overhead_cam"
                else:
                    cam_name = "eye_cam"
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

        draw.rectangle([4, 4, 198, 20], fill=(15, 23, 42))
        if pure_rgb_sgbm_mode:
            cam_tag = "纯RGB左眼三色图(无深度挂)"
        elif kind == "bio_rover" and self.bio.active_camera == "wrist_cam":
            cam_tag = "手眼腕部近景"
        else:
            cam_tag = "第一视角双目"
        draw.text((8, 5), f"{cam_tag} ({len(detected_objs)}目标)", fill=(224, 242, 254), font=font)

        if kind == "bio_rover" and self.bio.faults.get("visual_occlusion"):
            # Visualize finger self-occlusion mask over central target ROI
            draw.rectangle([68, 38, 252, 156], fill=(9, 13, 24), outline=(248, 113, 113), width=2)
            fix_on = self.bio.fixes.get("visual_occlusion", False)
            occ_msg = "自遮挡: Bio-JEPA触觉盲操锁定" if fix_on else "自遮挡: 纯视觉丢失目标漂移!"
            draw.text((76, 88), occ_msg, fill=(52, 211, 153) if fix_on else (248, 113, 113), font=font)

        # 2) Build TURBO Metric Depth Heatmap (0.25m .. 5.5m)
        z_near, z_far = (0.25, 1.8) if kind == "franka" else (0.4, 5.5)
        norm = 1.0 - np.clip((depth_m - z_near) / (z_far - z_near), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap(np.clip(norm * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        pil_heat = Image.fromarray(heat_rgb)
        dh = ImageDraw.Draw(pil_heat)
        dh.rectangle([4, 4, 212, 20], fill=(15, 23, 42))
        depth_lbl = f"纯RGB视差SGBM深度|最近:{min_d:.2f}m" if pure_rgb_sgbm_mode else f"双目深度热力图 | 最近:{min_d:.2f}m"
        dh.text((8, 5), depth_lbl, fill=(254, 240, 138), font=font)

        # Side-by-side dual RGB-D strip (640 x 180)
        combo = np.hstack([np.array(pil_rgb, dtype=np.uint8), np.array(pil_heat, dtype=np.uint8)])
        buf = io.BytesIO()
        Image.fromarray(combo).save(buf, format="JPEG", quality=82)
        return buf.getvalue(), {"min_depth_m": round(min_d, 2), "objects": detected_objs[:4]}

    def _step_bio_jepa_rover(self, st: dict[str, Any], do_push: bool, do_shuffle: bool) -> dict[str, str]:
        m: mujoco.MjModel = st["model"]
        d: mujoco.MjData = st["data"]

        if do_shuffle:
            rng = np.random.default_rng()
            d.joint("bio_cube_jnt").qpos[:3] = [0.64 + float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.05, 0.07)), 0.678]
            d.joint("bio_pen_jnt").qpos[:3] = [0.64 + float(rng.uniform(-0.03, 0.03)), -0.15 + float(rng.uniform(-0.03, 0.03)), 0.695]
            d.joint("bio_sphere_jnt").qpos[:3] = [0.66 + float(rng.uniform(-0.03, 0.04)), 0.19 + float(rng.uniform(-0.03, 0.03)), 0.674]
            mujoco.mj_forward(m, d)

        if do_push:
            d.joint("bio_cube_jnt").qvel[:2] += np.array([0.25, -0.35])

        with self._cmd_lock:
            rp = list(self._rover_pose)
        with self.bio.lock:
            task_mode = self.bio.auto_task
            profile_mode = self.bio.traj_profile
            faults = dict(self.bio.faults)
            fixes = dict(self.bio.fixes)

        # Apply live friction physics change for Fault 3 (Oily fingertip vs Ridged Silicone Epidermis)
        slip_fault_active = faults["low_friction_slip"] and not fixes["low_friction_slip"]
        mu_now = 0.14 if slip_fault_active else 1.35
        for gid in st["pad_gids"]:
            m.geom_friction[gid, 0] = mu_now

        # Determine task trajectory phase & 3D target + finger closure alpha
        cyc_T = 6.4
        tau_cyc = (st["sim_t"] % cyc_T) / cyc_T
        alpha_fn = min_jerk_alpha if profile_mode == "min_jerk" else step_trap_alpha

        has_custom = bool(st.get("has_custom_obj"))
        primary_bname = "custom_rgb_obj" if has_custom else "bio_cube"
        primary_jname = "custom_rgb_jnt" if has_custom else "bio_cube_jnt"
        primary_z0 = round(0.643 + float(st.get("custom_half_z", 0.022)), 4) if has_custom else 0.665
        primary_lbl = st.get("custom_label") or ("三色图3D实体" if has_custom else "魔方")

        cube_pos = d.body(primary_bname).xpos.copy()
        pen_pos = d.body("bio_pen").xpos.copy()
        sph_pos = d.body("bio_sphere").xpos.copy()
        # Safeguard fallen objects back onto workbench automatically
        if cube_pos[2] < 0.42:
            d.joint(primary_jname).qpos[:7] = [0.61, 0.02, primary_z0, 1, 0, 0, 0]
            d.joint(primary_jname).qvel[:] = 0.0
            cube_pos = np.array([0.61, 0.02, primary_z0])
        if pen_pos[2] < 0.42:
            d.joint("bio_pen_jnt").qpos[:7] = [0.60, -0.10, 0.690, 1, 0, 0, 0]
            d.joint("bio_pen_jnt").qvel[:] = 0.0
            pen_pos = np.array([0.60, -0.10, 0.690])
        if sph_pos[2] < 0.42:
            d.joint("bio_sphere_jnt").qpos[:7] = [0.61, 0.16, 0.662, 1, 0, 0, 0]
            d.joint("bio_sphere_jnt").qvel[:] = 0.0
            sph_pos = np.array([0.61, 0.16, 0.662])

        # Open pre-grasp hand posture with thumb CMC abducted wide ready for palmar caging
        hand_open = np.zeros(20, dtype=np.float32)
        hand_open[2] = 0.95
        wrist_roll_offset = 0.0

        # Reset table objects cleanly at the start of each demonstration cycle so repeated loops stay crisp
        prev_cyc = int(st.get("prev_cyc_idx", -1))
        cur_cyc_idx = int(st["sim_t"] // cyc_T)
        if task_mode != "manual_pose" and cur_cyc_idx != prev_cyc:
            st["prev_cyc_idx"] = cur_cyc_idx
            if cur_cyc_idx > 0:
                d.joint(primary_jname).qpos[:7] = [0.61, 0.02, primary_z0, 1, 0, 0, 0]
                d.joint(primary_jname).qvel[:] = 0.0
                d.joint("bio_pen_jnt").qpos[:7] = [0.60, -0.10, 0.690, 1, 0, 0, 0]
                d.joint("bio_pen_jnt").qvel[:] = 0.0
                d.joint("bio_sphere_jnt").qpos[:7] = [0.61, 0.16, 0.662, 1, 0, 0, 0]
                d.joint("bio_sphere_jnt").qvel[:] = 0.0
                mujoco.mj_forward(m, d)
                cube_pos = d.body(primary_bname).xpos.copy()
                pen_pos = d.body("bio_pen").xpos.copy()
                sph_pos = d.body("bio_sphere").xpos.copy()

        if task_mode == "manual_pose":
            target_xyz = np.array([0.58 + rp[0], 0.0 + rp[1], 0.77 + 0.5 * rp[3]])
            hand_goal = self.bio.compute_target_hand_ctrl()
            close_s, close_ds, close_d3s = min_jerk_alpha(min(1.0, (st["sim_t"] % 2.4) / 1.2)) if not self.bio.use_custom_sliders else (1.0, 0.0, 0.0)
            hand_cmd = hand_open + close_s * (hand_goal - hand_open) if not self.bio.use_custom_sliders else hand_goal
            phase_label = "手动五指/肌腱自由调试"
        elif task_mode == "pen_insert":
            hand_goal = np.array(SYNERGY_PRESETS["tripod_pinch"]["ctrl"], dtype=np.float32)
            socket_xyz = np.array([0.61, -0.22, 0.715])
            p_base = np.array([0.60, -0.10, 0.690])
            if tau_cyc < 0.18:
                s, close_ds, close_d3s = alpha_fn(tau_cyc / 0.18)
                target_xyz = p_base + np.array([-0.005, -0.055 * (1.0 - s) - 0.006 * s, 0.024])
                hand_cmd = hand_open.copy()
                phase_label = "双目定位掌心贴近细笔"
            elif tau_cyc < 0.36:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.18) / 0.18)
                target_xyz = p_base + np.array([-0.005, -0.006, 0.024])
                hand_cmd = hand_open + s * (hand_goal - hand_open)
                phase_label = "三指精密对掌捏紧笔杆"
            elif tau_cyc < 0.68:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.36) / 0.32)
                p_lift = p_base + np.array([-0.005, -0.006, 0.135])
                p_over = socket_xyz + np.array([-0.005, -0.006, 0.085])
                target_xyz = (1.0 - s) * p_lift + s * p_over
                hand_cmd = hand_goal.copy()
                phase_label = "悬空提笔移送倒角孔上方"
            else:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.68) / 0.32)
                target_xyz = socket_xyz + np.array([-0.005, -0.006, 0.085 * (1.0 - min(1.0, s * 1.25))])
                rel = max(0.0, (s - 0.72) / 0.28)
                hand_cmd = hand_goal + rel * (hand_open - hand_goal)
                phase_label = "垂直柔顺插装入孔"
        elif task_mode == "sphere_reflex":
            hand_goal = np.array(SYNERGY_PRESETS["power_grasp"]["ctrl"], dtype=np.float32) * 0.88
            s_base = np.array([0.61, 0.16, 0.662])
            if tau_cyc < 0.20:
                s, close_ds, close_d3s = alpha_fn(tau_cyc / 0.20)
                target_xyz = s_base + np.array([-0.005, -0.055 * (1.0 - s) - 0.006 * s, 0.022])
                hand_cmd = hand_open.copy()
                phase_label = "掌心侧向贴近脆弱球体"
            elif tau_cyc < 0.40:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.20) / 0.20)
                target_xyz = s_base + np.array([-0.005, -0.006, 0.022])
                hand_cmd = hand_open + s * (hand_goal - hand_open)
                phase_label = "轻柔力控五指包络"
            elif tau_cyc < 0.80:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.40) / 0.40)
                target_xyz = s_base + np.array([-0.005, -0.006, 0.022 + 0.125 * math.sin(math.pi * min(1.0, s * 1.3))])
                hand_cmd = hand_goal.copy()
                phase_label = "悬空 1kHz 触觉防滑保持"
            else:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.80) / 0.20)
                target_xyz = s_base + np.array([-0.005, -0.006, 0.030])
                hand_cmd = hand_goal + s * (hand_open - hand_goal)
                phase_label = "轻放球体归位"
        else:  # Default: cube_manip (Palm-caging 5-finger lift of bio_cube OR newly spawned RGB/3View 3D solid!)
            hand_goal = self.bio.compute_target_hand_ctrl()
            g_xy = st.get("custom_grasp_xy", [0.0, 0.0]) if has_custom else [0.0, 0.0]
            c_base = np.array([0.61 + float(g_xy[0]), 0.02 + float(g_xy[1]), primary_z0])
            if tau_cyc < 0.20:
                s, close_ds, close_d3s = alpha_fn(tau_cyc / 0.20)
                target_xyz = c_base + np.array([-0.005, -0.055 * (1.0 - s) - 0.006 * s, 0.022])
                hand_cmd = hand_open.copy()
                phase_label = f"五指张开侧向贴近{primary_lbl}"
            elif tau_cyc < 0.40:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.20) / 0.20)
                target_xyz = c_base + np.array([-0.005, -0.006, 0.022])
                hand_cmd = hand_open + s * (hand_goal - hand_open)
                phase_label = f"最小急动度五指锁紧{primary_lbl}"
            elif tau_cyc < 0.80:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.40) / 0.40)
                lift_h = 0.13 * math.sin(math.pi * min(1.0, s * 1.35))
                target_xyz = c_base + np.array([-0.005, -0.006, 0.022 + lift_h])
                hand_cmd = hand_goal.copy()
                gait_w = math.sin(2.0 * math.pi * 1.8 * st["sim_t"])
                hand_cmd[7] = float(np.clip(hand_cmd[7] + 0.14 * gait_w, -0.34, 0.34))
                hand_cmd[13] = float(np.clip(hand_cmd[13] - 0.14 * gait_w, -0.34, 0.34))
                wrist_roll_offset = 0.22 * math.sin(2.0 * math.pi * s)
                phase_label = f"悬空五指抓举{primary_lbl} (+{max(0, int((d.body(primary_bname).xpos[2]-primary_z0)*100))}cm)"
            else:
                s, close_ds, close_d3s = alpha_fn((tau_cyc - 0.80) / 0.20)
                target_xyz = c_base + np.array([-0.005, -0.006, 0.032])
                hand_cmd = hand_goal + s * (hand_open - hand_goal)
                phase_label = f"平稳放置释放{primary_lbl}"

        # Fault 4: Visual Self-Occlusion without Bio-JEPA Multimodal Fusion -> severe target drift
        if faults["visual_occlusion"] and not fixes["visual_occlusion"]:
            t_now = st["sim_t"]
            target_xyz = target_xyz + np.array(
                [0.062 * math.sin(2.7 * t_now), 0.075 * math.cos(2.1 * t_now), 0.035 * math.sin(3.4 * t_now)]
            )
            phase_label = "⚠ 遮挡丢失目标(纯视觉漂移)"

        # Fault 2: Un-prestressed Dyneema Tendon Slack (12mm deadzone -> distal/middle under-flexion)
        if faults["tendon_slack"] and not fixes["tendon_slack"]:
            for idx_t in (9, 12, 15, 19):
                hand_cmd[idx_t] = max(0.0, float(hand_cmd[idx_t]) - 1.15)
            for idx_p in (3, 8, 11, 14, 18):
                hand_cmd[idx_p] = max(0.0, float(hand_cmd[idx_p]) - 0.55)
        elif faults["tendon_slack"] and fixes["tendon_slack"]:
            # M3 barrel preload + deadzone feedforward offset compensation
            for idx_t in (9, 12, 15, 19):
                hand_cmd[idx_t] = min(3.0, float(hand_cmd[idx_t]) + 0.12)

        # Tier-2 1kHz Spinal Tactile Friction-Cone Micro-Slip Reflex Boost
        touch_now = np.array([float(d.sensordata[sid]) for sid in st["touch_sids"]], dtype=np.float32)
        total_fn = float(np.sum(touch_now))
        slip_risk = float(np.clip(0.85 / (mu_now * max(0.35, total_fn)), 0.0, 1.5)) if total_fn > 0.05 else 0.0
        if fixes["low_friction_slip"] and total_fn > 0.08 and slip_risk > 0.45:
            st["slip_boost"] = min(0.42, st["slip_boost"] + 0.035)
        else:
            st["slip_boost"] = max(0.0, st["slip_boost"] * 0.90)
        if st["slip_boost"] > 0.01:
            for idx_g in (3, 6, 8, 9, 11, 12, 14, 15, 18, 19):
                hand_cmd[idx_g] = min(2.9, float(hand_cmd[idx_g]) + st["slip_boost"])

        # Drive Rover Omni-Base, Telescopic Spine, and Active Foveated Stereo Head tracking the hand!
        d.actuator("act_rover_x").ctrl = rp[0]
        d.actuator("act_rover_y").ctrl = rp[1]
        d.actuator("act_rover_yaw").ctrl = rp[2]
        d.actuator("act_spine_lift").ctrl = rp[3]
        grasp_now = d.site_xpos[st["grasp_site_id"]].copy()
        auto_pan = float(np.clip(math.atan2(grasp_now[1], max(0.25, grasp_now[0] - 0.08)), -0.9, 0.9))
        d.actuator("act_head_pan").ctrl = auto_pan if task_mode != "manual_pose" else rp[4]
        d.actuator("act_head_tilt").ctrl = rp[5]

        # 6-DOF Damped-Least-Squares Pose IK (82° side-handshake opposable orientation + exact Tier-2 gravity compensation g(q))
        ang_hs = math.radians(82.0)
        ca_h, sa_h = math.cos(ang_hs), math.sin(ang_hs)
        R_des = np.array([[1.0, 0.0, 0.0], [0.0, ca_h, -sa_h], [0.0, sa_h, ca_h]]) @ np.array(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        dof_idx = st["arm_dof_idx"]
        q_idx = st["arm_q_idx"]
        act_ids = st["arm_act_ids"]
        backlash_active = faults["screw_backlash"] and not fixes["screw_backlash"]

        for sub in range(18):
            st["sim_t"] += m.opt.timestep
            err_p = np.clip(target_xyz - d.site_xpos[st["grasp_site_id"]], -0.06, 0.06)
            R_cur = d.xmat[st["palm_bid"]].reshape(3, 3)
            err_r = 0.5 * (
                np.cross(R_cur[:, 0], R_des[:, 0])
                + np.cross(R_cur[:, 1], R_des[:, 1])
                + np.cross(R_cur[:, 2], R_des[:, 2])
            )
            err_6 = np.concatenate([2.6 * err_p, 1.8 * 0.45 * err_r])
            mujoco.mj_jacSite(m, d, jacp, jacr, st["grasp_site_id"])
            J = np.vstack([jacp[:, dof_idx], 0.45 * jacr[:, dof_idx]])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.006 * np.eye(6), err_6)

            for k_j, (qi, aid) in enumerate(zip(q_idx, act_ids)):
                q_cmd = float(d.qpos[qi]) + float(np.clip(dq[k_j], -0.32, 0.32))
                if k_j == 5:
                    q_cmd += wrist_roll_offset * 0.10
                if backlash_active and k_j in (2, 3, 4):
                    chatter = 0.036 * math.sin(2.0 * math.pi * 14.0 * st["sim_t"] + k_j * 1.3)
                    q_cmd += chatter
                d.ctrl[aid] = q_cmd

            for aid, h_val in zip(st["hand_act_ids"], hand_cmd):
                d.ctrl[aid] = float(h_val)

            # Apply exact Tier-2 gravity & Coriolis compensation g_hat(q) on the 6 compliant arm joints
            d.qfrc_applied[:] = 0.0
            d.qfrc_applied[dof_idx] = d.qfrc_bias[dof_idx]
            if backlash_active:
                for kj_b in (2, 3, 4):
                    d.qfrc_applied[dof_idx[kj_b]] += 26.0 * math.sin(2.0 * math.pi * 14.0 * st["sim_t"] + kj_b)
            mujoco.mj_step(m, d)

        # Read updated 5-finger tactile forces & 4 coupled tendon lengths, glow pads dynamically on contact!
        touch_after = [round(float(d.sensordata[sid]), 3) for sid in st["touch_sids"]]
        tendon_after = [round(float(d.sensordata[sid]), 3) for sid in st["tendon_sids"]]
        for gid, fn_val in zip(st["pad_gids"], touch_after):
            intensity = min(1.0, fn_val * 0.65)
            m.geom_rgba[gid] = [0.08 + 0.90 * intensity, 0.85 - 0.15 * intensity, 0.72 - 0.52 * intensity, 0.95]

        pos_err_mm = float(np.linalg.norm(target_xyz - d.site_xpos[st["grasp_site_id"]]) * 1000.0)
        arm_q_now = np.array([float(d.qpos[qi]) for qi in q_idx], dtype=np.float32)
        hand_q_now = d.qpos[-24:].astype(np.float32)
        hand_dq_now = d.qvel[-24:].astype(np.float32)
        with self._lock:
            small_rgb = None if self._last_eye_rgb is None else self._last_eye_rgb[::10, ::10].copy()

        infer_ms, vis_gate = self.bio.step_bio_jepa_inference(
            small_rgb,
            arm_q_now,
            hand_q_now,
            hand_dq_now,
            np.array(tendon_after, dtype=np.float32),
            np.array(touch_after, dtype=np.float32),
            np.concatenate([arm_q_now, hand_cmd[:20]]),
            occluded=faults["visual_occlusion"],
            fusion_fix_on=fixes["visual_occlusion"],
        )

        with self.bio.lock:
            self.bio.last_finger_forces = touch_after
            self.bio.last_tendon_lengths = tendon_after
            self.bio.last_slip_risk = slip_risk
            self.bio.wave_pos.append(round(float(np.mean(hand_cmd[7:])), 3))
            self.bio.wave_vel.append(round(float(close_ds), 3))
            self.bio.wave_jerk.append(round(float(close_d3s) * 0.01, 3))
            self.bio.wave_tracking_err_mm.append(round(pos_err_mm, 2))

        active_fault_cnt = sum(1 for k, v in faults.items() if v and not fixes.get(k, False))
        return {
            "当前阶段": phase_label,
            "五指触觉合力": f"{sum(touch_after):.2f} N (摩擦 μ={mu_now:.2f})",
            "末端定位误差": f"{pos_err_mm:.1f} mm",
            "18M-JEPA小脑": f"{infer_ms:.2f} ms (视觉门控 α={vis_gate:.2f})",
            "健康诊断": f"⚠ {active_fault_cnt}项未排故障" if active_fault_cnt else "✅ 全链路正常",
        }

    def _step_exploded_cad(self, st: dict[str, Any]) -> dict[str, str]:
        m: mujoco.MjModel = st["model"]
        d: mujoco.MjData = st["data"]
        st["anim_t"] += 0.04

        with self.bio.lock:
            if self.bio.cross_star_animating:
                # Smoothly seat screws one by one in strict 1->5->3->7->2->6->4->8 cross-star order
                step_f = st["anim_t"] * 1.45
                idx_done = int(step_f)
                if idx_done >= 8:
                    self.bio.cross_star_step = 8
                    self.bio.cross_star_animating = False
                    self.bio.explode_ratio = 0.12
                else:
                    self.bio.cross_star_step = idx_done
                    self.bio.explode_ratio = max(0.22, self.bio.explode_ratio)
            else:
                st["anim_t"] = max(st["anim_t"], 0.0)
            ex = self.bio.explode_ratio
            part_sel = self.bio.active_part_id
            cs_step = self.bio.cross_star_step
            cs_anim = self.bio.cross_star_animating

        d.joint("j_housing").qpos = 0.26 * ex
        d.joint("j_foc_pcb").qpos = 0.18 * ex
        d.joint("j_stator").qpos = 0.105 * ex
        d.joint("j_rotor").qpos = 0.042 * ex
        d.joint("j_rotor_spin").qpos = st["anim_t"] * 1.6
        d.joint("j_harmonic").qpos = 0.042 * ex
        d.joint("j_bearing").qpos = 0.115 * ex
        d.joint("j_flange").qpos = 0.185 * ex

        # 8 M3x12 screws seated according to cross-star progress
        seated_set = set(CROSS_STAR_ORDER[:cs_step])
        active_screw_idx = CROSS_STAR_ORDER[cs_step] if (cs_anim and cs_step < 8) else -1
        for i in range(8):
            j_sc = d.joint(f"j_screw_{i+1}")
            head_gid = m.geom(f"g_screw_head_{i+1}").id
            if cs_anim:
                if i in seated_set:
                    j_sc.qpos = 0.185 * ex  # Seated flush against flange!
                    m.geom_rgba[head_gid] = [0.20, 0.88, 0.62, 1.0]
                elif i == active_screw_idx:
                    frac = (st["anim_t"] * 1.45) - cs_step
                    j_sc.qpos = 0.185 * ex + 0.15 * (1.0 - frac)
                    m.geom_rgba[head_gid] = [0.98, 0.36, 0.28, 1.0]  # Bright red-gold active torque screw!
                else:
                    j_sc.qpos = 0.185 * ex + 0.15
                    m.geom_rgba[head_gid] = [0.94, 0.78, 0.24, 1.0]
            else:
                stagger = 0.29 if i % 2 == 0 else 0.24
                j_sc.qpos = stagger * ex
                is_hi = part_sel == "flange_m3_screws"
                m.geom_rgba[head_gid] = [0.98, 0.84, 0.22, 1.0] if is_hi else [0.76, 0.68, 0.38, 0.85]

        # 3-Phalanx Biomimetic Tendon Finger live flexion + M2x8 shoulder pin explosion
        d.joint("j_pin_mcp").qpos = 0.095 * ex
        d.joint("j_pin_pip").qpos = 0.095 * ex
        d.joint("j_pin_dip").qpos = 0.095 * ex
        flex_wave = 0.5 + 0.5 * math.sin(st["anim_t"] * 1.35)
        pip_ang = 0.15 + 0.95 * flex_wave
        d.joint("j_f_mcp").qpos = 0.10 + 0.65 * flex_wave
        d.joint("j_f_pip").qpos = pip_ang
        d.joint("j_f_dip").qpos = pip_ang * self.bio.tendon_coupling

        mujoco.mj_forward(m, d)
        order_human = " → ".join(f"#{idx+1}" for idx in CROSS_STAR_ORDER[: max(1, cs_step)])
        return {
            "爆炸拆解度": f"{int(ex * 100)}%",
            "法兰螺钉工序": f"对角十字 {cs_step}/8 ({order_human})" if cs_anim else "8×M3×12 (1.45 N·m + Loctite 243)",
            "仿生指节耦合": f"θ_DIP = {self.bio.tendon_coupling:.2f} · θ_PIP ({math.degrees(pip_ang*self.bio.tendon_coupling):.0f}°/{math.degrees(pip_ang):.0f}°)",
            "当前检视部件": part_sel,
        }

    def _step_scene(self, st: dict[str, Any], do_push: bool, do_shuffle: bool) -> dict[str, str]:
        m: mujoco.MjModel = st["model"]
        d: mujoco.MjData = st["data"]
        kind = st["kind"]

        if kind == "bio_rover":
            return self._step_bio_jepa_rover(st, do_push, do_shuffle)
        if kind == "bio_exploded_cad":
            return self._step_exploded_cad(st)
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
                    with self._lock:
                        self._active_anatomy = st.get("anatomy")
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
                    with self._lock:
                        self._active_anatomy = st.get("anatomy")
                    renderer = mujoco.Renderer(st["model"], height=self.height, width=self.width)
                    eye_renderer = mujoco.Renderer(st["model"], height=self.eye_h, width=self.eye_w)
                except Exception:
                    pass

            anat: RobotAnatomyRuntime | None = st.get("anatomy")
            with self._cmd_lock:
                acmds = list(self._pending_anatomy_cmds)
                self._pending_anatomy_cmds.clear()
            if anat is not None and acmds:
                for ac in acmds:
                    act_res = anat.apply_command(ac)
                    fpid = act_res.get("focus_part_id")
                    if ac.get("assemble_all"):
                        with self._cmd_lock:
                            self._reset_camera_defaults(self._scene_id)
                    elif ac.get("disassemble_all") or ("global_explode" in ac and float(ac["global_explode"]) > 0.25):
                        with self._cmd_lock:
                            self._reset_camera_defaults(self._scene_id)
                            self._cam_dist *= 1.26
                            self._cam_pan_override = True
                    elif fpid:
                        fxyz = anat.get_part_world_center(st["data"], fpid)
                        if fxyz is not None:
                            with self._cmd_lock:
                                self._cam_pan_override = True
                                self._cam_lookat = fxyz
                                self._cam_dist = anat.get_recommended_zoom_dist(fpid)

            stats: dict[str, str] = {}
            freeze_for_anatomy = bool(anat is not None and anat.stand_freeze and st.get("kind") != "bio_exploded_cad")
            if not paused and not freeze_for_anatomy:
                try:
                    stats = self._step_scene(st, do_push, do_shuffle)
                except Exception as exc:
                    stats = {"状态": f"步进异常: {exc}"}

            if anat is not None:
                cs_busy = bool(st.get("kind") == "bio_exploded_cad" and self.bio.cross_star_animating)
                if not cs_busy:
                    assembled_pct, wiz_xyz = anat.step_visual_transforms(st["data"], dt=0.04)
                    if wiz_xyz is not None:
                        with self._cmd_lock:
                            self._cam_pan_override = True
                            self._cam_lookat = wiz_xyz
                    if freeze_for_anatomy:
                        sel_p = anat.parts_by_id.get(anat.selected_part_id or "")
                        sel_lbl = sel_p.name if sel_p else "点击右侧任意零件可单独拆装与镜头对焦"
                        dis_cnt = sum(1 for p in anat.parts if p.target_t > 0.5)
                        stats = {
                            "拆装工作台": "🛠️ 静态立姿逐件拆装模式",
                            "整机装配进度": f"{assembled_pct}% (已拆出 {dis_cnt}/{len(anat.parts)} 件)",
                            "外壳 X-Ray 透视": f"{int(anat.xray_ratio * 100)}%",
                            "当前检视零件": sel_lbl,
                        }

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
                # Handle synchronous Pure-RGB Stereo SGBM & Monocular Head-Peering Motion Parallax requests inside OpenGL thread
                with self._cmd_lock:
                    vreq = self._vision_req
                    self._vision_req = None
                if vreq is not None and st.get("kind") == "bio_rover":
                    try:
                        m_v, d_v = st["model"], st["data"]
                        vc = mujoco.MjvCamera()
                        vc.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        cid_l = mujoco.mj_name2id(m_v, mujoco.mjtObj.mjOBJ_CAMERA, "eye_cam_left")
                        cid_r = mujoco.mj_name2id(m_v, mujoco.mjtObj.mjOBJ_CAMERA, "eye_cam_right")
                        fv = float(m_v.cam_fovy[cid_l]) if cid_l >= 0 else 52.0
                        if vreq.get("op") == "stereo_sgbm":
                            vc.fixedcamid = cid_l
                            eye_renderer.update_scene(d_v, camera=vc)
                            rl = eye_renderer.render().copy()
                            eye_renderer.enable_depth_rendering()
                            gtd = eye_renderer.render().copy()
                            eye_renderer.disable_depth_rendering()
                            vc.fixedcamid = cid_r
                            eye_renderer.update_scene(d_v, camera=vc)
                            rr = eye_renderer.render().copy()
                            vres = compute_true_stereo_rgb_sgbm(rl, rr, fovy_deg=fv, baseline_m=0.096, gt_depth_left=gtd)
                        else:  # motion_parallax using ONLY single camera eye_cam_left + 45mm neck lateral peering shift!
                            vc.fixedcamid = cid_l
                            eye_renderer.update_scene(d_v, camera=vc)
                            r_p1 = eye_renderer.render().copy()
                            eye_renderer.enable_depth_rendering()
                            gtd_p1 = eye_renderer.render().copy()
                            eye_renderer.disable_depth_rendering()
                            cam_y_orig = float(m_v.cam_pos[cid_l, 1])
                            try:
                                m_v.cam_pos[cid_l, 1] = cam_y_orig - 0.045
                                mujoco.mj_forward(m_v, d_v)
                                eye_renderer.update_scene(d_v, camera=vc)
                                r_p2 = eye_renderer.render().copy()
                            finally:
                                m_v.cam_pos[cid_l, 1] = cam_y_orig
                                mujoco.mj_forward(m_v, d_v)
                            vres = compute_monocular_motion_parallax(r_p1, r_p2, shift_baseline_m=0.045, fovy_deg=fv, gt_depth=gtd_p1)
                    except Exception as vexc:
                        vres = {"ok": False, "message": str(vexc)}
                    with self._cmd_lock:
                        self._vision_res = vres
                        self._vision_evt.set()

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
                        "bio": self.bio.get_studio_snapshot(),
                        "anatomy": anat.get_light_telemetry() if anat is not None else {},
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
