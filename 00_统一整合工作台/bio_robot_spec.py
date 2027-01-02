# -*- coding: utf-8 -*-
"""
Procedural MuJoCo 3.x/4.x MjSpec Builder for:
1. Bio-JEPA-Rover v1: Custom Biomimetic Omni-Wheeled Mobile Manipulator with
   - 4-Mecanum Omni Base + Telescopic Spine Column + Active Pan-Tilt Foveated Stereo Head
   - 6-DOF Compliant Bio-Arm (UR5e kinematics + 8xM3/M4 flange cap-screw detailing)
   - 24-DOF Tendon-Driven 5-Finger Biomimetic Dexterous Hand (Shadow Hand kinematics,
     4 coupled DIP-PIP tendons, opposable thumb, 5th-metacarpal palm arch)
   - 5 Silicone Epidermis Fingertip Pads + 5 Mechanoreceptor Touch Sensors (mjSENS_TOUCH)
   - Dual Onboard Vision: Head Foveated Stereo RGB-D (`eye_cam`) + Wrist Eye-in-Hand (`wrist_cam`)
   - Precision Manipulation Workbench (Rubik-style Cube, Peg-in-Hole Pen & Chamfered Socket, Fragile Bio-Sphere)

2. Bio-Exploded-CAD v1: Real-time 3D Screw-Level Exploded Harmonic Joint & Biomimetic Tendon Finger Studio
   - 9-layer Harmonic Actuator Module (Housing, STM32G474 FOC Ring PCB, 12-Slot Copper Stator,
     14-Pole NdFeB Rotor, Elliptical Wave Generator, Flexspline Cup, Cross-Roller Bearing,
     Output Flange, and 8 individual M3x12 ISO 4762 Socket-Head Cap Screws with animated cross-star seating!)
   - 3-Phalanx Biomimetic Finger Cutaway with 3 individual M2x8 Shoulder Pins + PEEK Bushings,
     Guide Pulleys, M3 Barrel Tensioner, and 3D Spatial Flexor/Extensor Dyneema Tendons!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

HUB_DIR = Path(__file__).resolve().parent
ROOT_DIR = HUB_DIR.parent
MENAGERIE_DIR = ROOT_DIR / "01_物理仿真引擎" / "mujoco_menagerie"

# Engineering BOM & Screw Assembly Specifications exposed directly to the UI Inspector
SCREW_AND_PART_SPECS: list[dict[str, Any]] = [
    {
        "id": "flange_m3_screws",
        "name": "输出法兰紧固螺钉组 (8×M3×12 ISO 4762)",
        "spec": "M3×12 mm · 12.9级SCM435合金钢内六角圆柱头 · 分布圆 PCD 46 mm",
        "tool": "2.5 mm 扭力内六角扳手 + Loctite 243 中强度耐油螺纹锁固胶",
        "torque_nm": "初拧 0.6 N·m → 终拧 1.45 N·m（严格按 1→5→3→7→2→6→4→8 对角十字序）",
        "failure_if_wrong": "单侧顺时针拧紧或力矩 <0.8 N·m 会导致谐波柔轮微偏心与 0.5°~0.9° 迟滞背隙，在 200Hz 闭环下诱发末端持续高频抖振。",
    },
    {
        "id": "harmonic_flexspline",
        "name": "谐波减速器杯形柔轮 + 椭圆波发生器 (14型 减速比 100:1)",
        "spec": "40CrNiMoA 特种薄壁柔轮 · 双向交叉滚子输出轴承 · 额定转矩 18 N·m",
        "tool": "专用同轴导向工装压装 + 谐波专用二硫化钼锂基脂 (SK-2)",
        "torque_nm": "波发生器锁紧环 2.2 N·m · 径向跳动控制在 ≤ 0.015 mm",
        "failure_if_wrong": "轴向压偏会产生 2 倍转频周期性转矩脉动（Cogging/Ripple），影响精细插装力控。",
    },
    {
        "id": "frameless_pmsm",
        "name": "无框力矩电机定转子 (12槽14极 Halbach 永磁阵列)",
        "spec": "外径 52 mm · 极对数 p=7 · 相电阻 0.42 Ω · 峰值相电流 12 A · 气隙 0.35 mm",
        "tool": "耐高温环氧结构胶 Loctite 326 粘接定子铁芯 + 塞尺三点气隙校验",
        "torque_nm": "转子轴套紧定 M2.5×6 顶丝 0.55 N·m",
        "failure_if_wrong": "气隙不均导致单边磁拉力与 d-q 轴电感不对称，FOC 高速弱磁区啸叫发热。",
    },
    {
        "id": "stm32g474_foc_pcb",
        "name": "关节驱控环形 PCB (STM32G474RET6 + DRV8323 + 14-bit 磁编码器)",
        "spec": "4层沉金板(2oz铜厚) · 170MHz MCU(内置CORDIC硬件三角加速) · 25 kHz FOC + 5 Mbps CAN-FD",
        "tool": "3×M2.5×6 黄铜隔离柱 + M2.5 防松垫圈；磁编芯片距径向充磁磁铁气隙 1.2±0.2 mm",
        "torque_nm": "PCB 固定螺钉 0.35 N·m（严禁过拧压裂多层陶瓷电容 MLCC！）",
        "failure_if_wrong": "磁编气隙 >2.0 mm 会导致磁场强度不足、角度细分非线性误差 >0.3°。",
    },
    {
        "id": "finger_shoulder_pins",
        "name": "仿生指间关节轴肩销钉 (3×M2×8 ISO 7379 台阶螺钉 + PEEK 衬套)",
        "spec": "轴肩直径 ∅2.5h7 镜面研磨杆部 + M2 螺纹端 · 配 0.25mm 壁厚 PEEK 自润滑法兰衬套",
        "tool": "1.5 mm 精密内六角起子 + 微量 Loctite 222 低强度紫胶（仅点在螺纹末端 2 牙！）",
        "torque_nm": "0.22 N·m（台阶面顶死内圈，保留指节 0.03 mm 轴向自由游隙）",
        "failure_if_wrong": "若用普通全螺纹 M2 螺钉代替台阶螺钉，拧紧即夹死指节，松半圈又晃动脱扣；胶水渗入衬套会直接锁死关节！",
    },
    {
        "id": "dyneema_tendon_pulley",
        "name": "仿生屈伸肌腱索与导向滑轮 (∅0.65 mm Dyneema SK78 + M3 张紧套筒)",
        "spec": "超高分子量聚乙烯 8 股编织腱绳（破断拉力 950 N，延伸率 <1.2%）· 远近指节滑轮半径比 r_DIP/r_PIP = 0.67",
        "tool": "弹簧张力计预拉定型（120 N 预拉伸 15 分钟消除初蠕变）+ M3 左/右旋微调花篮螺母锁紧",
        "torque_nm": "静态基准预张力 8.0 N · 锁紧背母 0.45 N·m",
        "failure_if_wrong": "未做预拉伸会导致运行百次后产生 8~15 mm 肌腱松弛死区，手指远端无法闭合抓紧细笔。",
    },
]

# Cross-star tightening order for 8 flange screws (1-indexed -> 0-indexed: 0,4,2,6,1,5,3,7)
CROSS_STAR_ORDER: list[int] = [0, 4, 2, 6, 1, 5, 3, 7]


def build_bio_jepa_rover_model(
    return_xml: bool = False,
    custom_obj_boxes: list[dict[str, Any]] | None = None,
    custom_obj_half_z: float = 0.024,
    inject_anatomy: bool = False,
) -> mujoco.MjModel | tuple[mujoco.MjModel, Any]:
    """Compose Bio-JEPA-Rover v1 using MuJoCo MjSpec (Mobile Omni-Base + Spine + Active Stereo Head + UR5e + Shadow Hand)."""
    ur5e_xml = MENAGERIE_DIR / "universal_robots_ur5e" / "ur5e.xml"
    hand_xml = MENAGERIE_DIR / "shadow_hand" / "right_hand.xml"

    arm_spec = mujoco.MjSpec.from_file(str(ur5e_xml))
    hand_spec = mujoco.MjSpec.from_file(str(hand_xml))

    # Compact the Shadow Hand forearm & set identity quat so rh_wrist extends 100% coaxially out of UR5e attachment_site
    rh_forearm = hand_spec.body("rh_forearm")
    rh_forearm.quat = [1.0, 0.0, 0.0, 0.0]
    rh_forearm.mass = 0.35
    rh_forearm.inertia = [0.0008, 0.0008, 0.0005]
    for g in list(rh_forearm.geoms):
        hand_spec.delete(g)
    rh_wrist = hand_spec.body("rh_wrist")
    rh_wrist.pos = [0.0, 0.0, 0.028]

    # Add 5 biomimetic ridged silicone fingertip pads + touch sites + palm site directly onto Shadow Hand distal phalanges
    fingertip_defs = [
        ("thumb", "rh_thdistal", [0.0, -0.007, 0.020], [0.0085, 0.0045, 0.010]),
        ("index", "rh_ffdistal", [0.0, -0.006, 0.019], [0.0075, 0.0040, 0.009]),
        ("middle", "rh_mfdistal", [0.0, -0.006, 0.019], [0.0075, 0.0040, 0.009]),
        ("ring", "rh_rfdistal", [0.0, -0.006, 0.019], [0.0075, 0.0040, 0.009]),
        ("little", "rh_lfdistal", [0.0, -0.006, 0.018], [0.0070, 0.0038, 0.0085]),
    ]
    for fname, bname, pos, sz in fingertip_defs:
        distal_body = hand_spec.body(bname)
        pad = distal_body.add_geom(
            name=f"pad_{fname}",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=pos,
            size=sz,
            rgba=[0.08, 0.85, 0.72, 0.92],
            condim=4,
            friction=[1.35, 0.025, 0.006],
        )
        pad.solref = [0.004, 1.0]
        pad.solimp = [0.9, 0.99, 0.0005, 0.5, 2.0]
        distal_body.add_site(
            name=f"touch_site_{fname}",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=pos,
            size=[sz[0] * 1.12, sz[1] * 1.25, sz[2] * 1.12],
            rgba=[0.2, 0.95, 0.8, 0.18],
        )

    # Add wrist eye-in-hand camera + 8xM3 titanium adapter flange screws onto rh_forearm adapter ring
    rh_forearm.add_geom(
        name="bio_wrist_flange",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.012],
        size=[0.038, 0.010],
        rgba=[0.16, 0.22, 0.32, 1.0],
        contype=0,
        conaffinity=0,
    )
    for k in range(8):
        ang = k * (2.0 * math.pi / 8.0)
        rh_forearm.add_geom(
            name=f"wrist_m3_screw_{k+1}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.030 * math.cos(ang), 0.030 * math.sin(ang), 0.021],
            size=[0.0028, 0.0025],
            rgba=[0.92, 0.76, 0.22, 1.0],
            contype=0,
            conaffinity=0,
        )
    # Eye-in-hand close-up camera mounted on the palmar-radial side of the wrist adapter looking toward the fingertips
    rh_forearm.add_geom(
        name="wrist_cam_housing",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.044, 0.022],
        size=[0.016, 0.009, 0.008],
        rgba=[0.09, 0.12, 0.18, 1.0],
        contype=0,
        conaffinity=0,
    )
    rh_forearm.add_camera(
        name="wrist_cam",
        pos=[0.0, -0.052, 0.026],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.42, 0.907],
        fovy=58,
    )

    # Parent world & mobile biomimetic rover base
    parent_xml = """
    <mujoco model="bio_jepa_rover_v1">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <visual>
        <headlight diffuse="0.72 0.75 0.82" ambient="0.32 0.35 0.42" specular="0.42 0.45 0.52"/>
        <global offwidth="960" offheight="540" fovy="44"/>
        <quality shadowsize="2048"/>
      </visual>
      <asset>
        <texture name="sky" type="skybox" builtin="gradient" rgb1="0.07 0.13 0.24" rgb2="0.02 0.04 0.08" width="256" height="256"/>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.11 0.16 0.25" rgb2="0.15 0.22 0.34" width="512" height="512"/>
        <texture name="desk_tex" type="2d" builtin="checker" rgb1="0.20 0.27 0.38" rgb2="0.25 0.33 0.45" width="256" height="256"/>
        <material name="floor_mat" texture="grid" texrepeat="10 10" reflectance="0.18"/>
        <material name="chassis_dark" rgba="0.11 0.15 0.22 1" specular="0.45" shininess="0.35"/>
        <material name="chassis_cyan" rgba="0.10 0.68 0.88 1" specular="0.6" shininess="0.5"/>
        <material name="alu_silver" rgba="0.76 0.80 0.86 1" specular="0.7" shininess="0.6"/>
        <material name="wood_top" texture="desk_tex" texrepeat="14 20" specular="0.22" shininess="0.2"/>
      </asset>
      <worldbody>
        <light pos="0.8 -1.4 2.8" dir="-0.15 0.45 -0.88" diffuse="0.92 0.94 1.0" castshadow="true"/>
        <light pos="1.4 1.5 2.4" dir="-0.45 -0.45 -0.77" diffuse="0.45 0.52 0.65"/>
        <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat"/>

        <!-- Omnidirectional 4-Mecanum Mobile Base -->
        <body name="rover_base" pos="0.0 0.0 0.14">
          <inertial mass="26.0" pos="0 0 0.05" diaginertia="0.85 1.10 1.45"/>
          <joint name="rover_x" type="slide" axis="1 0 0" range="-1.5 1.5" damping="80"/>
          <joint name="rover_y" type="slide" axis="0 1 0" range="-1.5 1.5" damping="80"/>
          <joint name="rover_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="40"/>

          <!-- Lower Chassis & Bumper Ring -->
          <geom name="chassis_core" type="box" pos="0 0 0.04" size="0.27 0.21 0.075" material="chassis_dark"/>
          <geom name="chassis_trim_f" type="box" pos="0.272 0 0.04" size="0.008 0.18 0.025" material="chassis_cyan" contype="0" conaffinity="0"/>
          <geom name="chassis_compute_bay" type="box" pos="-0.08 0 0.135" size="0.14 0.16 0.03" rgba="0.16 0.22 0.32 1"/>
          <!-- Front 3D LiDAR Dome -->
          <geom name="lidar_base" type="cylinder" pos="0.21 0 0.135" size="0.038 0.022" material="alu_silver" contype="0" conaffinity="0"/>
          <geom name="lidar_glass" type="cylinder" pos="0.21 0 0.165" size="0.034 0.018" rgba="0.08 0.78 0.96 0.85" contype="0" conaffinity="0"/>

          <!-- 4 Mecanum Wheels -->
          <geom name="wheel_fl" type="cylinder" pos="0.19 0.225 -0.04" quat="0.7071 0.7071 0 0" size="0.095 0.032" rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0"/>
          <geom name="hub_fl" type="cylinder" pos="0.19 0.258 -0.04" quat="0.7071 0.7071 0 0" size="0.048 0.004" material="chassis_cyan" contype="0" conaffinity="0"/>
          <geom name="wheel_fr" type="cylinder" pos="0.19 -0.225 -0.04" quat="0.7071 0.7071 0 0" size="0.095 0.032" rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0"/>
          <geom name="hub_fr" type="cylinder" pos="0.19 -0.258 -0.04" quat="0.7071 0.7071 0 0" size="0.048 0.004" material="chassis_cyan" contype="0" conaffinity="0"/>
          <geom name="wheel_rl" type="cylinder" pos="-0.19 0.225 -0.04" quat="0.7071 0.7071 0 0" size="0.095 0.032" rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0"/>
          <geom name="hub_rl" type="cylinder" pos="-0.19 0.258 -0.04" quat="0.7071 0.7071 0 0" size="0.048 0.004" material="chassis_cyan" contype="0" conaffinity="0"/>
          <geom name="wheel_rr" type="cylinder" pos="-0.19 -0.225 -0.04" quat="0.7071 0.7071 0 0" size="0.095 0.032" rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0"/>
          <geom name="hub_rr" type="cylinder" pos="-0.19 -0.258 -0.04" quat="0.7071 0.7071 0 0" size="0.048 0.004" material="chassis_cyan" contype="0" conaffinity="0"/>

          <!-- Outer Spine Column -->
          <geom name="spine_outer" type="cylinder" pos="0.02 0 0.27" size="0.068 0.16" material="chassis_dark"/>

          <!-- Telescopic Biomimetic Torso Spine (ergonomic shoulder height ~0.82m matching 0.62m manipulation table) -->
          <body name="spine_torso" pos="0.02 0 0.40">
            <inertial mass="6.5" pos="0 0 0.12" diaginertia="0.12 0.12 0.08"/>
            <joint name="spine_lift" type="slide" axis="0 0 1" range="-0.06 0.24" damping="120"/>
            <geom name="spine_inner" type="cylinder" pos="0 0 0.04" size="0.052 0.15" material="alu_silver" contype="0" conaffinity="0"/>
            <geom name="torso_chest" type="box" pos="0.03 0 0.18" size="0.10 0.13 0.085" material="chassis_dark"/>
            <geom name="torso_badge" type="box" pos="0.132 0 0.19" size="0.004 0.085 0.026" material="chassis_cyan" contype="0" conaffinity="0"/>

            <!-- Shoulder Mounting Pedestal (offset slightly right y=-0.10 like human right shoulder!) -->
            <geom name="arm_pedestal" type="cylinder" pos="0.06 -0.09 0.275" size="0.065 0.015" material="alu_silver" contype="0" conaffinity="0"/>
            <site name="arm_mount_site" pos="0.06 -0.09 0.29" euler="0 0 3.1415926"/>

            <!-- Active Pan-Tilt Foveated Stereo Vision Neck & Head -->
            <body name="neck_pan_link" pos="0.03 0.04 0.28">
              <inertial mass="0.45" pos="0 0 0.05" diaginertia="0.001 0.001 0.001"/>
              <joint name="head_pan" type="hinge" axis="0 0 1" range="-1.4 1.4" damping="1.5"/>
              <geom name="neck_stem" type="cylinder" pos="0 0 0.06" size="0.024 0.06" material="alu_silver" contype="0" conaffinity="0"/>
              <body name="stereo_head" pos="0.02 0 0.13">
                <inertial mass="0.55" pos="0.03 0 0" diaginertia="0.0015 0.0012 0.0015"/>
                <joint name="head_tilt" type="hinge" axis="0 1 0" range="-0.35 1.05" damping="1.5"/>
                <geom name="head_visor" type="box" pos="0.03 0 0" size="0.042 0.095 0.036" material="chassis_dark" contype="0" conaffinity="0"/>
                <geom name="eye_lens_l" type="cylinder" pos="0.073 0.048 0" quat="0.7071 0 0.7071 0" size="0.018 0.006" material="chassis_cyan" contype="0" conaffinity="0"/>
                <geom name="eye_lens_r" type="cylinder" pos="0.073 -0.048 0" quat="0.7071 0 0.7071 0" size="0.018 0.006" material="chassis_cyan" contype="0" conaffinity="0"/>
                <!-- True Biomimetic Left/Right Stereo RGB Cameras (Baseline B = 96.0 mm) + Center Reference -->
                <camera name="eye_cam" pos="0.078 0.0 0.0" xyaxes="0 -1 0 0 0 1" fovy="52"/>
                <camera name="eye_cam_left" pos="0.078 0.048 0.0" xyaxes="0 -1 0 0 0 1" fovy="52"/>
                <camera name="eye_cam_right" pos="0.078 -0.048 0.0" xyaxes="0 -1 0 0 0 1" fovy="52"/>
              </body>
            </body>
          </body>
        </body>

        <!-- Precision Dexterous Manipulation Workbench in front of Bio-JEPA-Rover -->
        <body name="workbench" pos="0.74 0.0 0.0">
          <geom name="table_top" type="box" pos="0 0 0.62" size="0.32 0.48 0.022" material="wood_top" friction="0.9 0.02 0.005"/>
          <geom name="table_leg1" type="cylinder" pos="-0.27 -0.42 0.30" size="0.022 0.30" material="chassis_dark"/>
          <geom name="table_leg2" type="cylinder" pos="0.27 -0.42 0.30" size="0.022 0.30" material="chassis_dark"/>
          <geom name="table_leg3" type="cylinder" pos="-0.27 0.42 0.30" size="0.022 0.30" material="chassis_dark"/>
          <geom name="table_leg4" type="cylinder" pos="0.27 0.42 0.30" size="0.022 0.30" material="chassis_dark"/>

          <!-- Chamfered Peg-in-Hole Socket (world center [0.61, -0.22, 0.662] in prime dexterous reach) -->
          <geom name="socket_ring_1" type="box" pos="-0.13 -0.186 0.662" size="0.036 0.007 0.020" rgba="0.20 0.78 0.56 1"/>
          <geom name="socket_ring_2" type="box" pos="-0.13 -0.254 0.662" size="0.036 0.007 0.020" rgba="0.20 0.78 0.56 1"/>
          <geom name="socket_ring_3" type="box" pos="-0.096 -0.220 0.662" size="0.007 0.027 0.020" rgba="0.20 0.78 0.56 1"/>
          <geom name="socket_ring_4" type="box" pos="-0.164 -0.220 0.662" size="0.007 0.027 0.020" rgba="0.20 0.78 0.56 1"/>
        </body>

        <!-- Manipulable Object 1: Ergonomic 4.0cm Pocket Rubik Cube -->
        <body name="bio_cube" pos="0.61 0.02 0.665">
          <freejoint name="bio_cube_jnt"/>
          <inertial mass="0.075" pos="0 0 0" diaginertia="2.8e-5 2.8e-5 2.8e-5"/>
          <geom name="bio_cube_core" type="box" size="0.020 0.020 0.022" rgba="0.95 0.30 0.34 1" condim="4" friction="1.25 0.02 0.005"/>
          <geom name="cube_face_top" type="box" pos="0 0 0.0215" size="0.016 0.016 0.0015" rgba="0.98 0.82 0.16 1" contype="0" conaffinity="0"/>
          <geom name="cube_face_side" type="box" pos="0 0.0195 0" size="0.016 0.0015 0.018" rgba="0.18 0.72 0.98 1" contype="0" conaffinity="0"/>
        </body>

        <!-- Manipulable Object 2: Precision Marker / Peg for Tripod Pinch & Socket Insertion -->
        <body name="bio_pen" pos="0.60 -0.10 0.690">
          <freejoint name="bio_pen_jnt"/>
          <inertial mass="0.042" pos="0 0 0" diaginertia="2.0e-5 2.0e-5 3.5e-6"/>
          <geom name="bio_pen_body" type="cylinder" size="0.011 0.045" rgba="0.24 0.74 0.98 1" condim="4" friction="1.30 0.02 0.005"/>
          <geom name="bio_pen_cap" type="cylinder" pos="0 0 0.040" size="0.0125 0.009" rgba="0.98 0.56 0.16 1" contype="0" conaffinity="0"/>
        </body>

        <!-- Manipulable Object 3: Fragile Bio-Sphere for Tactile Slip-Reflex Test -->
        <body name="bio_sphere" pos="0.61 0.16 0.662">
          <freejoint name="bio_sphere_jnt"/>
          <inertial mass="0.055" pos="0 0 0" diaginertia="1.8e-5 1.8e-5 1.8e-5"/>
          <geom name="bio_sphere_geom" type="sphere" size="0.019" rgba="0.68 0.45 0.98 1" condim="4" friction="1.20 0.02 0.005"/>
        </body>
      </worldbody>

      <actuator>
        <position name="act_rover_x" joint="rover_x" kp="900" kv="180" ctrlrange="-1.5 1.5" forcerange="-400 400"/>
        <position name="act_rover_y" joint="rover_y" kp="900" kv="180" ctrlrange="-1.5 1.5" forcerange="-400 400"/>
        <position name="act_rover_yaw" joint="rover_yaw" kp="450" kv="90" ctrlrange="-3.14 3.14" forcerange="-200 200"/>
        <position name="act_spine_lift" joint="spine_lift" kp="2200" kv="320" ctrlrange="-0.08 0.24" forcerange="-600 600"/>
        <position name="act_head_pan" joint="head_pan" kp="28" kv="4.5" ctrlrange="-1.4 1.4" forcerange="-15 15"/>
        <position name="act_head_tilt" joint="head_tilt" kp="28" kv="4.5" ctrlrange="-0.35 1.05" forcerange="-15 15"/>
      </actuator>
    </mujoco>
    """
    # Fix duplicate pos attr in socket_wall_s before parsing
    parent_xml = parent_xml.replace(
        '<geom name="socket_wall_s" type="box" pos="-0.06 -0.18 0.662" size="0.030 0.007 0.020" rgba="0.20 0.78 0.56 1" pos="-0.06 -0.18 0.662"/>',
        '',
    ).replace(
        '<geom name="socket_wall_n" type="box" pos="0.06 -0.18 0.662" size="0.030 0.007 0.020" rgba="0.20 0.78 0.56 1"/>',
        '',
    )

    parent_spec = mujoco.MjSpec.from_string(parent_xml)

    # Optional: Dynamically inject user's RGB-to-3D or 3-View-Carved Graspable Rigid Body right onto the workbench!
    if custom_obj_boxes:
        cbody = parent_spec.worldbody.add_body(
            name="custom_rgb_obj",
            pos=[0.61, 0.02, round(0.643 + custom_obj_half_z, 4)],
        )
        cbody.add_freejoint(name="custom_rgb_jnt")
        cbody.mass = 0.068
        cbody.inertia = [2.6e-5, 2.6e-5, 2.6e-5]
        per_box_mass = round(0.068 / max(1, len(custom_obj_boxes)), 5)
        for b_idx, bx in enumerate(custom_obj_boxes):
            g = cbody.add_geom(
                name=f"custom_vox_{b_idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=bx["pos"],
                size=bx["size"],
                rgba=bx["rgba"],
                mass=per_box_mass,
                condim=4,
                friction=[1.35, 0.02, 0.005],
            )
            _ = g
        # Move default bio_cube slightly aside so the newly generated 3D object sits dead-center in the 5-finger grasp zone!
        parent_spec.body("bio_cube").pos = [0.74, 0.30, 0.665]

    # 1. Attach Shadow Hand coaxially onto UR5e's native attachment_site (keeping UR5e's coaxial quat="-1 1 0 0")
    arm_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm_spec.option.impratio = 10.0
    arm_tip_site = arm_spec.site("attachment_site")
    arm_spec.attach(hand_spec, site=arm_tip_site, prefix="sh_")

    # 2. Attach combined Arm+Hand onto Bio-JEPA-Rover torso shoulder pedestal
    rover_mount = parent_spec.site("arm_mount_site")
    parent_spec.attach(arm_spec, site=rover_mount, prefix="arm_")

    # 3. Register 5 Biomimetic Fingertip Mechanoreceptor Touch Sensors + 4 Coupled Tendon Length Sensors
    for fname in ("thumb", "index", "middle", "ring", "little"):
        parent_spec.add_sensor(
            name=f"sens_touch_{fname}",
            type=mujoco.mjtSensor.mjSENS_TOUCH,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"arm_sh_touch_site_{fname}",
        )
    for tcode in ("FFJ0", "MFJ0", "RFJ0", "LFJ0"):
        parent_spec.add_sensor(
            name=f"sens_tendon_{tcode}",
            type=mujoco.mjtSensor.mjSENS_TENDONPOS,
            objtype=mujoco.mjtObj.mjOBJ_TENDON,
            objname=f"arm_sh_rh_{tcode}",
        )

    anatomy_bps: dict[str, dict[str, Any]] = {}
    if inject_anatomy:
        from universal_robot_anatomy import inject_internal_anatomy

        anatomy_bps = inject_internal_anatomy(parent_spec, "bio_rover")

    model = parent_spec.compile()
    # Calibrate 20 Shadow Hand tendon/joint servos to physical Dyneema SK78 stiffness & human clamping force
    hand_suffixes = [
        "WRJ2", "WRJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
        "FFJ4", "FFJ3", "FFJ0", "MFJ4", "MFJ3", "MFJ0",
        "RFJ4", "RFJ3", "RFJ0", "LFJ5", "LFJ4", "LFJ3", "LFJ0",
    ]
    for suf in hand_suffixes:
        aid = model.actuator(f"arm_sh_rh_A_{suf}").id
        model.actuator_gainprm[aid, 0] *= 6.5
        model.actuator_biasprm[aid, 1] *= 6.5
        model.actuator_forcerange[aid] = [-15.0, 15.0]
    if return_xml:
        return model, parent_spec.to_xml()
    if inject_anatomy:
        return model, anatomy_bps
    return model


def build_exploded_joint_and_finger_model() -> mujoco.MjModel:
    """
    Build a true-3D screw-by-screw Exploded Harmonic Joint Actuator + 3-Phalanx Biomimetic Tendon Finger
    for Dimension 1 (Micro Fastener & Assembly Studio).
    Every sub-assembly & individual M3x12 / M2x8 screw has its own slide joint so `explode_ratio` and
    `cross_star_step` animate real 3D assembly in OpenGL!
    """
    screw_bodies_xml = []
    pcd_r = 0.056  # scaled up 2.4x visually for crystal-clear screw-head & hex-socket inspection
    for i in range(8):
        ang = i * (2.0 * math.pi / 8.0)
        sy = pcd_r * math.cos(ang)
        sz = 0.34 + pcd_r * math.sin(ang)
        screw_bodies_xml.append(
            f"""
            <body name="m3_screw_{i+1}" pos="0.105 {sy:.4f} {sz:.4f}">
              <joint name="j_screw_{i+1}" type="slide" axis="1 0 0" range="0 0.38"/>
              <inertial mass="0.01" pos="0 0 0" diaginertia="1e-6 1e-6 1e-6"/>
              <!-- M3x12 Threaded Shaft -->
              <geom name="g_screw_shaft_{i+1}" type="cylinder" pos="-0.016 0 0" quat="0.7071 0 0.7071 0" size="0.0042 0.016" rgba="0.72 0.76 0.82 1"/>
              <!-- ISO 4762 Cylindrical Cap Head -->
              <geom name="g_screw_head_{i+1}" type="cylinder" pos="0.004 0 0" quat="0.7071 0 0.7071 0" size="0.0078 0.005" rgba="0.94 0.78 0.24 1"/>
              <!-- 2.5mm Hex Socket Recess -->
              <geom name="g_screw_hex_{i+1}" type="cylinder" pos="0.0085 0 0" quat="0.7071 0 0.7071 0" size="0.0038 0.0012" rgba="0.10 0.13 0.18 1"/>
            </body>
            """
        )

    # 12 copper stator teeth around X axis at y^2 + (z-0.34)^2
    stator_teeth_xml = []
    for i in range(12):
        ang = i * (2.0 * math.pi / 12.0)
        ty = 0.052 * math.cos(ang)
        tz = 0.052 * math.sin(ang)
        stator_teeth_xml.append(
            f'<geom name="copper_coil_{i+1}" type="cylinder" pos="0 {ty:.4f} {tz:.4f}" quat="0.7071 0 0.7071 0" size="0.0095 0.018" rgba="0.86 0.46 0.18 1"/>'
        )

    # 14 NdFeB rotor magnet poles
    rotor_poles_xml = []
    for i in range(14):
        ang = i * (2.0 * math.pi / 14.0)
        ry = 0.036 * math.cos(ang)
        rz = 0.036 * math.sin(ang)
        col = "0.88 0.22 0.26 1" if i % 2 == 0 else "0.22 0.58 0.92 1"
        rotor_poles_xml.append(
            f'<geom name="magnet_pole_{i+1}" type="box" pos="0 {ry:.4f} {rz:.4f}" size="0.015 0.004 0.005" rgba="{col}"/>'
        )

    xml = f"""
    <mujoco model="bio_exploded_cad_v1">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.005" gravity="0 0 0"/>
      <visual>
        <headlight diffuse="0.78 0.80 0.86" ambient="0.36 0.38 0.45" specular="0.5 0.5 0.55"/>
        <global offwidth="960" offheight="540" fovy="40"/>
      </visual>
      <asset>
        <texture name="sky" type="skybox" builtin="gradient" rgb1="0.06 0.11 0.22" rgb2="0.02 0.04 0.09" width="256" height="256"/>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.09 0.14 0.22" rgb2="0.12 0.18 0.29" width="512" height="512"/>
        <material name="cad_floor" texture="grid" texrepeat="12 12" reflectance="0.22"/>
      </asset>
      <worldbody>
        <light pos="0.4 -1.4 1.8" dir="-0.15 0.55 -0.82" diffuse="0.95 0.96 1.0"/>
        <light pos="-0.8 1.2 1.5" dir="0.35 -0.45 -0.82" diffuse="0.45 0.52 0.68"/>
        <camera name="eye_cam" pos="0.22 -0.82 0.62" xyaxes="0.96 0.28 0 -0.10 0.35 0.93" fovy="42"/>
        <geom name="floor" type="plane" size="4 4 0.1" material="cad_floor"/>

        <!-- ==================== LEFT: INTEGRATED HARMONIC JOINT MODULE ==================== -->
        <!-- 1. Rear Housing + Dual CAN-FD Port -->
        <body name="part_housing" pos="-0.22 0 0.34">
          <joint name="j_housing" type="slide" axis="-1 0 0" range="0 0.35"/>
          <inertial mass="0.2" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_housing_cup" type="cylinder" quat="0.7071 0 0.7071 0" size="0.074 0.022" rgba="0.16 0.21 0.30 1"/>
          <geom name="g_canfd_port" type="box" pos="-0.018 0 0.072" size="0.012 0.018 0.008" rgba="0.12 0.72 0.94 1"/>
        </body>

        <!-- 2. STM32G474 + DRV8323 FOC Ring PCB + 3xM2.5 Brass Standoffs -->
        <body name="part_foc_pcb" pos="-0.17 0 0.34">
          <joint name="j_foc_pcb" type="slide" axis="-1 0 0" range="0 0.28"/>
          <inertial mass="0.08" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_pcb_board" type="cylinder" quat="0.7071 0 0.7071 0" size="0.068 0.004" rgba="0.06 0.46 0.28 1"/>
          <geom name="g_stm32_ic" type="box" pos="0.005 0.028 0.022" size="0.003 0.012 0.012" rgba="0.10 0.12 0.15 1"/>
          <geom name="g_drv8323_ic" type="box" pos="0.005 -0.028 -0.018" size="0.003 0.010 0.010" rgba="0.10 0.12 0.15 1"/>
          <geom name="g_mag_encoder" type="box" pos="0.005 0 0" size="0.0035 0.008 0.008" rgba="0.22 0.78 0.95 1"/>
          <geom name="g_standoff_1" type="cylinder" pos="-0.010 0.054 0" quat="0.7071 0 0.7071 0" size="0.0035 0.008" rgba="0.88 0.72 0.22 1"/>
          <geom name="g_standoff_2" type="cylinder" pos="-0.010 -0.027 0.047" quat="0.7071 0 0.7071 0" size="0.0035 0.008" rgba="0.88 0.72 0.22 1"/>
          <geom name="g_standoff_3" type="cylinder" pos="-0.010 -0.027 -0.047" quat="0.7071 0 0.7071 0" size="0.0035 0.008" rgba="0.88 0.72 0.22 1"/>
        </body>

        <!-- 3. Frameless PMSM 12-Slot Copper Stator -->
        <body name="part_stator" pos="-0.115 0 0.34">
          <joint name="j_stator" type="slide" axis="-1 0 0" range="0 0.18"/>
          <inertial mass="0.25" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_stator_iron" type="cylinder" quat="0.7071 0 0.7071 0" size="0.068 0.016" rgba="0.34 0.39 0.46 1"/>
          {''.join(stator_teeth_xml)}
        </body>

        <!-- 4. 14-Pole NdFeB Rotor + Diametric Encoder Magnet -->
        <body name="part_rotor" pos="-0.065 0 0.34">
          <joint name="j_rotor" type="slide" axis="-1 0 0" range="0 0.09"/>
          <joint name="j_rotor_spin" type="hinge" axis="1 0 0"/>
          <inertial mass="0.14" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_rotor_hub" type="cylinder" quat="0.7071 0 0.7071 0" size="0.033 0.018" rgba="0.72 0.77 0.84 1"/>
          {''.join(rotor_poles_xml)}
        </body>

        <!-- 5. Elliptical Harmonic Wave Generator + 6. Thin-Wall Flexspline Cup -->
        <body name="part_harmonic" pos="-0.005 0 0.34">
          <joint name="j_harmonic" type="slide" axis="1 0 0" range="0 0.06"/>
          <inertial mass="0.18" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_wave_gen" type="ellipsoid" size="0.012 0.041 0.036" rgba="0.92 0.74 0.20 1"/>
          <geom name="g_flexspline" type="cylinder" pos="0.012 0 0" quat="0.7071 0 0.7071 0" size="0.046 0.020" rgba="0.62 0.68 0.78 0.82"/>
        </body>

        <!-- 7. Cross-Roller Bearing & Circular Spline -->
        <body name="part_bearing" pos="0.042 0 0.34">
          <joint name="j_bearing" type="slide" axis="1 0 0" range="0 0.14"/>
          <inertial mass="0.22" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_bearing_outer" type="cylinder" quat="0.7071 0 0.7071 0" size="0.072 0.011" rgba="0.46 0.52 0.60 1"/>
          <geom name="g_bearing_race" type="cylinder" quat="0.7071 0 0.7071 0" size="0.056 0.012" rgba="0.82 0.86 0.90 1"/>
        </body>

        <!-- 8. 7075-T6 Output Flange (PCD 46mm 8-Bolt Circle) -->
        <body name="part_flange" pos="0.082 0 0.34">
          <joint name="j_flange" type="slide" axis="1 0 0" range="0 0.22"/>
          <inertial mass="0.16" pos="0 0 0" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="g_flange_disc" type="cylinder" quat="0.7071 0 0.7071 0" size="0.070 0.009" rgba="0.12 0.64 0.86 1"/>
          <geom name="g_flange_boss" type="cylinder" pos="0.011 0 0" quat="0.7071 0 0.7071 0" size="0.032 0.006" rgba="0.82 0.86 0.92 1"/>
        </body>

        <!-- 9. 8 Individual M3x12 ISO 4762 Socket-Head Cap Screws -->
        {''.join(screw_bodies_xml)}

        <!-- ==================== RIGHT: 3-PHALANX BIOMIMETIC TENDON FINGER (rotated 90deg for clear side profile) ==================== -->
        <body name="finger_base" pos="0.58 0.04 0.20" euler="0 0 -1.15">
          <geom name="g_metacarpal" type="box" pos="0 0 0" size="0.022 0.018 0.040" rgba="0.18 0.24 0.34 1"/>
          <!-- M3 Barrel Tendon Tensioner Nut -->
          <geom name="g_tensioner_nut" type="cylinder" pos="0 -0.024 -0.015" size="0.007 0.016" rgba="0.94 0.76 0.20 1"/>
          <site name="s_ten_origin" pos="0 -0.024 0.005" size="0.004" rgba="0.98 0.8 0.2 1"/>
          <site name="s_ext_origin" pos="0 0.022 0.005" size="0.004" rgba="0.2 0.88 0.98 1"/>

          <!-- MCP Shoulder Screw M2x8 + PEEK Bushing -->
          <body name="pin_mcp" pos="0 0 0.044">
            <joint name="j_pin_mcp" type="slide" axis="1 0 0" range="0 0.14"/>
            <inertial mass="0.005" pos="0 0 0" diaginertia="1e-6 1e-6 1e-6"/>
            <geom name="g_peek_mcp" type="cylinder" quat="0.7071 0 0.7071 0" size="0.0085 0.020" rgba="0.88 0.84 0.72 1"/>
            <geom name="g_pin_mcp_shaft" type="cylinder" pos="0.006 0 0" quat="0.7071 0 0.7071 0" size="0.0052 0.025" rgba="0.78 0.82 0.88 1"/>
            <geom name="g_pin_mcp_head" type="cylinder" pos="0.032 0 0" quat="0.7071 0 0.7071 0" size="0.0088 0.004" rgba="0.94 0.78 0.24 1"/>
          </body>

          <!-- Proximal Phalanx -->
          <body name="f_prox" pos="0 0 0.044">
            <joint name="j_f_mcp" type="hinge" axis="1 0 0" range="-0.1 1.35" damping="0.2"/>
            <inertial mass="0.03" pos="0 0 0.045" diaginertia="1e-5 1e-5 1e-5"/>
            <geom name="g_prox_bone" type="capsule" fromto="0 0 0.008 0 0 0.082" size="0.015" rgba="0.76 0.82 0.90 0.88"/>
            <geom name="g_pulley_mcp" type="cylinder" pos="0 -0.017 0.012" quat="0.7071 0 0.7071 0" size="0.008 0.006" rgba="0.14 0.76 0.94 1"/>
            <site name="s_ten_p1" pos="0 -0.023 0.015" size="0.0035"/>
            <site name="s_ten_p2" pos="0 -0.021 0.076" size="0.0035"/>
            <site name="s_ext_p1" pos="0 0.020 0.045" size="0.0035"/>

            <!-- PIP Shoulder Screw M2x8 + PEEK Bushing -->
            <body name="pin_pip" pos="0 0 0.090">
              <joint name="j_pin_pip" type="slide" axis="1 0 0" range="0 0.14"/>
              <inertial mass="0.005" pos="0 0 0" diaginertia="1e-6 1e-6 1e-6"/>
              <geom name="g_peek_pip" type="cylinder" quat="0.7071 0 0.7071 0" size="0.0078 0.018" rgba="0.88 0.84 0.72 1"/>
              <geom name="g_pin_pip_shaft" type="cylinder" pos="0.006 0 0" quat="0.7071 0 0.7071 0" size="0.0048 0.022" rgba="0.78 0.82 0.88 1"/>
              <geom name="g_pin_pip_head" type="cylinder" pos="0.029 0 0" quat="0.7071 0 0.7071 0" size="0.0082 0.004" rgba="0.94 0.78 0.24 1"/>
            </body>

            <!-- Middle Phalanx -->
            <body name="f_mid" pos="0 0 0.090">
              <joint name="j_f_pip" type="hinge" axis="1 0 0" range="0 1.45" damping="0.15"/>
              <inertial mass="0.02" pos="0 0 0.032" diaginertia="1e-5 1e-5 1e-5"/>
              <geom name="g_mid_bone" type="capsule" fromto="0 0 0.006 0 0 0.058" size="0.0135" rgba="0.76 0.82 0.90 0.88"/>
              <geom name="g_pulley_pip" type="cylinder" pos="0 -0.015 0.010" quat="0.7071 0 0.7071 0" size="0.0075 0.005" rgba="0.14 0.76 0.94 1"/>
              <site name="s_ten_m1" pos="0 -0.020 0.012" size="0.0035"/>
              <site name="s_ten_m2" pos="0 -0.018 0.052" size="0.0035"/>
              <site name="s_ext_m1" pos="0 0.018 0.032" size="0.0035"/>

              <!-- DIP Shoulder Screw M2x8 -->
              <body name="pin_dip" pos="0 0 0.064">
                <joint name="j_pin_dip" type="slide" axis="1 0 0" range="0 0.14"/>
                <inertial mass="0.004" pos="0 0 0" diaginertia="1e-6 1e-6 1e-6"/>
                <geom name="g_pin_dip_shaft" type="cylinder" pos="0.005 0 0" quat="0.7071 0 0.7071 0" size="0.0045 0.020" rgba="0.78 0.82 0.88 1"/>
                <geom name="g_pin_dip_head" type="cylinder" pos="0.026 0 0" quat="0.7071 0 0.7071 0" size="0.0075 0.0038" rgba="0.94 0.78 0.24 1"/>
              </body>

              <!-- Distal Phalanx + Ridged Silicone Tactile Pad -->
              <body name="f_dist" pos="0 0 0.064">
                <joint name="j_f_dip" type="hinge" axis="1 0 0" range="0 1.20" damping="0.12"/>
                <inertial mass="0.015" pos="0 0 0.022" diaginertia="1e-5 1e-5 1e-5"/>
                <geom name="g_dist_bone" type="capsule" fromto="0 0 0.005 0 0 0.038" size="0.012" rgba="0.76 0.82 0.90 0.88"/>
                <geom name="g_tactile_pad" type="ellipsoid" pos="0 -0.009 0.028" size="0.011 0.006 0.016" rgba="0.08 0.88 0.72 0.95"/>
                <site name="s_ten_tip" pos="0 -0.015 0.016" size="0.0035"/>
                <site name="s_ext_tip" pos="0 0.014 0.020" size="0.0035"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>

      <tendon>
        <!-- Visible 3D Gold Dyneema Flexor Tendon Cable -->
        <spatial name="dyneema_flexor" width="0.0028" rgba="0.98 0.78 0.16 1">
          <site site="s_ten_origin"/>
          <site site="s_ten_p1"/>
          <site site="s_ten_p2"/>
          <site site="s_ten_m1"/>
          <site site="s_ten_m2"/>
          <site site="s_ten_tip"/>
        </spatial>
        <!-- Visible 3D Cyan Elastic Extensor Tendon -->
        <spatial name="dyneema_extensor" width="0.0022" rgba="0.16 0.82 0.98 1">
          <site site="s_ext_origin"/>
          <site site="s_ext_p1"/>
          <site site="s_ext_m1"/>
          <site site="s_ext_tip"/>
        </spatial>
        <!-- Anatomical DIP = 0.67 * PIP Coupling -->
        <fixed name="dip_pip_couple">
          <joint joint="j_f_pip" coef="0.67"/>
          <joint joint="j_f_dip" coef="-1.0"/>
        </fixed>
      </tendon>

      <equality>
        <tendon tendon1="dip_pip_couple"/>
      </equality>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)
