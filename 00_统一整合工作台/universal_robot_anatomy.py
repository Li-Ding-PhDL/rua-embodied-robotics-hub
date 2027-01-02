# -*- coding: utf-8 -*-
"""
Universal Robot Internal Structure Injection & Per-Part Interactive Disassembly / Assembly Engine.

Supports ALL live 3D robots in the Studio:
  1. bio_rover        — 自研 57-DOF 仿生轮臂五指机器人 (Bio-JEPA-Rover v1)
  2. g1               — 宇树 Unitree G1 双足人形机器人
  3. h1               — 宇树 Unitree H1 全尺寸双足人形机器人
  4. h1_2             — 宇树 Unitree H1-2 新一代全自由度人形机器人
  5. go2              — 宇树 Unitree Go2 四足机器狗
  6. franka           — Franka Emika Panda 7-DOF 力控机械臂
  7. aloha            — DeepMind ALOHA 14-DOF 双臂协同工作站
  8. cartpole_ppo     — PPO 直线导轨滑车倒立摆
  9. bio_exploded_cad — 螺丝级谐波关节模组 + 三指节仿生肌腱手指微观台

Capabilities:
  - Pre-compile `MjSpec` 3D internal organ injection (zero mass, contype=0/conaffinity=0 so RL/IK physics stay 100% intact):
      * Main AI Compute Board (Jetson Orin / Main Control PCB + CNC Heatsink Fins)
      * 48V High-Rate Lithium Battery Pack + BMS + XT90 Power Bus
      * 6-Axis MEMS IMU & Dual CAN-FD / EtherCAT Spine Hub PCB
      * Optical Stereo RGB-D Dual-CMOS Board / 3D LiDAR Core
      * Per-Joint Internal Drive Stack aligned strictly along each joint's true 3D rotation/slide axis:
          - FOC Servo Ring PCB + Absolute Magnetic Encoder
          - Frameless PMSM Copper-Wound Stator Core (8 radial copper coils + silicon-steel stator)
          - NdFeB Multi-Pole Permanent Magnet Rotor
          - Harmonic Strain-Wave Flexspline / QDD Planetary Sun-Planet Gearset / 4-Stage Spur Gear Train
          - Cross-Roller Output Bearing / Joint Strain-Gauge Torque Sensor + Flange Cap Screws
      * Forearm Dyneema Tendon Capstan Winch Bank / Parallel Gripper Lead-Screw Transmission
  - Runtime per-part independent disassembly (`0.0` assembled <-> `1.0` disassembled), subsystem batch toggle,
    continuous global explosion (`0%..100%`), outer-shell X-Ray transparency (`0%..95%`), step-by-step bottom-up
    assembly wizard (`Step 1..N`), and 3D camera auto-focus + golden highlight inspection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np


# Props / environment bodies that are NOT part of the robot's own anatomy
NON_ROBOT_BODIES = {
    "world",
    "workbench",
    "bio_cube",
    "bio_pen",
    "bio_sphere",
    "custom_rgb_obj",
    "target_marker",
    "red_cube",
    "green_box",
    "blue_cyl",
    "yellow_l",
    "yellow_r",
}

NON_ROBOT_GEOM_PREFIXES = (
    "floor",
    "hub_floor",
    "obs_pillar",
    "tray_",
    "keypad_",
    "key_",
    "green_plate",
    "table",
    "desk_",
    "leg_",
    "socket_",
)


def _quat_from_z_to_vec(axis_vec: Any) -> list[float]:
    """Return [w, x, y, z] unit quaternion rotating local +Z [0,0,1] onto `axis_vec`."""
    v = np.array(axis_vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return [1.0, 0.0, 0.0, 0.0]
    v = v / n
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(z, v), -1.0, 1.0))
    if dot > 0.9999:
        return [1.0, 0.0, 0.0, 0.0]
    if dot < -0.9999:
        return [0.0, 1.0, 0.0, 0.0]
    cross = np.cross(z, v)
    s = math.sqrt((1.0 + dot) * 2.0)
    invs = 1.0 / s
    q = np.array([0.5 * s, cross[0] * invs, cross[1] * invs, cross[2] * invs], dtype=np.float64)
    q /= np.linalg.norm(q)
    return [round(float(x), 6) for x in q]


def _ortho_basis(axis_vec: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal basis (u, v, w) where w is normalized `axis_vec`."""
    w = np.array(axis_vec, dtype=np.float64)
    nw = float(np.linalg.norm(w))
    w = np.array([0.0, 0.0, 1.0]) if nw < 1e-8 else (w / nw)
    ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(w, ref)
    u /= max(1e-9, float(np.linalg.norm(u)))
    v = np.cross(w, u)
    return u, v, w


def _friendly_joint_cn(raw_name: str) -> str:
    """Translate standard robot body/joint identifiers into readable Chinese engineering names."""
    s = raw_name.replace("arm_sh_rh_", "灵巧手_").replace("arm_", "机械臂_")
    mapping = [
        ("left/base_link", "ALOHA 左臂底座核心舱"),
        ("right/base_link", "ALOHA 右臂底座核心舱"),
        ("left/shoulder", "左臂腰转底座"),
        ("left/upper_arm", "左臂大臂俯仰"),
        ("left/upper_forearm", "左臂肘部俯仰"),
        ("left/lower_forearm", "左臂前臂回转"),
        ("left/wrist", "左臂腕部俯仰"),
        ("left/gripper", "左臂腕旋与夹爪"),
        ("right/shoulder", "右臂腰转底座"),
        ("right/upper_arm", "右臂大臂俯仰"),
        ("right/upper_forearm", "右臂肘部俯仰"),
        ("right/lower_forearm", "右臂前臂回转"),
        ("right/wrist", "右臂腕部俯仰"),
        ("right/gripper", "右臂腕旋与夹爪"),
        ("left_hip_pitch", "左髋俯仰"),
        ("left_hip_roll", "左髋侧摆"),
        ("left_hip_yaw", "左髋偏航"),
        ("left_knee", "左膝关节"),
        ("left_ankle_pitch", "左踝俯仰"),
        ("left_ankle_roll", "左踝侧摆"),
        ("left_ankle", "左踝关节"),
        ("right_hip_pitch", "右髋俯仰"),
        ("right_hip_roll", "右髋侧摆"),
        ("right_hip_yaw", "右髋偏航"),
        ("right_knee", "右膝关节"),
        ("right_ankle_pitch", "右踝俯仰"),
        ("right_ankle_roll", "右踝侧摆"),
        ("right_ankle", "右踝关节"),
        ("left_shoulder_pitch", "左肩俯仰"),
        ("left_shoulder_roll", "左肩侧摆"),
        ("left_shoulder_yaw", "左肩回转"),
        ("left_elbow_pitch", "左肘俯仰"),
        ("left_elbow_roll", "左肘回转"),
        ("left_wrist_pitch", "左腕俯仰"),
        ("left_wrist_yaw", "左腕偏航"),
        ("right_shoulder_pitch", "右肩俯仰"),
        ("right_shoulder_roll", "右肩侧摆"),
        ("right_shoulder_yaw", "右肩回转"),
        ("right_elbow_pitch", "右肘俯仰"),
        ("right_elbow_roll", "右肘回转"),
        ("right_wrist_pitch", "右腕俯仰"),
        ("right_wrist_yaw", "右腕偏航"),
        ("torso_link", "腰部旋转躯干"),
        ("pelvis", "骨盆核心承力舱"),
        ("FL_hip", "左前腿侧摆髋(FL_Hip)"),
        ("FL_thigh", "左前大腿俯仰(FL_Thigh)"),
        ("FL_calf", "左前小腿膝驱(FL_Calf)"),
        ("FR_hip", "右前腿侧摆髋(FR_Hip)"),
        ("FR_thigh", "右前大腿俯仰(FR_Thigh)"),
        ("FR_calf", "右前小腿膝驱(FR_Calf)"),
        ("RL_hip", "左后腿侧摆髋(RL_Hip)"),
        ("RL_thigh", "左后大腿俯仰(RL_Thigh)"),
        ("RL_calf", "左后小腿膝驱(RL_Calf)"),
        ("RR_hip", "右后腿侧摆髋(RR_Hip)"),
        ("RR_thigh", "右后大腿俯仰(RR_Thigh)"),
        ("RR_calf", "右后小腿膝驱(RR_Calf)"),
        ("rover_base", "四轮麦轮全向底盘舱"),
        ("spine_torso", "仿生升降脊柱躯干"),
        ("neck_pan_link", "仿生颈部水平云台"),
        ("stereo_head", "96mm双目视觉头舱"),
        ("机械臂_base", "6轴机械臂基座法兰"),
        ("机械臂_shoulder_link", "机械臂肩部回转1轴"),
        ("机械臂_upper_arm_link", "机械臂大臂俯仰2轴"),
        ("机械臂_forearm_link", "机械臂肘部3轴"),
        ("机械臂_wrist_1_link", "机械臂腕部俯仰4轴"),
        ("机械臂_wrist_2_link", "机械臂腕部偏航5轴"),
        ("机械臂_wrist_3_link", "机械臂末端法兰6轴"),
        ("灵巧手_forearm", "五指肌腱前臂驱动舱"),
        ("灵巧手_wrist", "仿生手腕双轴十字关节"),
        ("灵巧手_palm", "仿生掌骨弓与触觉汇流掌心"),
        ("link0", "Franka 底座核心舱(Link0)"),
        ("link1", "Franka 第1轴肩回转(J1)"),
        ("link2", "Franka 第2轴大臂俯仰(J2)"),
        ("link3", "Franka 第3轴上臂回转(J3)"),
        ("link4", "Franka 第4轴肘部屈曲(J4)"),
        ("link5", "Franka 第5轴前臂回转(J5)"),
        ("link6", "Franka 第6轴腕部俯仰(J6)"),
        ("link7", "Franka 第7轴末端法兰(J7)"),
        ("hand", "Franka 平行伺服夹爪座"),
        ("left_finger", "左平行夹爪指"),
        ("right_finger", "右平行夹爪指"),
        ("cart", "直线导轨伺服滑车"),
        ("pole", "倒立摆杆与编码器铰链"),
    ]
    if s == "base":
        return "机器狗主控与电池躯干舱"
    for k, v in mapping:
        if k in s:
            return v
    # Finger phalanges on Shadow Hand / H1-2 dexterous hand
    for prefix, cn in (
        ("灵巧手_th", "拇指"),
        ("灵巧手_ff", "食指"),
        ("灵巧手_mf", "中指"),
        ("灵巧手_rf", "无名指"),
        ("灵巧手_lf", "小指"),
        ("L_thumb", "左手拇指"),
        ("L_index", "左手食指"),
        ("L_middle", "左手中指"),
        ("L_ring", "左手无名指"),
        ("L_pinky", "左手小指"),
        ("R_thumb", "右手拇指"),
        ("R_index", "右手食指"),
        ("R_middle", "右手中指"),
        ("R_ring", "右手无名指"),
        ("R_pinky", "右手小指"),
    ):
        if prefix in s:
            seg = "指节"
            if "metacarpal" in s:
                seg = "掌骨"
            elif "knuckle" in s or "base" in s:
                seg = "掌指座(MCP)"
            elif "proximal" in s:
                seg = "近端指节"
            elif "middle" in s or "intermediate" in s:
                seg = "中端指节"
            elif "distal" in s or "hub" in s:
                seg = "远端触觉指尖"
            return f"{cn}·{seg}"
    return s.replace("_link", "").replace("_", " ")


def _classify_subsystem(scene_id: str, bname: str, is_shell: bool) -> str:
    """Assign clean subsystem category tab/folder for hierarchical parts tree UI."""
    if is_shell:
        return "06_外部护甲壳体与结构连杆"
    bn = bname.lower()
    if any(k in bn for k in ("pelvis", "rover_base", "spine", "torso", "link0", "left/base", "right/base", "cart")) or bn == "base":
        return "01_核心算力主板·动力电池与惯导舱"
    if any(k in bn for k in ("head", "neck", "hand", "palm", "forearm", "gripper", "finger", "th", "ff", "mf", "rf", "lf", "pinky", "thumb", "index")):
        if "upper_forearm" not in bn and "lower_forearm" not in bn and "arm_forearm" not in bn:
            return "05_灵巧手/夹爪传动与双目视觉舱"
    if any(k in bn for k in ("fl_", "rl_", "left_hip", "left_knee", "left_ankle", "left/", "left_shoulder", "left_elbow", "left_wrist")):
        return "02_左侧肢体关节电机与减速器总成"
    if any(k in bn for k in ("fr_", "rr_", "right_hip", "right_knee", "right_ankle", "right/", "right_shoulder", "right_elbow", "right_wrist")):
        return "03_右侧肢体关节电机与减速器总成"
    return "04_主机械臂/中轴谐波与行星驱动模组"


def _add_vis_geom(
    body: Any,
    name: str,
    gtype: Any,
    pos: list[float] | np.ndarray,
    size: list[float],
    rgba: list[float],
    quat: list[float] | None = None,
) -> None:
    kwargs: dict[str, Any] = {
        "name": name,
        "type": gtype,
        "pos": [round(float(x), 5) for x in pos],
        "size": [round(float(x), 5) for x in size],
        "rgba": rgba,
        "contype": 0,
        "conaffinity": 0,
        "mass": 0.0,
        "group": 1,
    }
    if quat is not None:
        kwargs["quat"] = quat
    body.add_geom(**kwargs)


# ==============================================================================
# PRE-COMPILE MJSPEC INTERNAL ORGAN INJECTOR (FOR ALL 8 ROBOTS!)
# ==============================================================================
def inject_internal_anatomy(spec: mujoco.MjSpec, scene_id: str) -> dict[str, dict[str, Any]]:
    """
    Inject realistic 3D internal electronics, battery packs, copper-coil PMSM stators,
    NdFeB rotors, harmonic/planetary reducers, FOC PCBs, sensors, and flange bolts
    into `spec` BEFORE `spec.compile()`.

    Returns `part_ blueprints` mapping `part_id -> metadata + geom_names + explode_dir_local`.
    """
    if scene_id == "bio_exploded_cad":
        return {}

    blueprints: dict[str, dict[str, Any]] = {}
    step_counter = [1]

    def reg_part(
        part_id: str,
        name: str,
        body_name: str,
        category: str,
        geom_names: list[str],
        explode_dir: list[float] | np.ndarray,
        spec_material: str,
        assembly_tip: str,
    ) -> None:
        blueprints[part_id] = {
            "part_id": part_id,
            "name": name,
            "body_name": body_name,
            "category": category,
            "is_shell": False,
            "geom_names": geom_names,
            "explode_dir_local": [round(float(x), 4) for x in explode_dir],
            "spec_material": spec_material,
            "assembly_tip": assembly_tip,
            "step_order": step_counter[0],
        }
        step_counter[0] += 1

    # 1) CORE COMPUTE, BATTERY & IMU BAY INJECTION
    core_cfg = {
        "bio_rover": ("rover_base", [0.02, 0.0, 0.055], 1.15, "Jetson Orin NX 16GB + 18.05M Bio-JEPA 异构算力主板", "48V 20Ah (21700×26) 高倍率动力锂电池包"),
        "g1": ("pelvis", [0.0, 0.0, 0.04], 0.78, "宇树 G1 Jetson Orin NX 核心算力板 + 散热风道", "宇树 G1 快拆式 13S 锂动力电池芯组"),
        "h1": ("pelvis", [0.0, 0.0, 0.08], 1.05, "宇树 H1 双路 Orin AGX + 实时运控主控板", "宇树 H1 864Wh 高压动力锂电池模组"),
        "h1_2": ("torso_link", [0.0, 0.0, 0.14], 1.05, "宇树 H1-2 具身大模型算力主板 + 铝合金均热板", "宇树 H1-2 内置高压动力电池阵列 + BMS"),
        "go2": ("base", [0.01, 0.0, 0.0], 0.85, "宇树 Go2 八核边缘 AI 主控板 + 4D 激光雷达处理核", "Go2 28.8V 8000mAh 腹部快拆动力锂电池包"),
        "franka": ("link0", [-0.02, 0.0, 0.055], 0.72, "Franka FCI 1kHz EtherCAT 实时力控主控板", "48V 直流母线制动能量吸收与滤波电容模组"),
        "aloha": ("left/base_link", [-0.02, 0.0, 0.035], 0.65, "ALOHA USB-RS485 U2D2 双总线通信主控板", "12V 30A 稳压开关电源与过流保护分电板"),
        "cartpole_ppo": ("cart", [0.0, 0.0, 0.0], 0.85, "滑车嵌入式 STM32 + PPO 神经网络推理核心板", "24V 高倍率超级电容瞬态供电模组"),
    }
    if scene_id in core_cfg:
        cb_name, c_ofs, sc, pcb_title, bat_title = core_cfg[scene_id]
        try:
            cbody = spec.body(cb_name)
        except Exception:
            cbody = None
        if cbody is not None:
            ox, oy, oz = c_ofs
            # Part A: Main Compute PCB + SoC + Gold/Cyan CNC Heatsink Fins
            g_pcb = [f"anat_{cb_name}_main_pcb", f"anat_{cb_name}_soc_die", f"anat_{cb_name}_heatsink"]
            _add_vis_geom(cbody, g_pcb[0], mujoco.mjtGeom.mjGEOM_BOX, [ox, oy, oz + 0.022 * sc], [0.062 * sc, 0.048 * sc, 0.0035 * sc], [0.06, 0.50, 0.30, 1.0])
            _add_vis_geom(cbody, g_pcb[1], mujoco.mjtGeom.mjGEOM_BOX, [ox, oy, oz + 0.027 * sc], [0.024 * sc, 0.024 * sc, 0.003 * sc], [0.12, 0.14, 0.18, 1.0])
            _add_vis_geom(cbody, g_pcb[2], mujoco.mjtGeom.mjGEOM_BOX, [ox, oy, oz + 0.034 * sc], [0.038 * sc, 0.034 * sc, 0.005 * sc], [0.14, 0.74, 0.96, 1.0])
            reg_part(
                f"core_compute_{cb_name}",
                f"{_friendly_joint_cn(cb_name)} · {pcb_title}",
                cb_name,
                "01_核心算力主板·动力电池与惯导舱",
                g_pcb,
                [0.0, 0.22 * sc, 0.16 * sc],
                "8层沉金高TG盲埋孔HDI板 + 导热硅脂(6.0 W/m·K) + 6063阳极散热器",
                "四角使用 4×M2.5×8 黄铜隔离柱 + M2.5 内六角螺钉（0.45 N·m）浮地防振安装，PCIe/MIPI 排线扣锁涂硅橡胶防松。",
            )

            # Part B: High-Rate Battery Cell Matrix + BMS + XT90 Connector
            g_bat = [f"anat_{cb_name}_bat_pack", f"anat_{cb_name}_bat_bms", f"anat_{cb_name}_xt90"]
            _add_vis_geom(cbody, g_bat[0], mujoco.mjtGeom.mjGEOM_BOX, [ox - 0.01 * sc, oy, oz - 0.018 * sc], [0.068 * sc, 0.046 * sc, 0.024 * sc], [0.14, 0.42, 0.86, 1.0])
            _add_vis_geom(cbody, g_bat[1], mujoco.mjtGeom.mjGEOM_BOX, [ox - 0.01 * sc, oy, oz + 0.008 * sc], [0.060 * sc, 0.040 * sc, 0.003 * sc], [0.10, 0.62, 0.38, 1.0])
            _add_vis_geom(cbody, g_bat[2], mujoco.mjtGeom.mjGEOM_BOX, [ox + 0.062 * sc, oy + 0.02 * sc, oz - 0.012 * sc], [0.012 * sc, 0.012 * sc, 0.009 * sc], [0.96, 0.72, 0.12, 1.0])
            reg_part(
                f"core_battery_{cb_name}",
                f"{_friendly_joint_cn(cb_name)} · {bat_title}",
                cb_name,
                "01_核心算力主板·动力电池与惯导舱",
                g_bat,
                [-0.22 * sc, -0.18 * sc, -0.06 * sc],
                "三星/索尼 21700 动力电芯组 + 纯镍点焊汇流排 + 主动均衡 BMS + 镀金 XT90 防打火插头",
                "推入底部燕尾电池导槽直至弹簧卡扣咔哒锁死；主母线经预充电阻消除上电浪涌，绝缘耐压测试 >500V DC。",
            )

            # Part C: 6-Axis Industrial MEMS IMU + Dual CAN-FD / EtherCAT Spine Hub
            g_imu = [f"anat_{cb_name}_imu_pcb", f"anat_{cb_name}_imu_can_ic"]
            _add_vis_geom(cbody, g_imu[0], mujoco.mjtGeom.mjGEOM_BOX, [ox + 0.032 * sc, oy, oz + 0.046 * sc], [0.022 * sc, 0.020 * sc, 0.005 * sc], [0.92, 0.36, 0.22, 1.0])
            _add_vis_geom(cbody, g_imu[1], mujoco.mjtGeom.mjGEOM_CYLINDER, [ox + 0.032 * sc, oy, oz + 0.053 * sc], [0.008 * sc, 0.003 * sc, 0.0], [0.88, 0.78, 0.26, 1.0])
            reg_part(
                f"core_imu_{cb_name}",
                f"{_friendly_joint_cn(cb_name)} · 6轴MEMS姿态惯导(IMU)与CAN-FD中枢",
                cb_name,
                "01_核心算力主板·动力电池与惯导舱",
                g_imu,
                [0.18 * sc, 0.0, 0.20 * sc],
                "BMI088 / ADIS16470 六轴陀螺加速度计 + 硅胶减振垫 + 双路 5Mbps CAN-FD 隔离收发器",
                "必须严格对准整机几何质心与前向 +X 基准销孔安装（姿态偏角 <0.2°），硅胶阻尼柱滤除关节 >400Hz 高频谐振。",
            )

    # Extra Bio-Rover Spine Ball-Screw, Stereo Head CMOS PCB & Forearm 12-Channel Tendon Winch Bank
    if scene_id == "bio_rover":
        try:
            sp_body = spec.body("spine_torso")
            g_bs = ["anat_spine_ballscrew", "anat_spine_nut", "anat_spine_rail"]
            _add_vis_geom(sp_body, g_bs[0], mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0, 0.0, 0.06], [0.011, 0.14, 0.0], [0.82, 0.86, 0.92, 1.0])
            _add_vis_geom(sp_body, g_bs[1], mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0, 0.0, 0.02], [0.024, 0.022, 0.0], [0.94, 0.74, 0.18, 1.0])
            _add_vis_geom(sp_body, g_bs[2], mujoco.mjtGeom.mjGEOM_BOX, [-0.032, 0.0, 0.07], [0.010, 0.018, 0.14], [0.36, 0.44, 0.56, 1.0])
            reg_part(
                "bio_spine_ballscrew",
                "仿生升降脊柱 · C5级精密滚珠丝杠与直线导轨副",
                "spine_torso",
                "01_核心算力主板·动力电池与惯导舱",
                g_bs,
                [-0.22, 0.16, 0.08],
                "SFU1204 精密研磨滚珠丝杠(导程4mm) + MGN15 双滑块直线导轨 + 锂基极压润滑脂",
                "丝杠两端角接触轴承背对背预紧消除轴向窜动，导轨基准边贴紧加工台阶，6×M3 螺钉由中间向两端对称锁紧。",
            )
        except Exception:
            pass

        try:
            hd_body = spec.body("stereo_head")
            g_cmos = ["anat_head_cmos_pcb", "anat_head_sensor_l", "anat_head_sensor_r"]
            _add_vis_geom(hd_body, g_cmos[0], mujoco.mjtGeom.mjGEOM_BOX, [0.038, 0.0, 0.0], [0.004, 0.078, 0.024], [0.06, 0.52, 0.32, 1.0])
            _add_vis_geom(hd_body, g_cmos[1], mujoco.mjtGeom.mjGEOM_BOX, [0.045, 0.048, 0.0], [0.004, 0.012, 0.010], [0.94, 0.78, 0.20, 1.0])
            _add_vis_geom(hd_body, g_cmos[2], mujoco.mjtGeom.mjGEOM_BOX, [0.045, -0.048, 0.0], [0.004, 0.012, 0.010], [0.94, 0.78, 0.20, 1.0])
            reg_part(
                "bio_head_stereo_cmos",
                "96mm双目视觉头舱 · 双全局快门RGB感光阵列板(B=96.0mm)",
                "stereo_head",
                "05_灵巧手/夹爪传动与双目视觉舱",
                g_cmos,
                [0.14, 0.0, 0.12],
                "双 OV9782 全局快门 RGB CMOS + 刚性殷钢同轴基准梁(热膨胀极低，保证 StereoSGBM 极线零漂移)",
                "左右 CMOS 感光芯片共面焊接于同一块刚性镀金基板，装配后执行棋盘格双目极线标定（重投影误差 <0.15 px）。",
            )
        except Exception:
            pass

        try:
            fa_body = spec.body("arm_sh_rh_forearm")
            winch_geoms = ["anat_forearm_tendon_pcb"]
            _add_vis_geom(fa_body, winch_geoms[0], mujoco.mjtGeom.mjGEOM_BOX, [0.0, 0.0, 0.09], [0.018, 0.026, 0.062], [0.06, 0.48, 0.30, 1.0])
            for wi in range(6):
                wn = f"anat_tendon_winch_{wi}"
                winch_geoms.append(wn)
                wy = -0.018 if wi % 2 == 0 else 0.018
                wz = 0.045 + (wi // 2) * 0.042
                _add_vis_geom(fa_body, wn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0, wy, wz], [0.011, 0.014, 0.0], [0.88, 0.52, 0.18, 1.0])
            reg_part(
                "bio_forearm_tendon_winches",
                "五指肌腱前臂驱动舱 · 空心杯电机推挽绞盘与张力传感阵列",
                "arm_sh_rh_forearm",
                "05_灵巧手/夹爪传动与双目视觉舱",
                winch_geoms,
                [0.14, -0.14, 0.0],
                "12路空心杯无刷伺服 + POM 螺旋绕线绞盘 + Dyneema 超高分子量聚乙烯肌腱绳 + 悬臂梁张力计",
                "肌腱穿入 PTFE 特氟龙低摩擦导管后在绞盘预绕 2.5 圈，以 M3 张力调节螺母施加 15N 预紧力消除反向回程死区。",
            )
        except Exception:
            pass

    # 2) PER-JOINT INTERNAL ACTUATOR STACK INJECTION ACROSS ALL HINGE / SLIDE JOINTS!
    for body in spec.bodies:
        bname = body.name or ""
        if not bname or bname in NON_ROBOT_BODIES:
            continue
        joints = list(body.joints)
        if not joints:
            continue
        # Pick primary actuated hinge or slide joint on this body
        j_main = None
        for j in joints:
            if j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                j_main = j
                break
        if j_main is None:
            continue

        jname = j_main.name or f"{bname}_jnt"
        # Skip rover planar x/y/yaw virtual odometry joints
        if jname in ("rover_x", "rover_y", "rover_yaw", "spine_lift"):
            continue

        jpos = np.array(j_main.pos, dtype=np.float64)
        jaxis = np.array(j_main.axis, dtype=np.float64)
        u_ax, v_ax, w_ax = _ortho_basis(jaxis)
        q_ax = _quat_from_z_to_vec(w_ax)

        # Determine realistic actuator radius & architecture by robot & joint tier
        bn_low = bname.lower()
        is_finger = any(
            k in bn_low
            for k in ("finger", "knuckle", "proximal", "middle", "distal", "metacarpal", "thumb", "index", "pinky", "ring", "_th", "_ff", "_mf", "_rf", "_lf")
        ) and ("forearm" not in bn_low)

        if is_finger:
            # Compact micro finger/gripper pin-bushing-pulley internal assembly!
            r_j = 0.0065 if "sh_rh" in bn_low or "h1_2" in scene_id else 0.009
            h_j = r_j * 1.1
            g_pin = [f"anat_{bname}_pin", f"anat_{bname}_bushing", f"anat_{bname}_pulley"]
            _add_vis_geom(body, g_pin[0], mujoco.mjtGeom.mjGEOM_CYLINDER, jpos, [r_j * 0.42, h_j * 1.35, 0.0], [0.94, 0.78, 0.22, 1.0], q_ax)
            _add_vis_geom(body, g_pin[1], mujoco.mjtGeom.mjGEOM_CYLINDER, jpos, [r_j * 0.72, h_j * 0.95, 0.0], [0.88, 0.84, 0.70, 1.0], q_ax)
            _add_vis_geom(body, g_pin[2], mujoco.mjtGeom.mjGEOM_CYLINDER, jpos + w_ax * (h_j * 0.4), [r_j * 0.95, h_j * 0.35, 0.0], [0.14, 0.76, 0.94, 1.0], q_ax)
            cn_lbl = _friendly_joint_cn(bname)
            reg_part(
                f"jnt_finger_mech_{bname}",
                f"{cn_lbl} · 台阶轴肩销钉+PEEK轴套+导轮芯",
                bname,
                _classify_subsystem(scene_id, bname, False),
                g_pin,
                (w_ax * 0.085 + u_ax * 0.03).tolist(),
                "304不锈钢 M2×8 H7/g6 台阶销钉 + PEEK 自润滑衬套 + POM 肌腱过桥滑轮",
                "轴肩顶死单侧耳片防止夹死指节；螺纹端仅点 0.2μL 乐泰 222 低强度锁固胶，严禁渗入 PEEK 旋转滑动面。",
            )
            continue

        # Macro limb / arm / quadruped / humanoid / cartpole drive actuator sizing
        if any(k in bn_low for k in ("hip", "knee", "shoulder", "upper_arm", "link1", "link2", "link3", "link4", "thigh")):
            r_j = 0.042 if scene_id in ("h1", "h1_2", "franka", "bio_rover") else 0.034
        elif any(k in bn_low for k in ("ankle", "calf", "elbow", "forearm", "wrist", "link5", "link6", "link7", "gripper")):
            r_j = 0.027 if scene_id != "aloha" else 0.020
        else:
            r_j = 0.028
        if scene_id == "aloha":
            r_j = min(r_j, 0.022)
        h_j = r_j * 0.36
        cn_lbl = _friendly_joint_cn(bname)
        cat = _classify_subsystem(scene_id, bname, False)

        # Tailor internal component titles & materials to the exact robot hardware family
        if scene_id == "franka":
            reducer_title = "谐波柔轮波发生器(1:100) + 应变片关节力矩传感器"
            reducer_mat = "HarmonicDrive 椭圆波发生器/薄壁柔轮 + 十字弹性梁硅应变片力矩盘"
            reducer_tip = "波发生器与转子同轴度 <0.01mm，关节输出端双侧扭矩传感器零点在无负载恒温下执行全桥温漂校准。"
        elif scene_id == "aloha":
            reducer_title = "Dynamixel 4级精密合金正齿轮减速齿系 + 双列轴承舵盘"
            reducer_mat = "渗碳淬火合金钢 1:254 四级正齿轮组 + NMB 双列深沟球输出轴承"
            reducer_tip = "四级齿轮轴销涂抹 Molykote 合成齿轮脂，输出舵盘对准零位刻线后锁紧中心 M2.5 法兰螺钉。"
        elif scene_id in ("g1", "h1", "h1_2", "go2"):
            reducer_title = "宇树 QDD 准直驱行星减速齿轮组 + 交叉滚子轴承 + 法兰螺钉"
            reducer_mat = "20CrMnTi 太阳轮/行星架(减速比 1:6.33~1:9) + 薄壁交叉滚子轴承 + 6×12.9级钛合金螺钉"
            reducer_tip = "3颗行星轮按 120° 均布对齿啮合装配，外圈法兰螺钉按对角星形分两步终拧锁固，确保高动态冲击可逆反驱。"
        elif scene_id == "cartpole_ppo":
            reducer_title = "精密编码器轴承座 + 同步带驱动轮/滚珠滑块芯"
            reducer_mat = "2048线增量式光电码盘 + 铝合金同步带轮 + P5级低摩擦角接触轴承"
            reducer_tip = "编码器联轴器采用柔性膜片消除径向偏摆，确保摆角角速度微分零高频噪声。"
        else:  # bio_rover
            reducer_title = "谐波减速波发生器/柔轮 + 交叉滚子轴承 + 8×M3对角法兰螺钉"
            reducer_mat = "1:100 谐波钢轮/柔轮 + RB交叉滚子轴承 + 8×M3×12(12.9级) + Loctite 243"
            reducer_tip = "严格执行 #1→#5→#3→#7→#2→#6→#4→#8 对角十字两步扭矩拧紧（0.60→1.45 N·m），杜绝柔轮偏心齿隙抖振。"

        # Sub-part 1: FOC Servo Driver Ring PCB + Magnetic Encoder + Copper-Wound Stator Core
        stator_geoms = [f"anat_{bname}_foc_pcb", f"anat_{bname}_stator_core"]
        _add_vis_geom(
            body,
            stator_geoms[0],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            jpos - w_ax * (h_j * 1.15),
            [r_j * 0.90, h_j * 0.22, 0.0],
            [0.06, 0.56, 0.34, 1.0],
            q_ax,
        )
        _add_vis_geom(
            body,
            stator_geoms[1],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            jpos - w_ax * (h_j * 0.35),
            [r_j * 0.88, h_j * 0.52, 0.0],
            [0.28, 0.33, 0.42, 1.0],
            q_ax,
        )
        # 6 radial copper windings around stator circumference
        for ci in range(6):
            ang = ci * (2.0 * math.pi / 6.0)
            c_pos = jpos - w_ax * (h_j * 0.35) + (math.cos(ang) * u_ax + math.sin(ang) * v_ax) * (r_j * 0.72)
            cg_name = f"anat_{bname}_coil_{ci}"
            stator_geoms.append(cg_name)
            _add_vis_geom(body, cg_name, mujoco.mjtGeom.mjGEOM_CYLINDER, c_pos, [r_j * 0.21, h_j * 0.58, 0.0], [0.88, 0.48, 0.16, 1.0], q_ax)

        reg_part(
            f"jnt_stator_pcb_{bname}",
            f"{cn_lbl} · FOC环形驱动板与紫铜绕组定子",
            bname,
            cat,
            stator_geoms,
            (-w_ax * max(0.11, r_j * 3.4) + u_ax * 0.03).tolist(),
            "STM32G474/DSP 25kHz FOC 伺服环板 + 0.2mm 硅钢定子冲片 + H级耐高温无氧紫铜绕组",
            "定子外圆热套压入关节铝壳止口并涂乐泰 680 固持胶；三相 UVW 引线焊盘与 NTC 测温热敏电阻灌封导热硅胶。",
        )

        # Sub-part 2: NdFeB Multi-Pole Permanent Magnet Rotor + Diametric Encoder Magnet
        rotor_geoms = [f"anat_{bname}_rotor_hub", f"anat_{bname}_enc_mag"]
        _add_vis_geom(
            body,
            rotor_geoms[0],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            jpos + w_ax * (h_j * 0.05),
            [r_j * 0.50, h_j * 0.56, 0.0],
            [0.78, 0.83, 0.90, 1.0],
            q_ax,
        )
        _add_vis_geom(
            body,
            rotor_geoms[1],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            jpos - w_ax * (h_j * 0.72),
            [r_j * 0.20, h_j * 0.18, 0.0],
            [0.18, 0.80, 0.96, 1.0],
            q_ax,
        )
        for pi in range(6):
            ang = pi * (2.0 * math.pi / 6.0)
            p_pos = jpos + w_ax * (h_j * 0.05) + (math.cos(ang) * u_ax + math.sin(ang) * v_ax) * (r_j * 0.52)
            pg_name = f"anat_{bname}_pm_{pi}"
            rotor_geoms.append(pg_name)
            p_col = [0.92, 0.24, 0.28, 1.0] if pi % 2 == 0 else [0.22, 0.60, 0.96, 1.0]
            _add_vis_geom(body, pg_name, mujoco.mjtGeom.mjGEOM_SPHERE, p_pos, [r_j * 0.13, 0.0, 0.0], p_col)

        reg_part(
            f"jnt_rotor_{bname}",
            f"{cn_lbl} · 钕铁硼(NdFeB)多极永磁转子芯",
            bname,
            cat,
            rotor_geoms,
            (w_ax * max(0.07, r_j * 2.1) - u_ax * 0.04).tolist(),
            "N52SH 耐150°C钐钴/钕铁硼磁瓦阵列 + 不锈钢防爆护套 + 径向充磁 14/15-bit 编码器磁环",
            "带强磁吸力！须使用非导磁黄铜导向工装同轴缓降推入定子内腔（防止磁吸磕裂磁瓦），气隙均匀度公差 ≤0.05mm。",
        )

        # Sub-part 3: Harmonic / Planetary Reducer + Output Bearing + Flange Cap Bolt Ring
        red_geoms = [f"anat_{bname}_reducer_disc", f"anat_{bname}_flange_ring"]
        _add_vis_geom(
            body,
            red_geoms[0],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            jpos + w_ax * (h_j * 0.72),
            [r_j * 0.76, h_j * 0.36, 0.0],
            [0.92, 0.74, 0.18, 1.0],
            q_ax,
        )
        _add_vis_geom(
            body,
            red_geoms[1],
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            jpos + w_ax * (h_j * 1.22),
            [r_j * 0.92, h_j * 0.20, 0.0],
            [0.14, 0.64, 0.88, 1.0],
            q_ax,
        )
        for bi in range(6):
            ang = bi * (2.0 * math.pi / 6.0)
            b_pos = jpos + w_ax * (h_j * 1.40) + (math.cos(ang) * u_ax + math.sin(ang) * v_ax) * (r_j * 0.72)
            bg_name = f"anat_{bname}_bolt_{bi}"
            red_geoms.append(bg_name)
            _add_vis_geom(body, bg_name, mujoco.mjtGeom.mjGEOM_CYLINDER, b_pos, [r_j * 0.10, h_j * 0.22, 0.0], [0.96, 0.82, 0.24, 1.0], q_ax)

        reg_part(
            f"jnt_reducer_flange_{bname}",
            f"{cn_lbl} · {reducer_title}",
            bname,
            cat,
            red_geoms,
            (w_ax * max(0.15, r_j * 4.4) + v_ax * 0.03).tolist(),
            reducer_mat,
            reducer_tip,
        )

    return blueprints


# ==============================================================================
# POST-COMPILE RUNTIME PER-PART DISASSEMBLY / X-RAY / WIZARD CONTROLLER
# ==============================================================================
@dataclass
class AnatomyPartRuntime:
    part_id: str
    name: str
    category: str
    body_id: int
    body_name: str
    is_shell: bool
    geom_ids: list[int]
    explode_dir_local: np.ndarray
    spec_material: str
    assembly_tip: str
    step_order: int
    target_t: float = 0.0
    cur_t: float = 0.0


class RobotAnatomyRuntime:
    """
    Manages real-time per-part disassembly/reassembly, outer-shell X-Ray translucency,
    global kinematic+internal explosion, step-by-step assembly wizard, and 3D camera focus
    for ANY compiled `MjModel`.
    """

    def __init__(
        self,
        scene_id: str,
        model: mujoco.MjModel,
        blueprints: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.scene_id = scene_id
        self.model = model
        self.blueprints = blueprints or {}

        # Unbind solid-color materials (`mat_texid < 0`) into per-geom `geom_rgba`
        # so EVERY outer shell and internal part has independent alpha & golden highlight glow!
        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            if bid <= 0:
                continue
            matid = int(model.geom_matid[gid])
            if matid >= 0 and np.all(model.mat_texid[matid] < 0):
                model.geom_rgba[gid] = model.mat_rgba[matid]
                model.geom_matid[gid] = -1

        # Hide duplicate raw collision hulls (`contype != 0`) on bodies that ALREADY have dedicated
        # visual meshes (`contype == 0` and not `anat_*`) so collision hulls never block X-Ray view!
        body_has_orig_visual: dict[int, bool] = {}
        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            if bid <= 0:
                continue
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("anat_"):
                continue
            if int(model.geom_contype[gid]) == 0 and int(model.geom_group[gid]) < 3 and float(model.geom_rgba[gid, 3]) > 0.05:
                body_has_orig_visual[bid] = True

        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bid <= 0 or bname in NON_ROBOT_BODIES:
                continue
            if body_has_orig_visual.get(bid, False) and int(model.geom_contype[gid]) != 0:
                model.geom_group[gid] = 3  # Physics still collides 100% identically; hidden from visual viewport

        self.base_body_pos = model.body_pos.copy()
        self.base_geom_pos = model.geom_pos.copy()
        self.base_geom_rgba = model.geom_rgba.copy()
        self.base_mat_rgba = model.mat_rgba.copy() if model.nmat > 0 else np.zeros((0, 4))

        self.parts: list[AnatomyPartRuntime] = []
        self.parts_by_id: dict[str, AnatomyPartRuntime] = {}

        # Controls
        self.global_explode: float = 0.0      # 0.0 .. 1.0
        self.xray_ratio: float = 0.0          # 0.0 (opaque shells) .. 0.96 (transparent glass)
        self.stand_freeze: bool = False       # Static ergonomic inspection stand vs live dynamic running
        self.selected_part_id: str | None = None
        self.wizard_playing: bool = False
        self.wizard_cursor: int = 0
        self.wizard_tick: float = 0.0

        self._build_parts_registry()

    def _build_parts_registry(self) -> None:
        m = self.model
        claimed_gids: set[int] = set()

        if self.scene_id == "bio_exploded_cad":
            self._register_micro_cad_bench_parts(claimed_gids)
            return

        # 1) Register all injected internal organs first (innermost assembly steps 1..K)
        for pid, bp in sorted(self.blueprints.items(), key=lambda kv: kv[1]["step_order"]):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bp["body_name"])
            if bid <= 0:
                continue
            gids: list[int] = []
            for gn in bp["geom_names"]:
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
                if gid >= 0:
                    gids.append(gid)
                    claimed_gids.add(gid)
            if not gids:
                continue
            p = AnatomyPartRuntime(
                part_id=pid,
                name=bp["name"],
                category=bp["category"],
                body_id=bid,
                body_name=bp["body_name"],
                is_shell=False,
                geom_ids=gids,
                explode_dir_local=np.array(bp["explode_dir_local"], dtype=np.float64),
                spec_material=bp["spec_material"],
                assembly_tip=bp["assembly_tip"],
                step_order=len(self.parts) + 1,
            )
            self.parts.append(p)
            self.parts_by_id[pid] = p

        # 2) Register EVERY body's outer structural shell / link housing as final assembly steps (K+1..N)
        for bid in range(1, m.nbody):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            if bname in NON_ROBOT_BODIES:
                continue
            shell_gids: list[int] = []
            for gid in range(m.ngeom):
                if int(m.geom_bodyid[gid]) != bid or gid in claimed_gids:
                    continue
                if int(m.geom_group[gid]) >= 3:
                    continue
                gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                if any(gname.startswith(pfx) for pfx in NON_ROBOT_GEOM_PREFIXES):
                    continue
                if float(self.base_geom_rgba[gid, 3]) <= 0.02:
                    continue
                shell_gids.append(gid)
                claimed_gids.add(gid)

            if not shell_gids:
                continue

            # Compute clean outward peel direction so outer shell lifts off the internal organs without blocking them
            bpos = self.base_body_pos[bid].copy()
            if abs(bpos[1]) > 0.03:
                peel = np.array([0.05, math.copysign(0.17, bpos[1]), 0.08], dtype=np.float64)
            elif "left" in bname.lower() or bname.startswith(("FL_", "RL_", "L_")):
                peel = np.array([0.04, 0.17, 0.08], dtype=np.float64)
            elif "right" in bname.lower() or bname.startswith(("FR_", "RR_", "R_")):
                peel = np.array([0.04, -0.17, 0.08], dtype=np.float64)
            else:
                peel = np.array([-0.14, 0.13, 0.12], dtype=np.float64)

            cn_lbl = _friendly_joint_cn(bname)
            pid = f"shell_{bname}"
            p = AnatomyPartRuntime(
                part_id=pid,
                name=f"{cn_lbl} · 外护甲壳体与承力骨架",
                category="06_外部护甲壳体与结构连杆",
                body_id=bid,
                body_name=bname,
                is_shell=True,
                geom_ids=shell_gids,
                explode_dir_local=peel,
                spec_material="航空级 7075-T6 CNC 铝合金骨架 + 碳纤增强尼龙(PA12-CF)轻量化防护壳",
                assembly_tip="在内部电机、减速器、驱动板与线束完成通电自检后合拢外护甲，注意避让关节走线槽防挤压，锁紧沉头外护板螺钉。",
                step_order=len(self.parts) + 1,
            )
            self.parts.append(p)
            self.parts_by_id[pid] = p

    def _register_micro_cad_bench_parts(self, claimed_gids: set[int]) -> None:
        """Register all 21 individual bodies of the micro screw-level harmonic + finger CAD bench."""
        m = self.model
        micro_meta = [
            ("part_housing", "谐波关节后壳体 + 双CAN-FD接口座", "01_谐波一体化关节模组", [-0.26, 0.0, 0.0], "7075-T6 铝合金阳极氧化壳体", "底座固定基准件，尾部预留双路 5Mbps CAN-FD 航空插头与菊花链走线腔。"),
            ("part_foc_pcb", "STM32G474+DRV8323 环形FOC伺服板", "01_谐波一体化关节模组", [-0.20, 0.0, 0.0], "4层沉金 PCB + 3×M2.5 黄铜隔离柱", "锁紧于后壳 3 颗黄铜隔离柱（0.45 N·m），板载霍尔/磁编芯片正对转子尾部磁环中心。"),
            ("part_stator", "12槽无框力矩电机紫铜绕组定子", "01_谐波一体化关节模组", [-0.13, 0.0, 0.0], "0.2mm 硅钢冲片 + 12槽无氧紫铜线圈", "过盈热套压入铝合金外亮内腔并涂抹乐泰 680 固持胶。"),
            ("part_rotor", "14极钕铁硼(NdFeB)内转子总成", "01_谐波一体化关节模组", [-0.06, 0.0, 0.0], "N52SH 永磁磁瓦 + 动平衡不锈钢转子毂", "用非导磁导向套缓慢同轴推入定子内腔，严防强磁吸偏磕碰。"),
            ("part_harmonic", "谐波椭圆波发生器 + 薄壁杯形柔轮", "01_谐波一体化关节模组", [0.06, 0.0, 0.0], "椭圆凸轮柔性轴承 + 40CrNiMoA 薄壁柔轮", "波发生器装入柔轮开口端，涂抹谐波专用 SK-1A 低启动力矩润滑脂。"),
            ("part_bearing", "高刚性交叉滚子轴承 + 刚轮齿圈", "01_谐波一体化关节模组", [0.13, 0.0, 0.0], "球墨铸铁刚轮 + 精密正交圆柱滚子轴承", "与柔轮外齿精密啮合，承受关节倾覆弯矩。"),
            ("part_flange", "7075-T6 输出端法兰盘 (PCD 46mm)", "01_谐波一体化关节模组", [0.20, 0.0, 0.0], "7075-T6 铝合金 + H7 中心止口定位凸台", "对准交叉滚子轴承内圈止口与 8 孔螺钉相位。"),
        ]
        for bname, title, cat, edir, mat, tip in micro_meta:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid > 0:
                gids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid]
                p = AnatomyPartRuntime(bname, title, cat, bid, bname, False, gids, np.array(edir), mat, tip, len(self.parts) + 1)
                self.parts.append(p)
                self.parts_by_id[p.part_id] = p

        for si in range(1, 9):
            bname = f"m3_screw_{si}"
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid > 0:
                gids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid]
                p = AnatomyPartRuntime(
                    bname,
                    f"法兰紧固螺钉 #{si} (M3×12 ISO 4762 12.9级)",
                    "02_8×M3法兰对角十字螺钉组",
                    bid,
                    bname,
                    False,
                    gids,
                    np.array([0.16, 0.0, 0.0]),
                    "12.9级合金钢发黑内六角 + 乐泰 Loctite 243 螺纹胶",
                    "按 #1→#5→#3→#7→#2→#6→#4→#8 对角星形序分初拧 0.60 N·m、终拧 1.45 N·m 两步锁死。",
                    len(self.parts) + 1,
                )
                self.parts.append(p)
                self.parts_by_id[p.part_id] = p

        finger_meta = [
            ("finger_base", "掌骨基座 + M3肌腱张力调节桶螺母", "03_三指节仿生肌腱手指总成", [-0.10, 0.0, -0.06], "PA12-CF 掌骨座 + 黄铜张力螺母", "锚定屈/伸双路 Dyneema 肌腱起点，旋转桶螺母调节 15N 预张力。"),
            ("pin_mcp", "掌指关节(MCP) M2×8 台阶销钉 + PEEK轴套", "03_三指节仿生肌腱手指总成", [0.13, 0.0, 0.0], "304不锈钢轴肩螺钉 + PEEK 衬套", "穿入掌骨与近端指节铰链孔，0.35 N·m 顶紧轴肩。"),
            ("f_prox", "近端指节骨骼 + MCP特氟龙肌腱导轮", "03_三指节仿生肌腱手指总成", [0.0, -0.08, 0.04], "碳纤尼龙指骨 + POM 滑轮", "引导腹侧屈肌腱恒定力臂绕过 MCP 关节中心。"),
            ("pin_pip", "近端指间(PIP) M2×8 台阶销钉 + PEEK轴套", "03_三指节仿生肌腱手指总成", [0.13, 0.0, 0.0], "304不锈钢轴肩螺钉 + PEEK 衬套", "铰接近端与中端指节，零轴向夹滞。"),
            ("f_mid", "中端指节骨骼 + PIP耦合导轮", "03_三指节仿生肌腱手指总成", [0.0, -0.08, 0.08], "碳纤尼龙中指骨 + 过桥滑轮", "实现 θ_DIP ≈ 0.67·θ_PIP 人手解剖腱膜欠驱动包络耦合。"),
            ("pin_dip", "远端指间(DIP) M2×8 台阶轴肩销钉", "03_三指节仿生肌腱手指总成", [0.13, 0.0, 0.0], "304不锈钢精密台阶销", "锁固远端指尖铰链。"),
            ("f_dist", "远端指尖骨骼 + 0.5mm微棱硅胶触觉指腹", "03_三指节仿生肌腱手指总成", [0.0, -0.08, 0.12], "邵氏 25A 液态硅胶包胶 + 压阻触觉阵列", "模拟人类指纹乳突脊（μ=1.35）与 1kHz 切向微滑移神经反射。"),
        ]
        for bname, title, cat, edir, mat, tip in finger_meta:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid > 0:
                gids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid]
                p = AnatomyPartRuntime(bname, title, cat, bid, bname, False, gids, np.array(edir), mat, tip, len(self.parts) + 1)
                self.parts.append(p)
                self.parts_by_id[p.part_id] = p

    # ------------------ Interactive Control Actions ------------------
    def apply_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        focus_pid: str | None = None
        if "global_explode" in cmd:
            val = float(np.clip(cmd["global_explode"], 0.0, 1.0))
            self.global_explode = val
            self.wizard_playing = False
            for p in self.parts:
                p.target_t = val
            if val > 0.04:
                self.stand_freeze = True
                if self.xray_ratio < 0.35:
                    self.xray_ratio = 0.38
            elif val == 0.0:
                self.stand_freeze = False

        if "xray_ratio" in cmd:
            self.xray_ratio = float(np.clip(cmd["xray_ratio"], 0.0, 0.96))

        if "stand_freeze" in cmd:
            self.stand_freeze = bool(cmd["stand_freeze"])

        if "toggle_part" in cmd:
            pid = str(cmd["toggle_part"])
            p = self.parts_by_id.get(pid)
            if p is not None:
                self.wizard_playing = False
                want = cmd.get("disassembled")
                if want is None:
                    p.target_t = 0.0 if p.target_t > 0.5 else 1.0
                else:
                    p.target_t = 1.0 if bool(want) else 0.0
                self.selected_part_id = pid
                focus_pid = pid
                # Auto-enable mild X-ray if user pulls out an internal organ while shells are opaque!
                if not p.is_shell and p.target_t > 0.5 and self.xray_ratio < 0.45:
                    self.xray_ratio = 0.58

        if "select_part" in cmd:
            pid = str(cmd["select_part"])
            if pid in self.parts_by_id:
                self.selected_part_id = pid
                focus_pid = pid
                if not self.parts_by_id[pid].is_shell and self.xray_ratio < 0.45:
                    self.xray_ratio = 0.58

        if "category_action" in cmd and isinstance(cmd["category_action"], dict):
            ca = cmd["category_action"]
            cat = str(ca.get("category", ""))
            dis = bool(ca.get("disassembled", True))
            self.wizard_playing = False
            for p in self.parts:
                if p.category == cat:
                    p.target_t = 1.0 if dis else 0.0
            if dis and "06_" not in cat and self.xray_ratio < 0.45:
                self.xray_ratio = 0.55

        if cmd.get("disassemble_all"):
            self.wizard_playing = False
            self.global_explode = 1.0
            self.stand_freeze = True
            self.xray_ratio = max(self.xray_ratio, 0.42)
            for p in self.parts:
                p.target_t = 1.0
            self.wizard_cursor = 0

        if cmd.get("assemble_all"):
            self.wizard_playing = False
            self.global_explode = 0.0
            self.stand_freeze = False
            self.selected_part_id = None
            for p in self.parts:
                p.target_t = 0.0
            self.wizard_cursor = len(self.parts)

        if cmd.get("start_assembly_wizard"):
            # Start 100% disassembled, then assemble bottom-up Part #1 -> Part #N!
            self.stand_freeze = True
            self.xray_ratio = 0.48
            self.global_explode = 1.0
            for p in self.parts:
                p.target_t = 1.0
                p.cur_t = 1.0
            self.wizard_cursor = 0
            self.wizard_tick = 0.0
            self.wizard_playing = True
            if self.parts:
                self.selected_part_id = self.parts[0].part_id

        if cmd.get("stop_wizard"):
            self.wizard_playing = False

        if "wizard_step_delta" in cmd:
            delta = int(cmd["wizard_step_delta"])
            self.wizard_playing = False
            self.stand_freeze = True
            if self.xray_ratio < 0.40:
                self.xray_ratio = 0.48
            self.wizard_cursor = int(np.clip(self.wizard_cursor + delta, 0, len(self.parts)))
            for idx, p in enumerate(self.parts):
                p.target_t = 0.0 if idx < self.wizard_cursor else 1.0
            if 0 < self.wizard_cursor <= len(self.parts):
                active_p = self.parts[self.wizard_cursor - 1]
                self.selected_part_id = active_p.part_id
                focus_pid = active_p.part_id
            elif self.wizard_cursor == 0 and self.parts:
                self.selected_part_id = self.parts[0].part_id

        return {"focus_part_id": focus_pid}

    def step_visual_transforms(self, data: mujoco.MjData, dt: float = 0.04) -> tuple[float, list[float] | None]:
        """
        Smoothly interpolate every part's disassembly offset, apply outer-shell X-Ray transparency
        & selected-part golden highlight, and update `MjModel`/`MjData` kinematics cleanly.
        Returns `(assembled_pct, wizard_focus_world_xyz_or_None)`.
        """
        m = self.model
        wiz_focus_xyz: list[float] | None = None

        # 1) Advance automatic bottom-up assembly wizard if playing
        if self.wizard_playing and self.parts:
            self.wizard_tick += dt
            interval = max(0.28, min(0.65, 14.0 / max(1, len(self.parts))))
            if self.wizard_tick >= interval:
                self.wizard_tick = 0.0
                if self.wizard_cursor < len(self.parts):
                    p_now = self.parts[self.wizard_cursor]
                    p_now.target_t = 0.0
                    self.selected_part_id = p_now.part_id
                    self.wizard_cursor += 1
                    # Smoothly shrink global kinematic gap as assembly progresses
                    prog = self.wizard_cursor / float(len(self.parts))
                    self.global_explode = round(max(0.0, 1.0 - prog), 3)
                    wiz_focus_xyz = self.get_part_world_center(data, p_now.part_id)
                else:
                    self.wizard_playing = False
                    self.global_explode = 0.0
                    self.xray_ratio = 0.25

        # 2) Kinematic body separation ONLY when `stand_freeze` is active (capped per link so tall arms stay in frame!)
        if self.stand_freeze and self.scene_id != "bio_exploded_cad":
            mean_dis = float(np.mean([p.cur_t for p in self.parts])) if self.parts else 0.0
            body_sep = max(self.global_explode, mean_dis * 0.75) * 0.28
            for bid in range(2, m.nbody):
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                if bname in NON_ROBOT_BODIES:
                    continue
                parent_id = int(m.body_parentid[bid])
                if parent_id <= 0:
                    continue
                delta = np.clip(self.base_body_pos[bid] * body_sep, -0.09, 0.09)
                m.body_pos[bid] = self.base_body_pos[bid] + delta
        else:
            m.body_pos[:] = self.base_body_pos

        # 3) Per-part smooth slide & RGBA X-Ray / Golden Selection Highlight
        pulse = 0.5 + 0.5 * math.sin(time_phase() * 7.0)
        assembled_cnt = 0
        for p in self.parts:
            p.cur_t += (p.target_t - p.cur_t) * 0.26
            if abs(p.target_t - p.cur_t) < 0.004:
                p.cur_t = p.target_t
            if p.cur_t < 0.15:
                assembled_cnt += 1

            is_sel = p.part_id == self.selected_part_id
            # For bio_exploded_cad, slide joints also exist; offset geom_pos directly for universal behavior
            offset = p.explode_dir_local * p.cur_t
            can_move_geom = self.stand_freeze or not p.is_shell

            for gid in p.geom_ids:
                if can_move_geom or int(m.geom_contype[gid]) == 0:
                    m.geom_pos[gid] = self.base_geom_pos[gid] + offset
                else:
                    m.geom_pos[gid] = self.base_geom_pos[gid]

                base_col = self.base_geom_rgba[gid].copy()
                if is_sel:
                    # Vivid golden-cyan pulsing inspection highlight!
                    hl = np.array([1.0, 0.84, 0.20, 1.0], dtype=np.float32)
                    m.geom_rgba[gid, :3] = (1.0 - 0.55 * pulse) * base_col[:3] + (0.55 * pulse) * hl[:3]
                    m.geom_rgba[gid, 3] = 1.0 if not p.is_shell else max(0.55, 1.0 - self.xray_ratio * 0.5)
                elif p.is_shell:
                    alpha = base_col[3] * (1.0 - self.xray_ratio)
                    # If an individual shell itself is disassembled/peeled off, keep it slightly visible as ghost cover
                    if p.cur_t > 0.25 and alpha < 0.18 and self.xray_ratio < 0.90:
                        alpha = 0.22
                    m.geom_rgba[gid, :3] = base_col[:3]
                    m.geom_rgba[gid, 3] = float(np.clip(alpha, 0.02, 1.0))
                else:
                    m.geom_rgba[gid] = base_col

        if self.stand_freeze:
            data.qvel[:] = 0.0
            mujoco.mj_forward(m, data)
        else:
            mujoco.mj_kinematics(m, data)

        pct = round(100.0 * assembled_cnt / max(1, len(self.parts)), 1)
        return pct, wiz_focus_xyz

    def get_part_world_center(self, data: mujoco.MjData, part_id: str) -> list[float] | None:
        p = self.parts_by_id.get(part_id)
        if p is None:
            return None
        if p.geom_ids:
            pts = np.array([data.geom_xpos[gid] for gid in p.geom_ids], dtype=np.float64)
            c = pts.mean(axis=0)
            return [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]
        c = data.xpos[p.body_id]
        return [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4)]

    def get_recommended_zoom_dist(self, part_id: str) -> float:
        p = self.parts_by_id.get(part_id)
        if p is None:
            return 0.8
        radii = [float(self.model.geom_rbound[gid]) for gid in p.geom_ids if float(self.model.geom_rbound[gid]) < 2.0]
        r_max = max(radii) if radii else 0.06
        return float(np.clip(r_max * 5.2 + 0.18, 0.24, 1.45))

    def get_catalog_payload(self) -> dict[str, Any]:
        """Full parts tree metadata for the active robot (fetched when scene switches or user clicks)."""
        internal_cnt = sum(1 for p in self.parts if not p.is_shell)
        shell_cnt = sum(1 for p in self.parts if p.is_shell)
        return {
            "scene_id": self.scene_id,
            "total_parts": len(self.parts),
            "internal_parts": internal_cnt,
            "shell_parts": shell_cnt,
            "global_explode": round(self.global_explode, 3),
            "xray_ratio": round(self.xray_ratio, 3),
            "stand_freeze": self.stand_freeze,
            "wizard_playing": self.wizard_playing,
            "wizard_cursor": self.wizard_cursor,
            "selected_part_id": self.selected_part_id,
            "parts": [
                {
                    "part_id": p.part_id,
                    "name": p.name,
                    "category": p.category,
                    "body_name": p.body_name,
                    "is_shell": p.is_shell,
                    "step_order": p.step_order,
                    "disassembled": p.target_t > 0.5,
                    "progress": round(p.cur_t, 2),
                    "spec_material": p.spec_material,
                    "assembly_tip": p.assembly_tip,
                }
                for p in self.parts
            ],
        }

    def get_light_telemetry(self) -> dict[str, Any]:
        """Compact 450ms telemetry summary for live progress bar & part state sync."""
        dis_ids = [p.part_id for p in self.parts if p.target_t > 0.5]
        assembled_cnt = len(self.parts) - len(dis_ids)
        cur_step_part = None
        if 0 < self.wizard_cursor <= len(self.parts):
            cp = self.parts[self.wizard_cursor - 1]
            cur_step_part = f"[{cp.step_order}/{len(self.parts)}] {cp.name}"
        return {
            "scene_id": self.scene_id,
            "total_parts": len(self.parts),
            "assembled_count": assembled_cnt,
            "assembled_pct": round(100.0 * assembled_cnt / max(1, len(self.parts)), 1),
            "global_explode": round(self.global_explode, 2),
            "xray_ratio": round(self.xray_ratio, 2),
            "stand_freeze": self.stand_freeze,
            "wizard_playing": self.wizard_playing,
            "wizard_cursor": self.wizard_cursor,
            "wizard_step_label": cur_step_part,
            "selected_part_id": self.selected_part_id,
            "disassembled_ids": dis_ids,
        }


_T0 = 0.0


def time_phase() -> float:
    import time

    global _T0
    now = time.perf_counter()
    if _T0 == 0.0:
        _T0 = now
    return now - _T0
