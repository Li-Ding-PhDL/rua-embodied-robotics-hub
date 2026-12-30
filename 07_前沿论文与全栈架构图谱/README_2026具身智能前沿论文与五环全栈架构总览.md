# 2026–2027 具身智能前沿论文、跨时间尺度硬件参考与五环全栈造机器人图谱

> 归档日期：2026-12-30  
> 目录位置：`%USERPROFILE%\Desktop\具身智能\07_前沿论文与全栈架构图谱`  
> 说明：本目录将收集的 **8 张高清硬件架构图、全栈五环图谱及 2026 年底最新 RUA / 跨本体论文资料** 全部结构化归档至 `assets/`，并与本目录 `00_统一整合工作台 (http://127.0.0.1:8790)` 中的实装功能逐一映射。

---

## 一、 跨时间尺度机电架构：从 `1 Hz` RUA 语义规划到 `20 kHz` FOC 电流环

参考原图：[`assets/01_Gemini_Robotics_FOC关节与跨尺度时延阶梯.jpg`](./assets/01_Gemini_Robotics_FOC关节与跨尺度时延阶梯.jpg)

### 1. 关节执行器内部结构（Three-phase 48V FOC Drive）
- **功率级**：`6 × MOSFET` 三相桥驱动 `48 V` 母线，`20 kHz` PWM 斩波（周期 `0.05 ms`），配合 `12 槽定子 + 14 极转子` 与鳍片铝壳散热。
- **传感与力矩环**：`14-bit` 磁/光编码器环，**`1 kHz`（`1 ms`）力矩闭环**，通过双路 **`CAN-FD`（`5 Mbit/s`）** 实时上报关节状态。

### 2. 板载全接口总线拓扑（Interface Map）

| 接口编号 | 传感器 / 执行器 | 物理总线协议 | 通信带宽 / 速率 | 对应工作台 / 真机模块 |
|---|---|---|---|---|
| **J1** | `Cameras ×3`（头部/腕部多目相机） | `MIPI CSI-2 ×4`（或桌面 `USB 3.2`） | `2.5 Gbit/s/lane` | 右上角 **第一视角 RGB-D 双目测距流** |
| **J2** | `IMU 6-axis`（六轴惯导） | `SPI` | `10 MHz` (`1 kHz` ODR) | `G1 / H1 / Go2` 机身姿态四元数与横滚平衡 |
| **J3** | `Wrist F/T ×2`（六维腕力传感器） | `EtherCAT` | `100 Mbit/s` | 接触力觉反馈 |
| **J4** | `Joints ×14`（双臂/全身主体关节） | `CAN-FD ×2` | `5 Mbit/s` | **ALOHA 14-DOF 双臂 / 宇树 12-DOF 全身关节** |
| **J5** | `Grippers ×2`（末端夹爪） | `RS-485`（或飞特 `TTL 1Mbps`） | `3 Mbit/s` | `set_gripper('open' / 'close')` 原语 |
| **J6** | `Planner link`（算力大脑链路） | `10GbE` / 本地 PCIe 直连 | `10 Gbit/s` | 本机 **RTX A6000 (48GB)** 零网延直连 |

### 3. 跨时间尺度时延阶梯（Rate Ladder：`1 Hz → 20 kHz`）与本机 RTX A6000 实测对标

| 控制层级 | 设定频率 / 周期预算 | 参考指标（Gemini / Lento / RUA-R1） | 本机 RTX A6000 实测表现 |
|---|---|---|---|
| **L5 高层任务大脑（RUA Planner）** | `0.5 ~ 2 Hz` (`500 ~ 1000 ms`) | 云端 GPT-6 单步 `11.1 s`（总耗时 `207.3 s`）；**本地 Lento 1.0 单步 `0.89 s`**；**本地 RUA-R1 总耗时 `67.5 s`（快 3.1 倍）** | 本地自然语言 → Min-ARI 五原语编译 **`< 1 ms`**；48GB 显存可原生单卡加载 27B RUA 模型 |
| **L4 双目视觉感知（Camera RGB-D）** | `30 FPS` (`33.3 ms`) | `< 160 ms` 主干视觉响应 | MuJoCo 4.2 OpenGL 米制深度测距 + 目标尺寸分割 **`~4.2 ms`** |
| **L3 动作块策略（VLA / RL Policy）** | `50 Hz` (`20 ms`) | VLA 端到端动作块 `~250 ms`，步进间隔 `20 ms` | 本机 PyTorch CUDA 策略推理 **`0.288 ~ 0.431 ms`**（仅占 20ms 预算的 2%） |
| **L2 运动学逆解与关节力矩环（Torque/IK）** | `500 Hz ~ 1 kHz` (`1 ~ 2 ms`) | `1 ms` 边缘设定点与关节力矩闭环 | DLS 雅可比逆解 + PD 力控步进 **`0.045 ms/step`**（纯仿真吞吐 `22,359 Hz`） |
| **L1 电机 FOC 电流环（PWM Current）** | `20 kHz` (`0.05 ms`) | `0.05 ms` 硬件 MOSFET 电流斩波 | 由真机驱动板（`ODrive` / `STS3215` MCU）硬件闭环执行 |

---

## 二、 五环 20 仓全栈造机器人工程闭环（`01 Build → 05 Learn`）

参考原图：
- [`assets/02_五环20仓全栈机器人工程闭环_Stage5_Learn.jpg`](./assets/02_五环20仓全栈机器人工程闭环_Stage5_Learn.jpg)
- [`assets/03_五环20仓全栈机器人工程闭环_Stage2_Boot.jpg`](./assets/03_五环20仓全栈机器人工程闭环_Stage2_Boot.jpg)

| 工程闭环阶段 | 4 大代表性开源神器 | 核心职责 | 本项目落地与衔接位置 |
|---|---|---|---|
| **`01 Build`（造身体）** | `FreeCAD` · `KiCad` · `ODrive` · `PlatformIO` | 3D 机械结构件、PCB 驱动板、FOC 无刷电调、固件烧录 | 见 `06_低成本真机Sim2Real硬件与安全方案` + Antigravity `CAD` 插件 |
| **`02 Boot`（驱硬件）** | `Zephyr` · `ESP-IDF` · `micro-ROS` · `ros2_control` | 实时操作系统、ESP32 无线/外设、微控制器接入 ROS 2 总线 | 支持通过 `WSL2 Ubuntu-22.04` 桥接串口与 `ROS 2` 硬件抽象层 |
| **`03 See`（看世界）** | `librealsense` · `OpenCV` · `Ultralytics YOLO` · `Open3D` | 双目深度相机采集、视觉分割测距、三维彩色点云空间重建 | **已在工作台实时运行**：RGB-D 双目测距测尺寸 + **`☁️ 导出3D点云(.ply)`** |
| **`04 Move`（动起来）** | `ROS 2` · `Nav2` · `MoveIt 2` · `PX4` | 节点通信中枢、移动自主绕障导航、机械臂无碰撞运动规划 | **已在工作台实时运行**：足式深度自动绕障 + 单/双臂平滑无碰撞逆解规划 |
| **`05 Learn`（学技能）** | `MuJoCo` · `Isaac Lab` · `Genesis` · `LeRobot` (+ `Newton` / `ManiSkill`) | 高速 GPU 并行物理仿真、强化学习策略训练、模仿学习管线 | **已在 `.embodied_ai_venv` 原生打通**（实测单卡 20 万~60 万步/秒 + `.npz` 示教录制） |

---

## 三、 2026.10–2026.12 具身智能两大前沿范式突破论文精要

### 1. RUA（Robot-Use Agent，机器人调用智能体）系列突破
参考原图：
- [`assets/04_清华Lento1.0_五原语Franka敲键盘HELLO.jpg`](./assets/04_清华Lento1.0_五原语Franka敲键盘HELLO.jpg)
- [`assets/05_RUA瓶颈讨论_跨时间尺度分层架构共识.jpg`](./assets/05_RUA瓶颈讨论_跨时间尺度分层架构共识.jpg)
- [`assets/06_RUA-R1_强化学习推理与四真机平台零样本迁移.jpg`](./assets/06_RUA-R1_强化学习推理与四真机平台零样本迁移.jpg)
- [`assets/07_OpenRUA_FastRUA_FlashRUA_LIBERO-PRO论文索引.jpg`](./assets/07_OpenRUA_FastRUA_FlashRUA_LIBERO-PRO论文索引.jpg)

| 论文 / 项目 | arXiv / 仓库 | 关键指标与核心贡献 | 工作台本地复现与整合状态 |
|---|---|---|---|
| **OpenRUA** (ICLR 2027) | `arXiv:2610.02459`<br>`05_RUA具身智能体大脑\OpenRUA` | 感知即文件 I/O、操作即代码 + 闭环验真纠错；在 `LIBERO-PRO` 六项扰动测试取得 **`91.8%`**（对比 $\pi_{0.5}$ `12.8%`） | ✅ 已源码归档，并在 `rua_agent.py` 实现**未入盘失败自动归因 + 二次重定位补抓（实测扰动恢复率 `83.3%`）** |
| **Lento 1.0 + RUAInfer** (清华) | `arXiv:2612.18627`<br>`05_RUA具身智能体大脑\RUAInfer` | 发现“工具越多方差越大”，提出 **极简完备 5 原语（Min-ARI：`ground / move_pose / move_delta / set_gripper / finish`）**；基于 `Qwen3.8-27B` 仅用 6600 条仿真轨迹微调，决策压至 **`0.89 s`**，Franka 真机成功率 `30% → 82.5%`，支持敲击键盘打出 `HELLO WORLD` | ✅ 已源码归档，工作台完整实装 **Min-ARI 五原语引擎 + Franka 3D 虚拟键盘敲击 `HELLO` 演示** |
| **Fast-RUA & RUA-R1** (RobotEra) | `arXiv:2612.06021` / `2612.41437`<br>`05_RUA具身智能体大脑\Fast-RUA` | 复刻 DeepSeek-R1 强化学习后训练路线 + 异步动作流水线；**零样本直接迁移至 4 种真机（单臂 Franka FR3、双臂 Franka、双臂 ARX X5、单臂 YAM）**，本地端到端耗时 **`67.5 s`**（比云端 GPT-6 Astra `207.3 s` 快 **3.1 倍**） | ✅ 已归档 `Fast-RUA` 与 `ORA` 双仓库，且工作台同时涵盖 **单臂 Franka + 双臂 ALOHA + YAM 资产** |
| **FlashRUA** | `arXiv:2612.13580` | **动作-急停解耦（Action–Stop Decoupling）**：慢速规划器选原语，轻量视觉哨兵（Quick Spotter）实时监控 RGB-D 流，遇险下发 1-token `stop()` 毫秒级抢占 | ✅ 已在工作台实装 **`🛑 FlashRUA 急停`** 按钮与 `< 0.50 m` 视觉近距防撞自动抢占 |
| **LIBERO-PRO** | `arXiv:2510.03827`<br>`03_操作基准与评测\LIBERO-PRO` | 针对具身操作策略在物体位置/光照/背景/语义扰动下的鲁棒性评测基准 | ✅ 已克隆归档至 `03_操作基准与评测\LIBERO-PRO` |

### 2. 人形与多足跨本体“统一度量衡”：宾大 `CanonMimic`
参考原图：[`assets/08_宾大CanonMimic_16款人形统一度量衡雷达图.jpg`](./assets/08_宾大CanonMimic_16款人形统一度量衡雷达图.jpg)

- **论文与本地源码**：`arXiv:2612.17317` | `02_机器人训练框架\CanonMimic`
- **核心发现**：不同人形机器人对同一神经网络输出产生高达 25 倍的角度偏差、对同一站姿产生 `0° vs 22°` 的倾角读数差异，根源在于**动作尺度、关节零点、传感器机身参考系与物理量纲未统一**。
- **三大机制**：① **统一接口（Canonical Interface）**；② **程序化生成 300 种虚拟本体**；③ **29 个统一关节槽位注意力共享大脑**——仅引入统一接口即让未见过的新人形跟踪成功率从 `1.8% / 13.4%` 跃升至 **`97.3% / 94.7%`**（16 款未见人形平均 **`94.4%`**）。
- **工作台实装**：已在 `G1 / H1 / H1-2 / Go2` 四款腿长相差 3.1 倍的本体上接入 **弗劳德无量纲速度 $Fr = v / \sqrt{g h_0}$ + 机身局部坐标系 + 29 槽位映射** 实时遥测与对比实验。
