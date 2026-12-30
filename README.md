# 🤖 RUA Embodied Robotics Hub (`rua-embodied-robotics-hub`)

> **RUA 具身智能大脑 + 第一视角双目 RGB-D 感知 + 七大真 3D 交互机器人 + 22 套开源仓库全满贯整合工作台**  
> **True-3D Interactive OpenGL Embodied AI Workbench · Lento 5-Primitive RUA Brain · CanonMimic Cross-Embodiment · Multi-Engine GPU Benchmarks (MuJoCo / Genesis / Newton+Warp / Kit-less IsaacLab / SAPIEN 3 / MimicNow)**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Engines Ready](https://img.shields.io/badge/Integrated_Repos-22%2F22_Ready-10B981)](#四22-套开源具身智能仓库统一打通矩阵-2222)
[![Benchmarks](https://img.shields.io/badge/RTX_A6000_48GB-8_Live_Suites_Verified-38BDF8)](#三rtx-a6000-48gb-八大引擎实测吞吐与结果图谱)
[![Port](https://img.shields.io/badge/Workbench_GUI-127.0.0.1%3A8790-6366F1)](#五3-步快速启动指南-quickstart)

![具身智能统一整合工作台 真3D实时交互GUI预览](00_统一整合工作台/outputs/workbench_gui_preview.png)

---

## 一、 项目定位与核心亮点

本项目旨在让个人研究者与工程师**无需花费数万元提前购置机器人硬件**，即可在单台工作站上搭建一座集 **「多引擎 GPU 物理仿真 + 第一视角双目 RGB-D 测距与点云重建 + RUA（Robot-Use Agent）具身智能体大脑 + 跨本体统一度量衡 + LeRobot 示教采集 + 低成本 Sim-to-Real 真机迁移方案」** 于一体的虚拟机器人实验室。

### 六大核心能力
1. **🧊 七大真 3D 实时交互机器人（26+ FPS 双缓冲无闪烁自愈帧流）**：
   - 在浏览器/桌面 App 窗口内直接鼠标**左键旋转、右键平移、滚轮缩放、双击复位**、`WASD+QE` 键盘实时驾驶，最小化窗口 8 秒后 GPU 自动进入 **0% 功耗休眠**：
     - **宇树 `Unitree G1` 人形机器人**（神经网络步态 + 头部双目 RGB-D 自动绕障）
     - **宇树 `Unitree H1` 全尺寸人形机器人**（1.8m 全尺寸双足动态平衡与抗推恢复）
     - **宇树 `Unitree H1-2` 二代人形机器人**（升级多自由度双足步态策略）
     - **宇树 `Unitree Go2` 四足机器狗**（12-DOF 姿态反馈对角小跑巡检 + 双目绕障）
     - **`Franka Emika Panda` 7 轴机械臂**（桌面红/绿/蓝三目标视觉闭环轮抓 + 带防滚落围挡三槽托盘 + **3D 实体发光 `[H][E][L][O]` 键盘物理敲键打出 `"HELLO"`**）
     - **DeepMind Menagerie `ALOHA` 14-DOF 双臂协同工作站**（复现 `RUA-R1` 双 6 轴并行逆解，同步将桌面黄色物块归集入中央绿色盘子）
     - **`CartPole PPO` 强化学习倒立摆**（端到端实训神经网络权重实时抗干扰救稳）
2. **👁️ 第一视角双目 RGB-D 米制深度相机 + `.PLY` 彩色三维点云一键导出**：
   - 实时解算 MuJoCo OpenGL 真实深度缓冲（单位：米 `m`），左侧输出第一视角 RGB 目标检测框、物理距离与宽高尺寸（`cm`），右侧输出 `TURBO` 伪彩色深度热力图；
   - 支持一键将任意时刻第一视角 RGB-D 帧按针孔相机内参反投影导出为标准 ASCII **`.ply` 彩色三维点云**（可直接用 `Open3D` / `MeshLab` / `CloudCompare` 打开）。
3. **🧠 RUA（Robot-Use Agent）具身大脑（零付费 API 本地自然语言驱动）**：
   - **清华 `Lento 1.0` 极简五原语（Min-ARI）**：精简收敛为 `ground(target)`、`move_pose(x,y,z)`、`move_delta(dx,dy,dz)`、`set_gripper(open)`、`finish()` 5 个无歧义原子接口；
   - **`OpenRUA` 失败归因与自主重抓闭环**：每次闭合夹爪抬升后自动校验物体高度与夹爪间距；若遇桌面随机扰动滑脱，自动归因（`目标移位滑脱` / `夹爪抓取落空`）并重定位补抓（扰动实测恢复率从开环脚本的 **`0.0%` 提升至 `83.3%`**）；
   - **`FlashRUA` 动作-急停解耦（1-token `stop()`）**：配备红色急停抢占按钮与双目 `< 0.50 m` 近距自动防撞刹车。
4. **⚖️ 宾大 `CanonMimic` 跨本体统一度量衡**：
   - 实装弗劳德数无量纲速度归一化 $Fr = v / \sqrt{g h_0}$ 与 **29 统一关节槽位（29-Slot Canonical Token Mapping）**，在同一物理标尺下统一调度 `H1 (1.00m)`、`H1-2 (0.98m)`、`G1 (0.77m)` 与 `Go2 (0.34m)` 四种异构本体。
5. **⚡ 八大具身物理与神经碰撞引擎同台实测（RTX A6000 48GB 实跑认证）**：
   - 单实例子进程物理隔离架构，一键跑通 `Genesis`、`Newton + Warp`、`MuJoCo`、`MotrixSim`、`SAPIEN 3 / ManiSkill`、`CanonMimic + RUA`、`Kit-less IsaacLab + MimicNow 29-DOF G1 CUDA 碰撞场` 与 `MuJoCo + CUDA PPO`。
6. **🔧 从虚拟仿真到 ¥2,850 低成本真机的完整工程闭环**：
   - 随仓附带 [06_低成本真机Sim2Real硬件与安全方案](06_低成本真机Sim2Real硬件与安全方案/README_低成本真机硬件BOM与三级安全部署手册.md)（`LeRobot SO-101 + RealSense D435i` 采购 BOM、总线接线拓扑、软件/固件/物理急停三级安全门禁）与 [07_前沿论文与全栈架构图谱](07_前沿论文与全栈架构图谱/README_2026具身智能前沿论文与五环全栈架构总览.md)。

---

## 二、 仓库目录结构

```text
rua-embodied-robotics-hub/
├── 00_统一整合工作台/                       # 自研真 3D 交互 GUI 与多引擎实测核心代码
│   ├── hub_app.py                          # FastAPI Web 服务 + 双缓冲自愈 3D 视口前端 (Port 8790)
│   ├── live3d_engine.py                    # 7 大真 3D 机器人实时物理步进 + 第一视角 RGB-D 渲染引擎
│   ├── rua_agent.py                        # Lento 5 原语编译器 + OpenRUA 失败自检重抓 + FlashRUA 急停 + CanonMimic 度量衡
│   ├── sim_engines.py                      # 8 大物理仿真/碰撞/强化学习子进程隔离实测套件
│   ├── registry.py                         # 22 套开源仓库动态版本探测、Git 元数据与 GPU/WSL2 遥测注册表
│   ├── run_all.py                          # CLI 批量实测调度器（支持单模块或全量一键重跑）
│   └── outputs/                            # 实测产物（8 引擎吞吐对比图、3D 轨迹图、MP4 录像、.npz 示教、.ply 点云）
├── 06_低成本真机Sim2Real硬件与安全方案/      # ¥2,850 SO-101 + D435i BOM 清单、总线拓扑与三级安全门禁手册
├── 07_前沿论文与全栈架构图谱/                # 2026 具身智能前沿论文精要（Lento / RUA-R1 / OpenRUA / FlashRUA / CanonMimic）与五环图谱
├── launch_workbench.py                     # Windows 零乱码无黑框后台守护启动器（自动拉起引擎并弹出桌面 App 窗口）
├── 启动_具身智能统一工作台.bat               # 纯 7-bit ASCII + CRLF 一键双击启动入口（兼容 CP936/UTF-8 任意代码页）
├── setup_22_repos.py                       # 一键拉取并装配 01_~05_ 下全部 21+1 套上游开源仓库的自动化脚本
├── requirements.txt                        # Python 3.12 + CUDA 12.8 核心依赖清单
├── 00_具身智能项目完整总结.md                # 项目架构、硬件实测与隔离设计完整技术报告
├── 01_具身智能升级说明与后续发展建议.md       # 分阶段演进路线与扩展建议
└── README_具身智能资料总览.md                # 22 套开源资料库分类导航与命令速查手册
```

---

## 三、 RTX A6000 (48GB) 八大引擎实测吞吐与结果图谱

> **实测工作站配置**：AMD Ryzen Threadripper 7970X (32-Core) · 64 GB DDR5 · **NVIDIA RTX A6000 (48 GB VRAM)** · Windows 11 + WSL2 Ubuntu-22.04 · Python `3.12.14` · PyTorch `2.11.0+cu128`

![8大具身仿真与碰撞引擎实测吞吐对比](00_统一整合工作台/outputs/benchmark_overview.png)

| # | 实测模块 (`demo_id`) | 核心技术栈 | 实测关键指标 |
| :-: | :--- | :--- | :--- |
| 1 | **`isaac_robolab_mimic_suite`** | Kit-less `IsaacLab 63.0` + `isaaclab_newton` + `MimicNow` (29-DOF G1) + `RoboLab` + `robolaunch` | 4,096 并行 324 碰撞体对 CUDA 神经自碰撞场吞吐 **`2,413,525 poses/s`** |
| 2 | **`newton_warp_gpu`** | NVIDIA `Warp` + `Newton` GPU 弹簧质点物理内核 | 256 并行环境总吞吐 **`597,906 steps/s`** |
| 3 | **`genesis_franka`** | `Genesis` GPU 刚体引擎 + `Franka` 7-DOF 逆运动学抓取 | 256 并行机械臂吞吐 **`198,084 steps/s`**，抓取抬升 **+19.3 cm** |
| 4 | **`sapien_mjlab_suite`** | `SAPIEN 3` + `ManiSkill 3` + `mjlab` + `LeRobot` | 多关节链条仿真吞吐 **`59,109 steps/s`** |
| 5 | **`unitree_g1_mujoco`** | `MuJoCo` + `unitree_rl_gym` 12-DOF 预训练 TorchScript 策略 | 闭环推理步进 **`22,359 steps/s`**，稳态骨盆高 **0.753 m** |
| 6 | **`motrixsim_bench`** | `MotrixSim` 多刚体接触求解器 | 单实例多体接触吞吐 **`8,054 steps/s`** |
| 7 | **`canonmimic_rua_suite`** | `CanonMimic` 四本体弗劳德对齐 + `Lento` 五原语 + `OpenRUA` 自纠错 | 跨 4 本体（H1/H1-2/G1/Go2）零倒地；抗扰动恢复率 **`0.0% → 83.3%`** |
| 8 | **`mujoco_ppo_rl`** | `MuJoCo` + `PyTorch CUDA` Actor-Critic GAE-PPO 从零实训 | 109 秒端到端实训收敛，回报从 **25.0 → 249.9 / 250（满分）** |

### 代表性 3D 实测可视化输出

| CanonMimic 四本体统一度量衡 + OpenRUA 闭环抗扰动 | IsaacLab (Kit-less) + MimicNow 29-DOF G1 自碰撞场 |
| :---: | :---: |
| ![CanonMimic & OpenRUA](00_统一整合工作台/outputs/canonmimic_rua_3d.png) | ![IsaacLab & MimicNow 29-DOF G1](00_统一整合工作台/outputs/isaac_mimic_robolab_3d.png) |

| 宇树 Unitree G1 双足动态行走序列帧 | Genesis GPU Franka 7 轴机械臂抓取 |
| :---: | :---: |
| ![Unitree G1 Walk](00_统一整合工作台/outputs/unitree_g1_frames.png) | ![Genesis Franka Grasp](00_统一整合工作台/outputs/genesis_franka_grasp.png) |

---

## 四、 22 套开源具身智能仓库统一打通矩阵 (`22/22`)

运行 `python setup_22_repos.py --install-editable` 即可按以下五层目录自动拉取并打通全部 **22 套**主流具身智能开源项目：

| 分类目录 | 集成开源项目 | 核心职责与工作台打通状态 |
| :--- | :--- | :--- |
| **`01_物理仿真引擎`** | `MuJoCo` · `Genesis` · `Newton (NVIDIA Warp)` · `MotrixSim` · `MuJoCo Menagerie` | 底层多物理场求解器与官方高精度机器人资产库（Go2 / ALOHA / Franka 等 **全部本机就绪**） |
| **`02_机器人训练框架`** | `unitree_rl_gym` · `mujoco_playground` · `LeRobot` · `IsaacLab (Kit-less Newton)` · `mjlab` · `MotrixLab` · `MimicNow` · `CanonMimic` | 足式/人形强化学习、免 Kit 直连 Newton 的新一代 IsaacLab `63.0`、29-DOF G1 神经碰撞场、宾大 29 槽位跨本体度量衡与 `.npz` 模仿学习采集（**全部本机就绪**） |
| **`03_操作基准与评测`** | `ManiSkill 3 (SAPIEN 3)` · `RoboTwin` · `RoboLab` · `LIBERO-PRO` | 灵巧操作评测、双臂协同基准、ZeroMQ/FastAPI 统一评测看板与六维扰动鲁棒性测试（**全部本机就绪**） |
| **`04_云机器人平台`** | `robolaunch` | Kubernetes 云边协同四大算子（`connectionHub` / `robot` / `fleet` / `devspace`）拓扑校验 + WSL2 桥接（**本机就绪**） |
| **`05_RUA具身智能体大脑`** | `OpenRUA` · `Fast-RUA` · `Fast-RUA-ORA` · `RUAInfer` · `Open X-Embodiment` | Lento 极简五原语、失败自检重抓、FlashRUA 1-token 安全急停与跨机构多本体数据集加载规范（**全部本机就绪**） |

---

## 五、 3 步快速启动指南 (Quickstart)

### 1. 创建独立虚拟环境并安装核心依赖（推荐 Python 3.12）
```powershell
# 创建独立虚拟环境（默认推荐路径：%USERPROFILE%\.embodied_ai_venv 或仓库内 .venv）
python -m venv .venv
.\.venv\Scripts\activate

# 安装 PyTorch CUDA (以 CUDA 12.8 为例) 与工作台依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. （可选）一键克隆并挂载全部上游开源仓库（达成 `22/22` 全满贯）
```powershell
python setup_22_repos.py --install-editable
```

### 3. 启动真 3D 统一整合工作台 GUI（专属端口 `8790`）
- **Windows 一键启动**：直接双击仓库根目录的 **`启动_具身智能统一工作台.bat`**（自动无黑框守护启动后台 3D OpenGL 渲染服务，并弹出 `1520×960` 桌面独立 App 窗口）；
- **命令行启动**：
  ```powershell
  python launch_workbench.py
  # 或在命令行批量重跑全部 8 项 GPU 实测套件：
  python 00_统一整合工作台/run_all.py --demo all
  ```

---

## 六、 参考文献与致谢

本项目在整合过程中参考并致敬以下前沿开源工作与学术论文：
- **Lento 1.0** (*Min-ARI 5-Primitive Fast Robot-Use Agent*): `arXiv:2612.18627`
- **RUA-R1** (*Reinforcement Learning for Zero-Shot Multi-Platform Robot-Use Reasoning*): `arXiv:2612.41437`
- **OpenRUA / Fast-RUA / FlashRUA**: `arXiv:2610.02459` · `arXiv:2612.06021` · `arXiv:2612.13580`
- **CanonMimic** (*Canonicalizing Embodiments for Zero-Shot Humanoid Control*): `arXiv:2612.17317`
- **LIBERO-PRO**: `arXiv:2510.03827`
- 以及 Google DeepMind (`MuJoCo`, `Menagerie`, `Playground`, `Open X-Embodiment`), NVIDIA (`Warp`, `Newton`, `IsaacLab`, `RoboLab`), Genesis, Unitree Robotics, Hugging Face (`LeRobot`), SAPIEN / ManiSkill 等开源社区团队。

---

## License

本项目原创整合工作台代码与文档采用 [MIT License](https://opensource.org/licenses/MIT) 开源；各上游子仓库（由 `setup_22_repos.py` 按需克隆）分别遵循其各自原有的开源协议（Apache-2.0 / BSD-3-Clause / MIT 等）。
