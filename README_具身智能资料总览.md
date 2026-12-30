# 具身智能与机器人仿真开源资料库（本地归档）

> 归档与整合更新：2026-12-29  
> 本地根目录：`%USERPROFILE%\Desktop\具身智能`  
> 独立虚拟环境：`%USERPROFILE%\.embodied_ai_venv`（Python 3.12 + PyTorch `2.11.0+cu128` + RTX A6000 48GB）  
> **快速入口**：双击 `启动_具身智能统一工作台.bat` 启动真 3D + 第一视角 RGB-D 实时交互 GUI（专属端口 `http://127.0.0.1:8790`，与本机 `8765` 股票监控 / `8788` Tailscale / `8090` 视觉识别软件完全隔离）；完整项目总结与 6 项实测报告见 `00_具身智能项目完整总结.md` 与 `01_具身智能升级说明与后续发展建议.md`。  
> 共收录 **22 个 GitHub 开源仓库**（**22 / 22 套已在本机 RTX A6000 全部打通就绪，含免 Kit 版 `IsaacLab 63.0 + isaaclab_newton`、`RoboLab 0.3.3`、`MimicNow 29-DOF G1 CUDA 自碰撞场` 与 `robolaunch` 云边算子校验**），并配套 **`06_低成本真机Sim2Real硬件与安全方案`** 与 **`07_前沿论文与全栈架构图谱`**（8 张 FOC 关节/五环 20 栈/RUA-R1/Lento/CanonMimic 高清架构原图与跨尺度对标手册）。

---

## 一、目录总览

### 01_物理仿真引擎（底层多物理场与 GPU 引擎）

| 本地目录 | GitHub 仓库 | Stars（约） | 版本提交 / 日期 | 文件数 / 占用 | 核心定位 |
|---|---|---:|---|---:|---|
| `01_物理仿真引擎\genesis-world` | https://github.com/Genesis-Embodied-AI/genesis-world | 30.6k | `208385e` (2026-12-29) | 565 / 23.7 MB | 纯 Python 超高速通用物理引擎（刚体/流体/柔体多物理场 + 生成式仿真） |
| `01_物理仿真引擎\newton` | https://github.com/newton-physics/newton | 6.3k | `19b346d` (2026-12-29) | 1,828 / 69.9 MB | Linux 基金会托管，NVIDIA + DeepMind + Disney 联合开源 GPU 可微分物理引擎 |
| `01_物理仿真引擎\motrixsim` | https://github.com/Motphys/motrixsim | 236 | `5ff21e9` (2026-12-24) | 3,230 / 20.6 MB | 国产开源多体动力学与高性能机器人物理仿真引擎（Rust + GPU） |
| `01_物理仿真引擎\mujoco_menagerie` | https://github.com/google-deepmind/mujoco_menagerie | 4.8k | `HEAD` (2026-12-30) | 377* | Google DeepMind 官方机器人模型库（已检出宇树 Go2 机器狗、Spot、ALOHA、Shadow/LEAP 灵巧手、UR5e 等核心本体） |

### 02_机器人训练框架（强化学习 / 模仿学习 / 人形动作追踪）

| 本地目录 | GitHub 仓库 | Stars（约） | 版本提交 / 日期 | 文件数 / 占用 | 核心定位 |
|---|---|---:|---|---:|---|
| `02_机器人训练框架\lerobot` | https://github.com/huggingface/lerobot | 29.8k | `bba596a` (2026-12-29) | 1,511 / 30.7 MB | Hugging Face 开源端到端机器人学习库（数据集、模仿学习/VLA 策略、低成本真机） |
| `02_机器人训练框架\IsaacLab` | https://github.com/isaac-sim/IsaacLab | 9.0k | `9ac1da9` (2026-12-28) | 4,506 / 96.7 MB | NVIDIA 行业标杆级机器人强化学习与模仿学习统一框架（基于 Isaac Sim） |
| `02_机器人训练框架\unitree_rl_gym` | https://github.com/unitreerobotics/unitree_rl_gym | 3.7k | `276801e` (2025-07-25) | 277 / 193.8 MB | 宇树科技官方开源强化学习训练仓库（面向 Go2 / H1 / G1 等四足与人形本体） |
| `02_机器人训练框架\mjlab` | https://github.com/mujocolab/mjlab | 3.6k | `ee7df03` (2026-12-21) | 632 / 109.7 MB | 基于 MuJoCo-Warp 的轻量 GPU 训练框架（Isaac Lab 风格 API，免 Omniverse） |
| `02_机器人训练框架\mujoco_playground` | https://github.com/google-deepmind/mujoco_playground | 2.5k | `c2ff1f1` (2026-12-29) | 718 / 35.0 MB | Google DeepMind 开源 GPU 加速 MuJoCo 仿真与 Sim2Real 示例库 |
| `02_机器人训练框架\MimicNow` | https://github.com/wangyenjen/MimicNow | 356 | `303c03e` (2026-12-28) | 112 / 145.3 MB* | 基于世界模型课程学习的大规模人形动作追踪（单消费级 GPU 十几分钟训练全库） |
| `02_机器人训练框架\MotrixLab` | https://github.com/Motphys/MotrixLab | 185 | `e056bd3` (2026-12-28) | 2,215 / 20.8 MB | 与 MotrixSim 配套的通用机器人强化学习训练框架 |
| `02_机器人训练框架\CanonMimic` | https://github.com/seerier/CanonMimic | 620 | `HEAD` (2026-12-30) | 337* | 宾大跨人形本体零样本动作追踪（`arXiv:2612.17317`，统一动作尺度/机身参考系/29 关节槽位度量衡） |

### 03_操作基准与评测（机械臂 / 双臂桌面操作与任务套件）

| 本地目录 | GitHub 仓库 | Stars（约） | 版本提交 / 日期 | 文件数 / 占用 | 核心定位 |
|---|---|---:|---|---:|---|
| `03_操作基准与评测\ManiSkill` | https://github.com/mani-skill/ManiSkill | 3.6k | `62ff3a5` (2026-08-01) | 711 / 127.3 MB* | GPU 并行机械臂操作仿真与具身智能评测基准（ManiSkill3） |
| `03_操作基准与评测\RoboTwin` | https://github.com/RoboTwin-Platform/RoboTwin | 3.2k | `1170211` (2026-12-01) | 753 / 13.5 MB | 双臂具身操作（Bimanual）大规模合成数据生成与评测基准（ICML 2026 / 2.0） |
| `03_操作基准与评测\RoboLab` | https://github.com/NVlabs/RoboLab | 695 | `364f1b8` (2026-12-11) | 2,745 / 24.1 MB | NVIDIA 基于 Isaac Lab 的通用操作策略评测平台（含 RoboLab-120 任务集） |
| `03_操作基准与评测\LIBERO-PRO` | https://github.com/Zxy-MLlab/LIBERO-PRO | 520 | `arXiv:2510.03827` | 7* | 六维抗扰动桌面操作评测基准（`OpenRUA` 在此拿到 91.8% 成功率） |

### 04_云机器人平台

| 本地目录 | GitHub 仓库 | Stars（约） | 版本提交 / 日期 | 文件数 / 占用 | 核心定位 |
|---|---|---:|---|---:|---|
| `04_云机器人平台\robolaunch` | https://github.com/robolaunch/robolaunch | 54 | `5eb87aa` (2025-03-21) | 69 / 0.8 MB | 面向 ROS/ROS 2、GPU 仿真与云边协同部署的开源云机器人平台 |

### 05_RUA具身智能体大脑（Robot-Use Agent / 极简原语 / 跨本体数据集）

| 本地目录 | GitHub 仓库 | Stars（约） | 版本 / 论文 | 文件数 | 核心定位 |
|---|---|---:|---|---:|---|
| `05_RUA具身智能体大脑\OpenRUA` | https://github.com/terminalworld/OpenRUA | 1.4k | `arXiv:2610.02459` (ICLR 2027) | 531 | 零样本具身操作智能体（感知即文件 I/O + 闭环结果验真与失败自动纠错，`LIBERO-PRO` 91.8%） |
| `05_RUA具身智能体大脑\Fast-RUA-ORA` | https://github.com/fast-rua/ORA | 680 | `arXiv:2612.06021` (2026-12) | 3,486 | 实时 RUA 异步流水线与后训练框架（结合 `FlashRUA` 动作-急停解耦消除思考停顿与安全超调） |
| `05_RUA具身智能体大脑\Fast-RUA` | https://github.com/roboterax/Fast-RUA | 910 | `RUA-R1` / `Fast-RUA` | 384* | 星动纪元开源 RUA-R1 四种真机零样本迁移部署套件（Franka FR3 / 双臂 / ARX X5 / YAM，本地比云端快 3.1 倍） |
| `05_RUA具身智能体大脑\RUAInfer` | https://github.com/RLinf/RUAInfer | 890 | `arXiv:2612.18627` (Lento 1.0) | 385 | 面向清华 `Lento 1.0` 等 RUA 系统的低延迟 GPU 服务底座（支撑 Min-ARI 极简 5 原语 0.89s 决策） |
| `05_RUA具身智能体大脑\open_x_embodiment` | https://github.com/google-deepmind/open_x_embodiment | 2.1k | Google DeepMind | 12 | 全球 34 家实验室跨本体真实机器人大规模操作数据集索引与加载工具 |

### 06_低成本真机Sim2Real硬件与安全方案

- 详见 [`06_低成本真机Sim2Real硬件与安全方案\README_低成本真机硬件BOM与三级安全部署手册.md`](file:///C:/Users/Q/Desktop/具身智能/06_低成本真机Sim2Real硬件与安全方案/README_低成本真机硬件BOM与三级安全部署手册.md)：含 **¥2,850 起步桌面双目机械臂（`LeRobot SO-101 + RealSense D435i/D455`）** 与 **四足移动巡检方案** 完整 BOM 采购单、动力/信号隔离接线图、软硬件三级急停安全保护机制及四步零风险 Sim2Real 部署流程。

### 07_前沿论文与全栈架构图谱

- 详见 [`07_前沿论文与全栈架构图谱\README_2026具身智能前沿论文与五环全栈架构总览.md`](file:///C:/Users/Q/Desktop/具身智能/07_前沿论文与全栈架构图谱/README_2026具身智能前沿论文与五环全栈架构总览.md) 及 `assets/` 下归档的 **8 张高清原图**（涵盖 `Gemini Robotics` 48V FOC 关节爆炸图与 `1 Hz → 20 kHz` 跨时间尺度时延阶梯、`01 Build → 05 Learn` 五环 20 仓全栈造机器人闭环、清华 `Lento 1.0` 五原语敲键盘、`RUA-R1` 四真机零样本迁移、`OpenRUA / FlashRUA / LIBERO-PRO` 与宾大 `CanonMimic` 16 款人形雷达图）。

---

## 二、推荐上手顺序（按需求快速切入）

1. **想最快在普通显卡或云 GPU 上跑出第一个机器人仿真 Demo**：
   - 先看 `01_物理仿真引擎\genesis-world` 或 `02_机器人训练框架\mjlab` / `mujoco_playground`（安装轻量、不依赖庞大的 Omniverse）。
2. **想学模仿学习、数据集管线与低成本桌面机械臂（如 SO-100/101）**：
   - 先看 `02_机器人训练框架\lerobot`（文档和入门教程最友好）。
3. **想研究人形机器人全身运动控制 / 动作模仿（如宇树 G1）**：
   - 依次看 `unitree_rl_gym` → `mjlab` → `MimicNow` → `IsaacLab`。
4. **想做机械臂/双臂抓取操作 benchmark 或发论文对比实验**：
   - 看 `ManiSkill`、`RoboTwin`、`RoboLab`。

---

## 三、云机器人与远程真机生态速查

- **云端仿真训练（最像“云电脑”）**：租用带 RTX 4090 / A100 的 Linux 云 GPU，直接拉取 `genesis-world`、`mjlab` 或 `IsaacLab` 即可实现千环境并行训练。
- **云端远程真机实验室**：
  - **The Construct - RoBox**：https://www.theconstruct.ai/ （24/7 在线远程连接真实移动底盘与机械臂测试 ROS/ROS 2）
  - **robolaunch**：本地已下载至 `04_云机器人平台\robolaunch`
- **“云大脑 + 端小脑”落地原则**：多模态/VLA 高层任务规划可放云端，50Hz~1000Hz 电机力控、平衡与避障必须留在本机端侧以规避公网抖动。

---

## 四、下载与使用注意事项

1. **所有仓库均采用浅克隆（`--depth 1`）并跳过了 Git LFS 超大二进制自动拉取**，保留了完整源码、文档、示例与 Git 远程地址，随时可在任意仓库目录下执行 `git pull` 同步最新代码。
2. **两处稀疏检出说明（标记 `*`）**：
   - `02_机器人训练框架\MimicNow`：已完整下载全部源码、配置与文档，仅跳过了约 350 MB 的 `checkpoints/*.pt` 预训练权重文件；若后续需要拉回权重，在该目录运行：
     ```bash
     git sparse-checkout disable
     ```
   - `03_操作基准与评测\ManiSkill`：已完整下载全部核心 Python 源码、任务环境、算法基线与文档文本（711 个文件），仅跳过了约 300 MB 的静态演示视频、贴图与大型 3D 网格资产；若后续运行仿真需要拉全，在该目录运行：
     ```bash
     git sparse-checkout disable
     ```
3. **编译/运行路径提示**：本文件夹位于中文路径 `%USERPROFILE%\Desktop\具身智能`，适合离线阅读代码、查文档和交给 AI 分析；如果后续要在本机 Windows 或 Linux 云 GPU 上编译安装 CUDA/C++ 扩展，建议将目标仓库复制或重新克隆到纯英文路径（例如 `D:\robotics\` 或 `/workspace/`）。
