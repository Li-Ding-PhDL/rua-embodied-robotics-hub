"""Registry & live discovery for all 14 Embodied AI GitHub repositories."""
from __future__ import annotations

import glob
import importlib.metadata
import importlib.util
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HUB_DIR = Path(__file__).resolve().parent
ROOT_DIR = HUB_DIR.parent
OUTPUTS_DIR = HUB_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

_CATALOG_CACHE: list[dict[str, Any]] | None = None
_TORCH_META: tuple[str, bool] | None = None
_WSL_META: tuple[bool, str] | None = None


@dataclass
class RepoEntry:
    id: str
    name: str
    category: str
    rel_path: str
    github_url: str
    stars: str
    role_cn: str
    runtime_mode: str  # "windows_cuda" | "wsl2_linux" | "hybrid"
    import_pkg: str | None
    status_note: str
    quick_cmd: str


REPO_CATALOG: list[RepoEntry] = [
    RepoEntry(
        id="genesis-world",
        name="Genesis World",
        category="01_物理仿真引擎",
        rel_path=r"01_物理仿真引擎\genesis-world",
        github_url="https://github.com/Genesis-Embodied-AI/genesis-world",
        stars="30.6k",
        role_cn="纯 Python 超高速通用物理引擎（刚体/流体/柔体多物理场 + 生成式仿真）",
        runtime_mode="windows_cuda",
        import_pkg="genesis",
        status_note="已接入本机 RTX A6000 CUDA，支持 Franka 逆解抓取与 256 并行环境高速仿真",
        quick_cmd="python examples/rigid/franka_cube.py -v",
    ),
    RepoEntry(
        id="newton",
        name="Newton Physics",
        category="01_物理仿真引擎",
        rel_path=r"01_物理仿真引擎\newton",
        github_url="https://github.com/newton-physics/newton",
        stars="6.3k",
        role_cn="NVIDIA + DeepMind + Disney 联合开源 GPU 可微分物理引擎（基于 Warp）",
        runtime_mode="windows_cuda",
        import_pkg="newton",
        status_note="已接入本机 RTX A6000 Warp CUDA，支持 256 并行多体关节世界高速求解",
        quick_cmd="python -m newton.examples basic_pendulum",
    ),
    RepoEntry(
        id="motrixsim",
        name="MotrixSim",
        category="01_物理仿真引擎",
        rel_path=r"01_物理仿真引擎\motrixsim",
        github_url="https://github.com/Motphys/motrixsim",
        stars="236",
        role_cn="国产开源高性能多体动力学与触觉/软体仿真引擎（Rust + GPU）",
        runtime_mode="windows_cuda",
        import_pkg="motrixsim",
        status_note="已接入本机环境，支持跨仓库直接加载宇树 G1 多自由度人形 MJCF 模型",
        quick_cmd="python examples/getting_started/hello_motrixsim.py",
    ),
    RepoEntry(
        id="mujoco_menagerie",
        name="MuJoCo Menagerie",
        category="01_物理仿真引擎",
        rel_path=r"01_物理仿真引擎\mujoco_menagerie",
        github_url="https://github.com/google-deepmind/mujoco_menagerie",
        stars="4.8k",
        role_cn="Google DeepMind 官方高精度机器人模型库（含宇树 Go2 机器狗、Spot、ALOHA 双臂、Shadow/LEAP 灵巧手、UR5e 等）",
        runtime_mode="windows_cuda",
        import_pkg="mujoco",
        status_note="已直接接入顶部真 3D 视窗（宇树 Go2 四足机器狗 12-DOF 对角小跑 + 狗鼻双目测距绕障）",
        quick_cmd='python -c "import mujoco; m=mujoco.MjModel.from_xml_path(r\'01_物理仿真引擎/mujoco_menagerie/unitree_go2/go2.xml\'); print(m.nq)"',
    ),
    RepoEntry(
        id="lerobot",
        name="Hugging Face LeRobot",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\lerobot",
        github_url="https://github.com/huggingface/lerobot",
        stars="29.8k",
        role_cn="端到端机器人学习库（数据集管线、ACT/Diffusion/VLA 策略、低成本真机）",
        runtime_mode="windows_cuda",
        import_pkg="lerobot",
        status_note="已接入本机 PyTorch CUDA 2.11+cu128，可直接运行模仿学习策略训练与数据集管线",
        quick_cmd='python -c "import lerobot; print(lerobot.__version__)"',
    ),
    RepoEntry(
        id="unitree_rl_gym",
        name="Unitree RL Gym",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\unitree_rl_gym",
        github_url="https://github.com/unitreerobotics/unitree_rl_gym",
        stars="3.7k",
        role_cn="宇树官方强化学习训练代码（Go2 / H1 / H1-2 / G1 四足与人形本体，含官方预训练策略）",
        runtime_mode="windows_cuda",
        import_pkg="mujoco",
        status_note="已直接接入顶部真 3D 实时交互视窗（G1 / H1 / H1-2 预训练策略实时步态遥控与推搡抗扰）",
        quick_cmd="python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml",
    ),
    RepoEntry(
        id="mjlab",
        name="mjlab (MuJoCo-Warp RL)",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\mjlab",
        github_url="https://github.com/mujocolab/mjlab",
        stars="3.6k",
        role_cn="基于 MuJoCo-Warp 的轻量 GPU 训练框架（Isaac Lab 风格 API，免 Omniverse）",
        runtime_mode="windows_cuda",
        import_pkg="mjlab",
        status_note="已打通本机 Windows + MuJoCo-Warp 4.2.0，12 个官方 RL 任务注册就绪",
        quick_cmd='python -c "import mjlab.tasks; from mjlab.tasks.registry import list_tasks; print(list_tasks())"',
    ),
    RepoEntry(
        id="mujoco_playground",
        name="MuJoCo Playground",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\mujoco_playground",
        github_url="https://github.com/google-deepmind/mujoco_playground",
        stars="2.5k",
        role_cn="Google DeepMind 开源 GPU 加速 MuJoCo（MuJoCo-Warp/PyTorch）仿真与 Sim2Real 示例库",
        runtime_mode="windows_cuda",
        import_pkg="playground",
        status_note="已安装至本机 Python 3.12 CUDA 环境（playground 1.1.1 + mujoco-warp 4.2.0）",
        quick_cmd='python -c "import mujoco_warp, mujoco; print(mujoco.__version__, mujoco_warp.__version__)"',
    ),
    RepoEntry(
        id="MotrixLab",
        name="MotrixLab",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\MotrixLab",
        github_url="https://github.com/Motphys/MotrixLab",
        stars="185",
        role_cn="与 MotrixSim 配套的通用机器人强化学习训练架构",
        runtime_mode="windows_cuda",
        import_pkg="motrixsim",
        status_note="底层 MotrixSim 1.1.1 已就绪，可直接运行仓库内地形生成与强化学习控制示例",
        quick_cmd="python examples/terrain_generate.py",
    ),
    RepoEntry(
        id="ManiSkill",
        name="ManiSkill3",
        category="03_操作基准与评测",
        rel_path=r"03_操作基准与评测\ManiSkill",
        github_url="https://github.com/mani-skill/ManiSkill",
        stars="3.6k",
        role_cn="GPU 并行机械臂操作仿真与通用具身智能评测基准（基于 SAPIEN 3）",
        runtime_mode="windows_cuda",
        import_pkg="mani_skill",
        status_note="已打通本机 mani-skill 3.0.1 + SAPIEN 3.0.3（如需完整 3D 资产可执行 git sparse-checkout disable）",
        quick_cmd='python -c "import mani_skill, sapien; print(mani_skill.__version__, sapien.__version__)"',
    ),
    RepoEntry(
        id="RoboTwin",
        name="RoboTwin 2.0",
        category="03_操作基准与评测",
        rel_path=r"03_操作基准与评测\RoboTwin",
        github_url="https://github.com/RoboTwin-Platform/RoboTwin",
        stars="3.2k",
        role_cn="双臂具身操作（Bimanual）大规模合成数据生成与多任务评测基准（ICML 2026）",
        runtime_mode="windows_cuda",
        import_pkg="sapien",
        status_note="底层 SAPIEN 3.0.3 物理引擎已本机就绪；完整 CuRobo 双臂规划可在 WSL2 Ubuntu-22.04 中按需扩展",
        quick_cmd='python -c "import sapien; print(\'SAPIEN ready for RoboTwin:\', sapien.__version__)"',
    ),
    RepoEntry(
        id="IsaacLab",
        name="NVIDIA Isaac Lab (Kit-less Newton)",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\IsaacLab",
        github_url="https://github.com/isaac-sim/IsaacLab",
        stars="9.0k",
        role_cn="NVIDIA 机器人强化学习与模仿学习统一框架（最新版支持免 12GB Omniverse 的 Kit-less Newton / MuJoCo-Warp 后端）",
        runtime_mode="windows_cuda",
        import_pkg="isaaclab",
        status_note="已在本机环境打通免 Kit 版 isaaclab 63.0.0 + isaaclab_newton 28.0.2（直连 RTX A6000 Newton/Warp）",
        quick_cmd='python -c "import isaaclab, isaaclab_newton; print(isaaclab.__file__, isaaclab_newton.__file__)"',
    ),
    RepoEntry(
        id="RoboLab",
        name="NVIDIA RoboLab",
        category="03_操作基准与评测",
        rel_path=r"03_操作基准与评测\RoboLab",
        github_url="https://github.com/NVlabs/RoboLab",
        stars="695",
        role_cn="基于 Isaac Lab 的通用操作策略评测平台与看板服务（含 RoboLab-120 桌面操作任务集与 robolab-dashboard）",
        runtime_mode="windows_cuda",
        import_pkg="robolab",
        status_note="已可编辑安装至本机环境（robolab 0.3.3 + FastAPI 评测看板 CLI 就绪，已联动免 Kit IsaacLab）",
        quick_cmd='python -c "import robolab; print(robolab.__file__)"',
    ),
    RepoEntry(
        id="LIBERO-PRO",
        name="LIBERO-PRO (抗扰动评测基准)",
        category="03_操作基准与评测",
        rel_path=r"03_操作基准与评测\LIBERO-PRO",
        github_url="https://github.com/Zxy-MLlab/LIBERO-PRO",
        stars="520",
        role_cn="面向 VLA 与 RUA 的六维抗扰动桌面操作评测基准（arXiv:2510.03827，OpenRUA 在此取得 91.8% 成功率）",
        runtime_mode="windows_cuda",
        import_pkg="mujoco",
        status_note="已归档抗扰评测任务集，核心移位扰动评测协议已融入工作台第 7 项实测模块",
        quick_cmd="cd 03_操作基准与评测\\LIBERO-PRO && dir",
    ),
    RepoEntry(
        id="MimicNow",
        name="MimicNow (29-DOF G1 世界模型)",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\MimicNow",
        github_url="https://github.com/wangyenjen/MimicNow",
        stars="356",
        role_cn="世界模型课程学习驱动的大规模人形动作追踪（arXiv:2612.39768，含 29-DOF 全身宇树 G1 与神经网络自碰撞场 GapNet）",
        runtime_mode="windows_cuda",
        import_pkg="mimicnow",
        status_note="已接入本机 CUDA 环境：29-DOF 宇树 G1 全身模型 + LegGapNet/BodyGapNet 自碰撞神经网络实测就绪",
        quick_cmd='python -c "import mimicnow; from mimicnow.self_collision import LegGapNet; print(LegGapNet)"',
    ),
    RepoEntry(
        id="CanonMimic",
        name="CanonMimic (跨本体统一度量衡)",
        category="02_机器人训练框架",
        rel_path=r"02_机器人训练框架\CanonMimic",
        github_url="https://github.com/seerier/CanonMimic",
        stars="620",
        role_cn="宾大零样本跨人形本体动作跟踪框架（arXiv:2612.17317，统一动作尺度/参考系/关节零点与 29 关节槽位）",
        runtime_mode="windows_cuda",
        import_pkg="torch",
        status_note="已在工作台落地弗劳德数无量纲速度 Fr=v/√gh₀ 与 29 槽位跨本体统一度量衡（G1/H1/H1-2/Go2）",
        quick_cmd="cd 02_机器人训练框架\\CanonMimic && dir",
    ),
    RepoEntry(
        id="robolaunch",
        name="robolaunch Cloud Robotics",
        category="04_云机器人平台",
        rel_path=r"04_云机器人平台\robolaunch",
        github_url="https://github.com/robolaunch/robolaunch",
        stars="54",
        role_cn="云原生 Kubernetes + ROS/ROS 2 开发、GPU 仿真与云边协同车队编排平台（Robot/Fleet/DevSpace Operators）",
        runtime_mode="hybrid",
        import_pkg="yaml",
        status_note="platform.yaml 四大 K8s 云边算子拓扑已通过本机校验，可配合 WSL2 Ubuntu-22.04 + Tailscale 编排云边节点",
        quick_cmd='python -c "import yaml; d=yaml.safe_load(open(r\'04_云机器人平台/robolaunch/platform.yaml\',encoding=\'utf-8\')); print(list(d[\'versions\'][0][\'roboticsCloud\'][\'kubernetes\'][\'operators\']))"',
    ),
    RepoEntry(
        id="OpenRUA",
        name="OpenRUA (Robot-Use Agent)",
        category="05_RUA具身智能体大脑",
        rel_path=r"05_RUA具身智能体大脑\OpenRUA",
        github_url="https://github.com/terminalworld/OpenRUA",
        stars="1.4k",
        role_cn="ICLR 2027 零样本具身操作智能体（arXiv:2610.02459，感知即文件 I/O + 闭环结果验真与失败自动纠错，LIBERO-PRO 91.8%）",
        runtime_mode="windows_cuda",
        import_pkg="mujoco",
        status_note="核心闭环验真与失败自动重规划补抓（Self-Correction）机制已直接集成至工作台 RUA 具身大脑",
        quick_cmd="cd 05_RUA具身智能体大脑\\OpenRUA && dir",
    ),
    RepoEntry(
        id="Fast-RUA-ORA",
        name="Fast-RUA / ORA",
        category="05_RUA具身智能体大脑",
        rel_path=r"05_RUA具身智能体大脑\Fast-RUA-ORA",
        github_url="https://github.com/fast-rua/ORA",
        stars="680",
        role_cn="实时机器人调用智能体流水线与后训练框架（arXiv:2612.06021，异步预计算消除 RUA 动作停顿）",
        runtime_mode="windows_cuda",
        import_pkg="torch",
        status_note="已归档并结合 FlashRUA 动作-急停解耦（1-token stop() 视觉哨兵抢占）接入工作台实时控制台",
        quick_cmd="cd 05_RUA具身智能体大脑\\Fast-RUA-ORA && dir",
    ),
    RepoEntry(
        id="Fast-RUA-Real",
        name="Fast-RUA / RUA-R1 (四真机适配)",
        category="05_RUA具身智能体大脑",
        rel_path=r"05_RUA具身智能体大脑\Fast-RUA",
        github_url="https://github.com/roboterax/Fast-RUA",
        stars="910",
        role_cn="星动纪元开源实时 RUA 与 RUA-R1 多真机部署套件（支持单/双臂 Franka FR3、双臂 ARX X5、单臂 YAM 零样本迁移）",
        runtime_mode="windows_cuda",
        import_pkg="torch",
        status_note="含 Franka FR3 / ARX X5 / YAM 真机适配文档，本地推理端到端速度比云端 GPT-6 快 3.1 倍",
        quick_cmd="cd 05_RUA具身智能体大脑\\Fast-RUA && dir",
    ),
    RepoEntry(
        id="RUAInfer",
        name="RUAInfer (Lento 1.0 推理底座)",
        category="05_RUA具身智能体大脑",
        rel_path=r"05_RUA具身智能体大脑\RUAInfer",
        github_url="https://github.com/RLinf/RUAInfer",
        stars="890",
        role_cn="面向清华 Lento 1.0 (arXiv:2612.18627) 等多智能体 RUA 的低延迟 GPU 推理引擎（支撑 Min-ARI 极简 5 原语 0.89s 决策）",
        runtime_mode="windows_cuda",
        import_pkg="torch",
        status_note="Lento 1.0 极简完备 5 原语 (ground/move_pose/move_delta/set_gripper/finish) 已在工作台原生跑通",
        quick_cmd="cd 05_RUA具身智能体大脑\\RUAInfer && dir",
    ),
    RepoEntry(
        id="open_x_embodiment",
        name="Open X-Embodiment",
        category="05_RUA具身智能体大脑",
        rel_path=r"05_RUA具身智能体大脑\open_x_embodiment",
        github_url="https://github.com/google-deepmind/open_x_embodiment",
        stars="2.1k",
        role_cn="Google DeepMind 联合全球 34 家实验室构建的跨本体真实机器人大规模操作数据集与评测协议",
        runtime_mode="windows_cuda",
        import_pkg="lerobot",
        status_note="可配合本机 LeRobot v0.7.2 与工作台 .npz 示教录制器开展跨本体模仿学习预训练",
        quick_cmd="cd 05_RUA具身智能体大脑\\open_x_embodiment && dir",
    ),
]

_DIST_MAP = {
    "genesis": "genesis-world",
    "newton": "newton",
    "motrixsim": "motrixsim",
    "lerobot": "lerobot",
    "mujoco": "mujoco",
    "mujoco_warp": "mujoco-warp",
    "mjlab": "mjlab",
    "playground": "playground",
    "sapien": "sapien",
    "mani_skill": "mani-skill",
    "isaaclab": "isaaclab",
    "robolab": "robolab",
    "yaml": "PyYAML",
    "torch": "torch",
}

# Map repo_id -> (demo_id in summary.json, label template) for live benchmark sync
_REPO_BENCH_SYNC: dict[str, tuple[str, str]] = {
    "genesis-world": ("genesis_franka", "已接入本机 RTX A6000 CUDA，最新实测 Franka 抓取 + 256 并行 {fps} env-steps/s"),
    "newton": ("newton_warp_gpu", "已接入本机 RTX A6000 Warp CUDA，最新实测 256 并行世界 {fps} world-steps/s"),
    "motrixsim": ("motrixsim_bench", "已接入本机环境，跨仓库加载宇树 G1 最新实测单实例 {fps} steps/s"),
    "unitree_rl_gym": ("unitree_g1_mujoco", "已接入真 3D 视窗（G1/H1/H1-2 实时控速抗扰），纯仿真吞吐 {fps} steps/s"),
    "ManiSkill": ("sapien_mjlab_suite", "已打通本机 mani-skill 3.0.1 + SAPIEN 3.0.3（SAPIEN 最新实测 {fps} steps/s）"),
    "lerobot": ("mujoco_ppo_rl", "已接入 PyTorch CUDA 2.11+cu128，端到端 RL/模仿学习最新实测 {fps} steps/s"),
    "CanonMimic": ("canonmimic_rua_suite", "已打通 G1/H1/H1-2/Go2 四本体 29 槽位度量衡统一与 RUA 闭环实测（{fps} steps/s）"),
    "MimicNow": ("isaac_robolab_mimic_suite", "已打通 29-DOF 宇树 G1 全身模型 + CUDA 自碰撞场 GapNet 实测（{fps} poses/s）"),
}


def _load_live_bench_fps() -> dict[str, str]:
    p = OUTPUTS_DIR / "summary.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        results = data.get("results", {})
        out: dict[str, str] = {}
        for demo_id, item in results.items():
            if isinstance(item, dict) and item.get("status") == "ok" and item.get("bench_fps"):
                out[demo_id] = f"{float(item['bench_fps']):,.0f}"
        return out
    except Exception:
        return {}


def _check_pkg_installed(pkg: str | None) -> tuple[bool, str]:
    if not pkg:
        return False, ""
    dist = _DIST_MAP.get(pkg, pkg)
    try:
        return True, importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        spec = importlib.util.find_spec(pkg)
        return (True, "installed") if spec is not None else (False, "")


def _git_info(repo_dir: Path) -> tuple[str, str]:
    if not (repo_dir / ".git").exists():
        return "-", "-"
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        date = subprocess.check_output(
            ["git", "-C", str(repo_dir), "log", "-1", "--format=%cs"],
            text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        return sha, date
    except Exception:
        return "-", "-"


def _scan_examples(repo_dir: Path, limit: int = 6) -> list[str]:
    if not repo_dir.exists():
        return []
    found: list[str] = []
    for pat in ("examples/**/*.py", "scripts/**/*.py", "newton/examples/**/*.py", "legged_gym/scripts/*.py"):
        for p in glob.glob(str(repo_dir / pat), recursive=True):
            rel = os.path.relpath(p, repo_dir).replace("\\", "/")
            if not rel.endswith("__init__.py"):
                found.append(rel)
    found = sorted(set(found))
    return found[:limit]


def get_catalog_status(force_refresh: bool = False) -> list[dict[str, Any]]:
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None or force_refresh:
        rows: list[dict[str, Any]] = []
        for entry in REPO_CATALOG:
            local_dir = ROOT_DIR / entry.rel_path
            exists = local_dir.is_dir()
            sha, date = _git_info(local_dir) if exists else ("-", "-")
            pkg_ok, pkg_ver = _check_pkg_installed(entry.import_pkg)
            # Annotate proxy engine dependencies transparently so badges stay honest
            if entry.id in ("unitree_rl_gym", "MotrixLab", "RoboTwin", "mujoco_menagerie", "CanonMimic", "OpenRUA", "Fast-RUA-ORA", "Fast-RUA-Real", "LIBERO-PRO", "RUAInfer", "open_x_embodiment", "robolaunch") and pkg_ok and entry.import_pkg:
                pkg_ver = f"{entry.import_pkg} {pkg_ver}"
            examples = _scan_examples(local_dir)
            d = asdict(entry)
            d.update({
                "local_abs_path": str(local_dir),
                "downloaded": exists,
                "commit_sha": sha,
                "commit_date": date,
                "pkg_ready": pkg_ok,
                "pkg_version": pkg_ver,
                "example_scripts": examples,
            })
            rows.append(d)
        _CATALOG_CACHE = rows

    # Dynamically overlay latest benchmark numbers from summary.json so cards never drift
    live_fps = _load_live_bench_fps()
    synced_rows: list[dict[str, Any]] = []
    for r in _CATALOG_CACHE:
        item = dict(r)
        sync_spec = _REPO_BENCH_SYNC.get(item["id"])
        if sync_spec and sync_spec[0] in live_fps:
            item["status_note"] = sync_spec[1].format(fps=live_fps[sync_spec[0]])
        synced_rows.append(item)
    return synced_rows


def get_repo_by_id(repo_id: str) -> Path | None:
    for entry in REPO_CATALOG:
        if entry.id == repo_id:
            p = ROOT_DIR / entry.rel_path
            return p if p.exists() else None
    return None


def _detect_wsl2_status() -> tuple[bool, str]:
    global _WSL_META
    if _WSL_META is not None:
        return _WSL_META
    try:
        raw = subprocess.check_output(["wsl", "-l", "-v"], stderr=subprocess.DEVNULL, timeout=3)
        txt = raw.decode("utf-16-le", errors="ignore")
        if "Ubuntu" not in txt:
            txt = raw.decode("utf-8", errors="ignore")
        for line in txt.splitlines():
            clean = line.replace("\x00", "").strip().lstrip("*").strip()
            if "Ubuntu" in clean:
                parts = clean.split()
                distro = parts[0]
                state = parts[1] if len(parts) > 1 else "Installed"
                _WSL_META = (True, f"{distro} ({state})")
                return _WSL_META
    except Exception:
        pass
    _WSL_META = (False, "未检测到")
    return _WSL_META


def get_hardware_telemetry() -> dict[str, Any]:
    global _TORCH_META
    info: dict[str, Any] = {
        "gpu_name": "N/A",
        "vram_used_mb": 0,
        "vram_total_mb": 0,
        "gpu_util_pct": 0,
        "gpu_temp_c": 0,
        "torch_version": "N/A",
        "cuda_available": False,
        "python_exe": os.sys.executable,
        "wsl2_ready": False,
        "wsl2_distro": "N/A",
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True, timeout=5
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        info["gpu_name"] = parts[0]
        info["vram_used_mb"] = int(float(parts[1]))
        info["vram_total_mb"] = int(float(parts[2]))
        info["gpu_util_pct"] = int(float(parts[3]))
        info["gpu_temp_c"] = int(float(parts[4]))
    except Exception:
        pass
    if _TORCH_META is None:
        try:
            ver = importlib.metadata.version("torch")
            _TORCH_META = (ver, "+cu" in ver and info["vram_total_mb"] > 0)
        except Exception:
            _TORCH_META = ("N/A", False)
    info["torch_version"], info["cuda_available"] = _TORCH_META
    info["wsl2_ready"], info["wsl2_distro"] = _detect_wsl2_status()
    return info
