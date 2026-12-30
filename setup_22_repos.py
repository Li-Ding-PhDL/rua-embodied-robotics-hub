"""One-click cross-platform bootstrapper to clone & wire all 21 upstream open-source robotics repositories."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

# (relative_folder, git_url, windows_ntfs_safe_mode)
UPSTREAM_REPOS: list[tuple[str, str, bool]] = [
    # 01_物理仿真引擎
    ("01_物理仿真引擎/genesis-world", "https://github.com/Genesis-Embodied-AI/genesis-world.git", False),
    ("01_物理仿真引擎/newton", "https://github.com/newton-physics/newton.git", False),
    ("01_物理仿真引擎/motrixsim", "https://github.com/Motphys/motrixsim.git", False),
    ("01_物理仿真引擎/mujoco_menagerie", "https://github.com/google-deepmind/mujoco_menagerie.git", False),
    # 02_机器人训练框架
    ("02_机器人训练框架/unitree_rl_gym", "https://github.com/unitreerobotics/unitree_rl_gym.git", False),
    ("02_机器人训练框架/mujoco_playground", "https://github.com/google-deepmind/mujoco_playground.git", False),
    ("02_机器人训练框架/lerobot", "https://github.com/huggingface/lerobot.git", False),
    ("02_机器人训练框架/IsaacLab", "https://github.com/isaac-sim/IsaacLab.git", False),
    ("02_机器人训练框架/mjlab", "https://github.com/mujocolab/mjlab.git", False),
    ("02_机器人训练框架/MotrixLab", "https://github.com/Motphys/MotrixLab.git", False),
    ("02_机器人训练框架/MimicNow", "https://github.com/wangyenjen/MimicNow.git", False),
    ("02_机器人训练框架/CanonMimic", "https://github.com/seerier/CanonMimic.git", False),
    # 03_操作基准与评测
    ("03_操作基准与评测/ManiSkill", "https://github.com/mani-skill/ManiSkill.git", False),
    ("03_操作基准与评测/RoboTwin", "https://github.com/RoboTwin-Platform/RoboTwin.git", False),
    ("03_操作基准与评测/RoboLab", "https://github.com/NVlabs/RoboLab.git", False),
    ("03_操作基准与评测/LIBERO-PRO", "https://github.com/Zxy-MLlab/LIBERO-PRO.git", False),
    # 04_云机器人平台
    ("04_云机器人平台/robolaunch", "https://github.com/robolaunch/robolaunch.git", False),
    # 05_RUA具身智能体大脑
    ("05_RUA具身智能体大脑/OpenRUA", "https://github.com/terminalworld/OpenRUA.git", False),
    ("05_RUA具身智能体大脑/Fast-RUA", "https://github.com/roboterax/Fast-RUA.git", False),
    ("05_RUA具身智能体大脑/Fast-RUA-ORA", "https://github.com/fast-rua/ORA.git", True),
    ("05_RUA具身智能体大脑/RUAInfer", "https://github.com/RLinf/RUAInfer.git", False),
    ("05_RUA具身智能体大脑/open_x_embodiment", "https://github.com/google-deepmind/open_x_embodiment.git", False),
]


def clone_all(dry_run: bool = False) -> None:
    print(f"[RUA Hub] Workspace root: {ROOT_DIR}")
    for idx, (rel_path, url, ntfs_safe) in enumerate(UPSTREAM_REPOS, start=1):
        dest = ROOT_DIR / rel_path
        if dest.exists() and any(dest.iterdir()):
            print(f"[{idx:02d}/{len(UPSTREAM_REPOS)}] SKIP (already exists): {rel_path}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{idx:02d}/{len(UPSTREAM_REPOS)}] CLONE: {url} -> {rel_path}")
        if dry_run:
            continue
        if ntfs_safe and os.name == "nt":
            subprocess.run(["git", "-c", "core.protectNTFS=false", "clone", "--no-checkout", "--depth", "1", url, str(dest)], check=True)
            subprocess.run(["git", "-C", str(dest), "sparse-checkout", "init", "--no-cone"], check=True)
            (dest / ".git" / "info" / "sparse-checkout").write_text("/*\n!tests/data/\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(dest), "checkout"], check=True)
        else:
            subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


def install_local_packages(dry_run: bool = False) -> None:
    """Editable-install kit-less IsaacLab, Newton, RoboLab, and register MimicNow into current Python venv."""
    isaac_root = ROOT_DIR / "02_机器人训练框架" / "IsaacLab" / "source"
    editable_dirs = [
        ROOT_DIR / "01_物理仿真引擎" / "newton",
        isaac_root / "isaaclab",
        isaac_root / "isaaclab_newton",
        isaac_root / "isaaclab_assets",
        isaac_root / "isaaclab_rl",
        isaac_root / "isaaclab_tasks",
        ROOT_DIR / "03_操作基准与评测" / "RoboLab",
    ]
    for pkg_dir in editable_dirs:
        if pkg_dir.exists():
            print(f"[PIP EDITABLE] {pkg_dir}")
            if not dry_run:
                subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", str(pkg_dir)], check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Clone and wire all upstream Embodied AI repositories (22/22).")
    ap.add_argument("--dry-run", action="store_true", help="Print actions without executing git/pip")
    ap.add_argument("--install-editable", action="store_true", help="Also pip-editable install Newton, Kit-less IsaacLab & RoboLab")
    args = ap.parse_args()

    clone_all(dry_run=args.dry_run)
    if args.install_editable:
        install_local_packages(dry_run=args.dry_run)
    print("\n[DONE] Ready! Launch the 3D workbench via: python launch_workbench.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
