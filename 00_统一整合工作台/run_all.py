"""CLI runner to execute all integrated Embodied AI simulations & benchmarks (process-isolated per engine)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HUB_DIR = Path(__file__).resolve().parent
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from registry import OUTPUTS_DIR, get_catalog_status, get_hardware_telemetry
from sim_engines import DEMO_SPECS, generate_benchmark_overview, run_demo


def _run_one_direct(demo_id: str) -> dict:
    try:
        res = run_demo(demo_id)
        return res
    except Exception as exc:
        return {
            "demo_id": demo_id,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1200:],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="具身智能统一工作台 —— 批量运行实测套件")
    parser.add_argument("--demo", type=str, default="all", help="all 或单个 demo id")
    parser.add_argument("--direct", action="store_true", help="在当前进程直接运行单个 demo")
    args = parser.parse_args()

    summary_path = OUTPUTS_DIR / "summary.json"
    summary: dict = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    if args.direct:
        res = _run_one_direct(args.demo)
        out_single = OUTPUTS_DIR / f"_res_{args.demo}.json"
        out_single.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        if res.get("status") == "ok":
            print(f"[OK] {args.demo}: {json.dumps(res.get('metrics', {}), ensure_ascii=False)}", flush=True)
            return 0
        print(f"[ERR] {args.demo}: {res.get('error')}\n{res.get('traceback', '')}", flush=True)
        return 1

    demos_to_run = list(DEMO_SPECS.keys()) if args.demo == "all" else [args.demo]
    results = summary.get("results", {})
    total_cnt = len(demos_to_run)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    for idx, demo_id in enumerate(demos_to_run, start=1):
        if demo_id not in DEMO_SPECS:
            print(f"[SKIP] Unknown demo: {demo_id}", flush=True)
            continue
        title = DEMO_SPECS[demo_id]["title"]
        print(f"\n{'='*68}\n>>> [{idx}/{total_cnt}] RUNNING DEMO: {demo_id} ({title})\n{'='*68}", flush=True)
        res_file = OUTPUTS_DIR / f"_res_{demo_id}.json"
        if res_file.exists():
            res_file.unlink()
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-u", str(HUB_DIR / "run_all.py"), "--demo", demo_id, "--direct"],
            cwd=str(HUB_DIR),
            env=env,
            timeout=300,
        )
        dt_sec = time.perf_counter() - t0
        if res_file.exists():
            results[demo_id] = json.loads(res_file.read_text(encoding="utf-8"))
            print(f">>> [{idx}/{total_cnt}] FINISHED {demo_id} in {dt_sec:.1f}s (status={results[demo_id].get('status')})", flush=True)
            try:
                res_file.unlink()
            except OSError:
                pass
        else:
            results[demo_id] = {
                "demo_id": demo_id,
                "status": "error",
                "error": f"Worker exited with code {proc.returncode} without writing result",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

        # Persist incremental summary + overview chart after EACH demo so UI & charts stay 100% synced
        overview_img = generate_benchmark_overview(results)
        payload = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "hardware": get_hardware_telemetry(),
            "overview_chart": overview_img,
            "results": results,
            "repos_summary": {"total": len(get_catalog_status(force_refresh=False))},
        }
        summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n>>> ALL DONE ({total_cnt}/{total_cnt}). Summary & overview chart synced to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
