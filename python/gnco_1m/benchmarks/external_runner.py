"""Unified runner & summary printer for `gnco-1m external-bench` (BBOB + UCI + MGH)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from gnco_1m.benchmarks.external_bbob import run_bbob_benchmark
from gnco_1m.benchmarks.external_mgh import run_mgh_benchmark
from gnco_1m.benchmarks.external_uci import run_uci_benchmark


def _git_sha() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def run_external_benchmarks(
    suites_raw: str = "bbob,uci,mgh", output: str | None = None,
) -> dict[str, Any]:
    """Executes selected external industry benchmarks (BBOB, UCI, MGH) and writes JSON report."""
    t0 = time.perf_counter()
    wanted = [s.strip().lower() for s in suites_raw.split(",") if s.strip()]
    payload: dict[str, Any] = {
        "git_sha": _git_sha(),
        "zero_posthoc_offset": True,
        "suites": {},
    }
    if "bbob" in wanted:
        payload["suites"]["bbob"] = run_bbob_benchmark()
    if "uci" in wanted:
        payload["suites"]["uci"] = run_uci_benchmark()
    if "mgh" in wanted:
        payload["suites"]["mgh"] = run_mgh_benchmark()
    payload["elapsed_seconds"] = round(time.perf_counter() - t0, 3)

    if output:
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _print_summary(payload)
    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    suites = payload.get("suites", {})
    print(f"[GNCO-1M External Bench] elapsed={payload['elapsed_seconds']:.2f}s zero_posthoc_offset=True")
    if "bbob" in suites and "skipped" not in suites["bbob"]:
        b = suites["bbob"]
        print(
            f"  COCO/BBOB (24 funcs, d={b['dim']}, {b['instances']} inst, {b['max_evals']} evals): "
            f"#1 wins = {b['gnco_rank1_wins']}/{b['total_functions']} | vs={b['gnco_win_rate_vs']}"
        )
    if "uci" in suites and "skipped" not in suites["uci"]:
        for ds in suites["uci"]["datasets"]:
            g = ds["methods"]["GNCO-1M"]
            aw = ds["methods"]["AdamW"]
            lb = ds["methods"]["L-BFGS"]
            print(
                f"  UCI {ds['dataset']} (5 seeds): "
                f"GNCO={g['test_acc_mean_pct']:.2f}%±{g['test_acc_std_pct']:.2f}% (loss {g['train_loss_mean']:.4f}) | "
                f"L-BFGS={lb['test_acc_mean_pct']:.2f}% | AdamW={aw['test_acc_mean_pct']:.2f}%"
            )
    if "mgh" in suites:
        m = suites["mgh"]
        print(
            f"  MGH-1981 (10 funcs, {m['max_evals']} evals): "
            f"#1 wins = {m['gnco_rank1_wins']}/{m['total_functions']} | vs={m['gnco_win_rate_vs']}"
        )
