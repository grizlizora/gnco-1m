"""1-command cross-OS CLI: `gnco-1m optimize`, `bench`, `verify-hw`, and `external-bench`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from gnco_1m.cli_problems import build_cli_problem
from gnco_1m.contracts import OptimizerConfig
from gnco_1m.kernels import detect_device
from gnco_1m.optimizer import GNCO1M


def _git_sha() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def _cmd_optimize(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.input).read_text(encoding="utf-8"))
    x0, fg, cert_qq = build_cli_problem(spec, args.seed)
    dev = detect_device(args.device)
    cfg = OptimizerConfig(seed=args.seed, max_evals=args.budget, device=args.device)
    res = GNCO1M(cfg).minimize(fg, x0, cert_quad_quartic=cert_qq)
    c = res.certificate
    payload: dict[str, Any] = {
        "git_sha": _git_sha(), "seed": res.seed, "device": dev.backend, "dim": int(x0.shape[0]),
        "fun": res.fun, "grad_norm": res.grad_norm, "evals": res.evals, "wall_seconds": res.wall_seconds,
        "peak_memory_bytes": res.peak_memory_bytes, "peak_rss_bytes": res.peak_rss_bytes,
        "amortized_ratio": res.amortized_ratio,
        "certificate": {
            "lower_bound": c.lower_bound, "duality_gap": c.duality_gap,
            "fp_margin": c.fp_margin, "certified": c.certified,
        },
    }
    if args.output or x0.shape[0] <= 32:
        payload["x"] = res.x.tolist()
    else:
        payload["x_preview"], payload["x_l2_norm"] = res.x[:8].tolist(), float(np.linalg.norm(res.x))
    text = json.dumps(payload, indent=2)
    Path(args.output).write_text(text + "\n", encoding="utf-8") if args.output else print(text)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from gnco_1m.benchmarks.harness import run_benchmark_suite

    text = json.dumps(run_benchmark_suite(suite=args.suite, seed=args.seed, device=args.device), indent=2)
    Path(args.output).write_text(text + "\n", encoding="utf-8") if args.output else print(text)
    return 0


def _cmd_verify_hw(args: argparse.Namespace) -> int:
    from gnco_1m.benchmarks.hw_verify import parse_scales, run_hw_verification

    scales = parse_scales(args.scales if args.scales else args.scale)
    return run_hw_verification(scales=scales, iters=args.iters, output=args.output, mini_gpt=args.mini_gpt)


def _cmd_external(args: argparse.Namespace) -> int:
    from gnco_1m.benchmarks.external_runner import run_external_benchmarks

    run_external_benchmarks(suites_raw=args.suites, output=args.output)
    return 0


def main(argv: list[str] | None = None) -> int:
    dev_choices = ["auto", "cpu", "cuda", "rocm", "xpu", "mps", "tpu", "directml"]
    parser = argparse.ArgumentParser(prog="gnco-1m", description="GNCO-1M Global Optimizer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_opt = sub.add_parser("optimize", help="Optimize a JSON problem and emit certified result")
    p_opt.add_argument("--input", required=True)
    p_opt.add_argument("--output", default=None)
    p_opt.add_argument("--device", default="auto", choices=dev_choices)
    p_opt.add_argument("--budget", type=int, default=200)
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.set_defaults(func=_cmd_optimize)
    p_bench = sub.add_parser("bench", help="Run honest shifted+rotated benchmark suites")
    p_bench.add_argument("--suite", default="smoke", choices=["smoke", "stress", "cec2013", "ablation", "all"])
    p_bench.add_argument("--device", default="auto", choices=dev_choices)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--output", default=None)
    p_bench.set_defaults(func=_cmd_bench)
    p_hw = sub.add_parser("verify-hw", help="Verify hardware parity, CUDA Graph / TPU jaxpr & scaling")
    p_hw.add_argument("--scale", default="1e7", help="Single scale (used if --scales is omitted)")
    p_hw.add_argument("--scales", default=None, help="Comma-separated scales, e.g. 1e6,1e7,5e7")
    p_hw.add_argument("--iters", type=int, default=20)
    p_hw.add_argument("--mini-gpt", action="store_true", help="Also run stochastic mini-batch Transformer bench")
    p_hw.add_argument("--output", default=None)
    p_hw.set_defaults(func=_cmd_verify_hw)
    p_ext = sub.add_parser("external-bench", help="Run official external CPU suites (BBOB, UCI, MGH)")
    p_ext.add_argument("--suites", default="bbob,uci,mgh", help="Comma-separated: bbob,uci,mgh")
    p_ext.add_argument("--output", default=None)
    p_ext.set_defaults(func=_cmd_external)
    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    sys.exit(main())
