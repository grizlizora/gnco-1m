"""Wave 5 verification: zero-copy C ABI (libgnco) compile+run and 1-command CLI roundtrip."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

from gnco_1m.cli import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cabi_shared_library_compile_and_run(tmp_path: Path) -> None:
    """Builds libgnco cdylib, compiles tests/cabi_smoke.c, and verifies convergence."""
    subprocess.run(
        ["cargo", "build", "--release", "-p", "gnco-cabi"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
    lib_dir = PROJECT_ROOT / "target" / "release"
    include_dir = PROJECT_ROOT / "crates" / "gnco-cabi" / "include"
    smoke_src = PROJECT_ROOT / "tests" / "cabi_smoke.c"
    smoke_bin = tmp_path / "cabi_smoke_bin"

    sys_name = platform.system()
    if sys_name == "Windows":
        import pytest

        pytest.skip("POSIX cc -lgnco smoke link skipped on Windows MSVC (gnco.dll build verified above)")
    rpath_flag = f"-Wl,-rpath,{lib_dir}" if sys_name in ("Darwin", "Linux") else ""
    cmd = [
        "cc",
        "-O2",
        f"-I{include_dir}",
        str(smoke_src),
        f"-L{lib_dir}",
        "-lgnco",
        "-lm",
        "-o",
        str(smoke_bin),
    ]
    if rpath_flag:
        cmd.append(rpath_flag)
    subprocess.run(cmd, check=True, capture_output=True)
    proc = subprocess.run([str(smoke_bin)], check=True, capture_output=True, text=True)
    assert "cabi_smoke OK" in proc.stdout


def test_cli_optimize_roundtrip_with_certified_lower_bound(tmp_path: Path) -> None:
    """Verifies `gnco-1m optimize` emits valid JSON with certified Gap 1 dual lower bound."""
    in_file = tmp_path / "problem.json"
    out_file = tmp_path / "result.json"
    in_file.write_text(
        json.dumps(
            {
                "problem": "quadratic_quartic",
                "x0": [2.0, -1.5, 1.2, -2.1],
                "quad_diag": [-2.0, -3.0, -1.0, 2.0],
                "linear_b": [0.2, -0.3, 0.1, -0.5],
                "quartic_c": [1.0, 1.5, 0.8, 1.0],
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(
        ["optimize", "--input", str(in_file), "--output", str(out_file), "--budget", "80", "--seed", "7"]
    )
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["dim"] == 4 and data["evals"] <= 80
    assert data["certificate"]["certified"] is True
    assert data["certificate"]["lower_bound"] <= data["fun"] + data["certificate"]["fp_margin"]
