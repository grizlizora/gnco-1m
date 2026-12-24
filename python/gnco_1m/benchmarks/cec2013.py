"""Thin ctypes loader for cpp/cec2013_bridge (IEEE CEC 2013 LSGO F1-F15, K2, K6)."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

from gnco_1m.contracts import FloatArray, validate_vector

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_WORKSPACE_ROOT = _PROJECT_ROOT.parent
_DEFAULT_DATA_DIR = Path(
    os.environ.get(
        "CEC2013_DATA_DIR",
        str(_WORKSPACE_ROOT / "dmolina_cec2013lsgo" / "cec2013lsgo" / "cdatafiles"),
    )
)


def _bridge_lib_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return _PROJECT_ROOT / "cpp" / "cec2013_bridge" / f"libcec2013_bridge.{ext}"


def cec2013_available() -> bool:
    return _bridge_lib_path().exists() and (_DEFAULT_DATA_DIR / "F1-xopt.txt").is_file()


class CEC2013Function:
    """Zero-duplication wrapper over official C++ IEEE CEC 2013 LSGO benchmark F1..F15."""

    def __init__(self, func_id: int, data_dir: Path | None = None) -> None:
        if not 1 <= func_id <= 15:
            raise ValueError(f"CEC 2013 LSGO func_id must be in 1..15, got {func_id}")
        lib_path = _bridge_lib_path()
        if not lib_path.exists():
            raise FileNotFoundError(f"CEC2013 bridge not built: run cpp/cec2013_bridge/build.sh ({lib_path})")
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.cec2013_create.argtypes = [ctypes.c_int, ctypes.c_char_p]
        self._lib.cec2013_create.restype = ctypes.c_void_p
        self._lib.cec2013_dim.argtypes = [ctypes.c_void_p]
        self._lib.cec2013_dim.restype = ctypes.c_int
        self._lib.cec2013_bounds.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
        ]
        self._lib.cec2013_bounds.restype = ctypes.c_int
        self._lib.cec2013_eval.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self._lib.cec2013_eval.restype = ctypes.c_double
        self._lib.cec2013_free.argtypes = [ctypes.c_void_p]

        d_dir = str(data_dir or _DEFAULT_DATA_DIR).encode("utf-8")
        self._handle: int | None = self._lib.cec2013_create(func_id, d_dir)
        if not self._handle:
            raise RuntimeError(f"failed to initialize CEC2013 F{func_id}")
        self.func_id = func_id
        self.dim = int(self._lib.cec2013_dim(self._handle))
        lo, hi = ctypes.c_double(), ctypes.c_double()
        self._lib.cec2013_bounds(self._handle, ctypes.byref(lo), ctypes.byref(hi))
        self.bounds = (float(lo.value), float(hi.value))

    def __call__(self, x: FloatArray) -> float:
        if not self._handle:
            raise RuntimeError("CEC2013Function handle already closed")
        arr = validate_vector(x, expected_dim=self.dim, name="x")
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        return float(self._lib.cec2013_eval(self._handle, ptr))

    def close(self) -> None:
        if self._handle:
            self._lib.cec2013_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
