"""Test configuration and fixtures."""

import ctypes
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

_DLL_TEST_FILES = [
    "test_bonsai8b_tq2.py",
    "test_coherence.py",
    "test_e2e_pipeline.py",
    "test_fuzz.py",
    "test_matmul_parity.py",
    "test_mock_model.py",
    "test_omp_stress.py",
    "test_regression.py",
    "test_v2106_sonde.py",
    "test_v2lite.py",
]


def _native_dll_loadable() -> bool:
    """Try to load the native ATLAS library. Returns True only when load succeeds."""
    env_path = os.environ.get("ATLAS_DLL")
    candidates = []
    if env_path:
        candidates.append(env_path)
    lib_name = "atlas.dll" if os.name == "nt" else "libatlas.so"
    candidates.append(os.path.join(PROJECT_ROOT, lib_name))

    for path in candidates:
        try:
            ctypes.CDLL(path)
            return True
        except OSError:
            continue
    return False


collect_ignore = ["crash_test.py"]
if not _native_dll_loadable():
    collect_ignore.extend(_DLL_TEST_FILES)


def has_dll() -> bool:
    """Check if atlas.dll is available in project root."""
    dll_path = os.path.join(PROJECT_ROOT, "atlas.dll")
    return os.path.exists(dll_path)


def has_model() -> str | None:
    """Check for .atlas model files in project root."""
    for f in os.listdir(PROJECT_ROOT):
        if f.endswith(".atlas"):
            return os.path.join(PROJECT_ROOT, f)
    return None
