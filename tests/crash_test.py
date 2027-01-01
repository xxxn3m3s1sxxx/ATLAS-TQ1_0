import argparse
import ctypes
import os
import sys
from pathlib import Path


def _lib_path(repo_root: Path) -> Path:
    env_path = os.environ.get("ATLAS_DLL")
    if env_path:
        return Path(env_path)
    lib_name = "atlas.dll" if os.name == "nt" else "libatlas.so"
    return repo_root / lib_name


def _load_lib(lib_path: Path):
    if not lib_path.exists():
        raise FileNotFoundError(f"native library not found: {lib_path}")
    d = ctypes.CDLL(str(lib_path))
    d.atlas_load.restype = ctypes.c_void_p
    d.atlas_load.argtypes = [ctypes.c_char_p]
    d.atlas_free.argtypes = [ctypes.c_void_p]
    d.atlas_decompress_all.restype = None
    d.atlas_decompress_all.argtypes = [ctypes.c_void_p]
    d.atlas_decompress_ttype5.restype = None
    d.atlas_decompress_ttype5.argtypes = [ctypes.c_void_p]
    d.atlas_set_num_threads.argtypes = [ctypes.c_int]
    d.atlas_set_seed.argtypes = [ctypes.c_uint64]
    d.atlas_quantize_lmhead.restype = None
    d.atlas_quantize_lmhead.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    d.atlas_prefetch_int8.restype = None
    d.atlas_prefetch_int8.argtypes = [ctypes.c_void_p]
    d.atlas_get_tensor_count.restype = ctypes.c_int
    d.atlas_get_tensor_count.argtypes = [ctypes.c_void_p]
    d.atlas_set_base_seq_len.restype = None
    d.atlas_set_base_seq_len.argtypes = [ctypes.c_void_p, ctypes.c_int]
    d.atlas_generate.restype = ctypes.c_int
    d.atlas_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return d


def _run_once(d, model_path: Path, label: str) -> int:
    m = d.atlas_load(os.fsencode(str(model_path)))
    assert m
    d.atlas_decompress_all(m)
    d.atlas_decompress_ttype5(m)
    nt = d.atlas_get_tensor_count(m)
    d.atlas_quantize_lmhead(m, nt - 1, 0)
    d.atlas_prefetch_int8(m)
    d.atlas_set_num_threads(2)
    d.atlas_set_seed(42)
    inp = (ctypes.c_int * 1)(1)
    out = (ctypes.c_int * 10)()
    n = d.atlas_generate(m, inp, 1, 512, 10, 0.0, 1, 1.0, 1.0, 0, 0, out, None, None, None, None)
    assert n > 0
    d.atlas_free(m)
    print(f"  {label}: {n} tokens")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manual repro for atlas_generate load/generate crash")
    parser.add_argument("--model", default=None, help="Path to .atlas model file")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    model_path = Path(args.model) if args.model else repo_root / "tests" / "falcon3_v6.atlas"
    lib_path = _lib_path(repo_root)

    try:
        d = _load_lib(lib_path)
    except OSError as exc:
        print(f"Failed to load native library: {exc}", file=sys.stderr)
        return 2

    if not model_path.exists():
        print(f"Model fixture not found: {model_path}", file=sys.stderr)
        return 2

    # TEST 1: inline literal-like fixed path
    print("TEST 1: inline literal")
    n = _run_once(d, model_path, "OK")

    # TEST 2: variable (was crashing?)
    print("TEST 2: variable bytes")
    name = model_path
    m = d.atlas_load(os.fsencode(str(name)))
    assert m
    d.atlas_decompress_all(m)
    d.atlas_decompress_ttype5(m)
    nt = d.atlas_get_tensor_count(m)
    d.atlas_quantize_lmhead(m, nt - 1, 0)
    d.atlas_prefetch_int8(m)
    d.atlas_set_num_threads(2)
    d.atlas_set_seed(42)
    inp = (ctypes.c_int * 1)(1)
    out = (ctypes.c_int * 10)()
    n = d.atlas_generate(m, inp, 1, 512, 10, 0.0, 1, 1.0, 1.0, 0, 0, out, None, None, None, None)
    assert n > 0
    d.atlas_free(m)
    print(f"  OK: {n} tokens")

    # TEST 3: for loop
    print("TEST 3: for loop")
    for name in ["falcon3_v6"]:
        m = d.atlas_load(os.fsencode(str(model_path)))
        assert m
        d.atlas_decompress_all(m)
        d.atlas_decompress_ttype5(m)
        nt = d.atlas_get_tensor_count(m)
        d.atlas_quantize_lmhead(m, nt - 1, 0)
        d.atlas_prefetch_int8(m)
        d.atlas_set_num_threads(2)
        d.atlas_set_seed(42)
        inp = (ctypes.c_int * 1)(1)
        out = (ctypes.c_int * 10)()
        n = d.atlas_generate(m, inp, 1, 512, 10, 0.0, 1, 1.0, 1.0, 0, 0, out, None, None, None, None)
        assert n > 0
        d.atlas_free(m)
        print(f"  {name}: {n} OK")

    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
