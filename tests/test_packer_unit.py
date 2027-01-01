import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atlas_packer_mappings import detect_arch  # noqa: E402
from pack_to_atlas import pack_tq1_base3  # noqa: E402

TQ1_MUL = np.array([1, 3, 9, 27, 81], dtype=np.uint32)


def _decode_tq1_base3(data: bytes, nrows: int, ncols: int) -> np.ndarray:
    packed_per_row = (ncols + 4) // 5
    out = np.zeros((nrows, ncols), dtype=np.int8)
    for r in range(nrows):
        row = data[r * packed_per_row:(r + 1) * packed_per_row]
        vals = []
        for byte in row:
            b = int(byte)
            for _ in range(5):
                vals.append((b % 3) - 1)
                b //= 3
        out[r, :] = np.array(vals[:ncols], dtype=np.int8)
    return out


def test_pack_tq1_base3_golden_minus1_0_1():
    data, packed_per_row = pack_tq1_base3(np.array([[-1, 0, 1]], dtype=np.int8), 3)
    assert data == bytes([129])
    assert packed_per_row == 1


def test_pack_tq1_base3_golden_five_trits_mixed():
    data, packed_per_row = pack_tq1_base3(np.array([[-1, 0, 1, -1, 0]], dtype=np.int8), 5)
    assert data == bytes([102])
    assert packed_per_row == 1


def test_pack_tq1_base3_golden_all_plus_one():
    data, _ = pack_tq1_base3(np.array([[1, 1, 1, 1, 1]], dtype=np.int8), 5)
    assert data == bytes([242])


def test_pack_tq1_base3_golden_all_minus_one():
    data, _ = pack_tq1_base3(np.array([[-1, -1, -1, -1, -1]], dtype=np.int8), 5)
    assert data == bytes([0])


def test_pack_tq1_base3_golden_all_zero():
    data, _ = pack_tq1_base3(np.array([[0, 0, 0, 0, 0]], dtype=np.int8), 5)
    assert data == bytes([121])


def test_pack_tq1_base3_ignores_columns_after_ncols_and_packs_two_rows():
    arr = np.array([[1, -1, 0, 1, -1, 99, 99], [-1, -1, 0, 0, 1, 99, 99]], dtype=np.int8)
    data, packed_per_row = pack_tq1_base3(arr, 5)
    assert data == bytes([65, 198])
    assert packed_per_row == 1


@pytest.mark.parametrize("ncols", [1, 2, 4, 5, 6, 7, 10, 13])
def test_pack_tq1_base3_roundtrip_random_ncols(ncols: int):
    rng = np.random.default_rng(1000 + ncols)
    nrows = 7
    ternary = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(nrows, ncols + 3))
    data, packed_per_row = pack_tq1_base3(ternary, ncols)

    assert isinstance(data, (bytes, bytearray))
    assert packed_per_row == (ncols + 4) // 5
    assert len(data) == nrows * packed_per_row

    restored = _decode_tq1_base3(bytes(data), nrows, ncols)
    assert np.array_equal(restored, ternary[:, :ncols])


def test_pack_tq1_base3_reference_impl_matches_multiple_seeds():
    for seed in [0, 1, 2, 99]:
        rng = np.random.default_rng(seed)
        nrows, ncols = 5, 11
        ternary = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(nrows, ncols))
        data, packed_per_row = pack_tq1_base3(ternary, ncols)

        expected = bytearray()
        codes = (ternary.astype(np.int32) + 1).astype(np.uint32)
        for row in range(nrows):
            for p in range(packed_per_row):
                s = p * 5
                chunk = codes[row, s:s + 5]
                padded = np.ones(5, dtype=np.uint32)
                padded[:len(chunk)] = chunk
                expected.append(int(np.dot(padded, TQ1_MUL)))
        assert bytes(data) == bytes(expected)
        assert packed_per_row == (ncols + 4) // 5


def test_detect_arch_minicpm_and_llama_fallback():
    cfg = {
        "hidden_size": 2304,
        "scale_depth": 1.4,
        "scale_emb": 12,
        "dim_model_base": 256,
        "architectures": ["MiniCPMForCausalLM"],
    }
    arch = detect_arch(cfg, ["model.layers.0.self_attn.q_proj.weight"])
    assert arch["stride"] == 9
    assert arch["quant_weight"] == "tq1_block_scaled"

    cfg2 = {"hidden_size": 4096, "num_hidden_layers": 32, "architectures": ["LlamaForCausalLM"]}
    arch2 = detect_arch(cfg2, [])
    assert arch2["stride"] == 9
    assert arch2["quant_weight"] == "tq1_block_scaled"


def test_pack_to_atlas_import_has_no_top_level_torch_import_ast():
    source = (REPO_ROOT / "pack_to_atlas.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_level_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            top_level_imports.append(node.module or "")
    assert "torch" not in top_level_imports
    assert not any(name == "torch" or name.startswith("torch.") for name in top_level_imports)


def test_pack_to_atlas_importable_without_torch_in_subprocess():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    code = (
        "import sys; "
        "sys.path.insert(0, r'{root}'); "
        "import pack_to_atlas; "
        "from pack_to_atlas import pack_tq1_base3; "
        "import numpy as np; "
        "data,_ = pack_tq1_base3(np.array([[-1,0,1]], dtype=np.int8), 3); "
        "assert data == bytes([129]); "
        "print('torch' in sys.modules)"
    ).format(root=str(REPO_ROOT))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.strip().splitlines()[-1] == "False"


def test_quantize_tq1_block_scaled_rejects_invalid_block_size():
    from pack_to_atlas import quantize_tq1_block_scaled

    x = np.array([[0.1, -0.2, 0.3, -0.4]], dtype=np.float16)
    with pytest.raises(ValueError, match="block_size must be a positive integer >= 1"):
        quantize_tq1_block_scaled(x, block_size=0)
    with pytest.raises(ValueError, match="block_size must be a positive integer >= 1"):
        quantize_tq1_block_scaled(x, block_size=-1)


def test_quantize_tq1_absmean_rejects_invalid_block_size():
    from pack_to_atlas import quantize_tq1_absmean

    x = np.array([[0.1, -0.2, 0.3, -0.4]], dtype=np.float16)
    with pytest.raises(ValueError, match="block_size must be a positive integer >= 1"):
        quantize_tq1_absmean(x, block_size=0)
    with pytest.raises(ValueError, match="block_size must be a positive integer >= 1"):
        quantize_tq1_absmean(x, block_size=-1)


def test_quantize_tq1_from_u8_packed_rejects_invalid_block_size():
    from pack_to_atlas import quantize_tq1_from_u8_packed

    tensor_u8 = np.zeros((1, 8), dtype=np.uint8)
    with pytest.raises(ValueError, match="block_size must be a positive integer >= 1"):
        quantize_tq1_from_u8_packed(tensor_u8, gamma=1.0, out_dim=4, block_size=0)
    with pytest.raises(ValueError, match="block_size must be a positive integer >= 1"):
        quantize_tq1_from_u8_packed(tensor_u8, gamma=1.0, out_dim=4, block_size=-1)


def test_quantize_tq1_block_scaled_accepts_positive_block_size():
    from pack_to_atlas import quantize_tq1_block_scaled

    x = np.array([[0.1, -0.2, 0.3, -0.4]], dtype=np.float16)
    data, packed_per_row, n_blocks, block_size, nrows = quantize_tq1_block_scaled(x, block_size=1)
    assert n_blocks == 4
    assert block_size == 1
    assert nrows == 1
    assert packed_per_row == 1
    assert isinstance(data, (bytes, bytearray))
