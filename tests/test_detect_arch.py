import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atlas_packer_mappings import detect_arch  # noqa: E402


def test_detect_arch_accepts_one_shot_tensor_iterable():
    cfg = {"model_type": "llama"}
    tensors = (
        t
        for t in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.weight_scale",
        ]
    )

    arch = detect_arch(cfg, tensors)

    assert arch.get("input_format") == "uint8_packed"
    assert arch.get("sub_row_bit_invert") is True
