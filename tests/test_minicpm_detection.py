import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_packer_mappings import detect_arch, MINICPM, LLAMA


def test_minicpm_detected():
    cfg = {
        "hidden_size": 2304,
        "scale_depth": 1.4,
        "scale_emb": 12,
        "dim_model_base": 256,
        "architectures": ["MiniCPMForCausalLM"],
    }
    arch = detect_arch(cfg, ["model.layers.0.self_attn.q_proj.weight"])
    assert arch is MINICPM, f"Expected MINICPM, got {arch}"
    print(f"MiniCPM detected OK | stride={arch['stride']} quant={arch['quant_weight']}")


def test_llama_fallback():
    cfg2 = {"hidden_size": 4096, "num_hidden_layers": 32, "architectures": ["LlamaForCausalLM"]}
    arch2 = detect_arch(cfg2, [])
    assert arch2 is LLAMA, f"Expected LLAMA, got {arch2}"
    print(f"Standard Llama OK | stride={arch2['stride']}")


def test_minicpm_in_arch_registry():
    arch_registry = detect_arch.__globals__.get("ARCH_REGISTRY", {})
    assert "minicpm" in arch_registry, "MINICPM not in ARCH_REGISTRY"
    print("MINICPM in ARCH_REGISTRY OK")


def main() -> int:
    test_minicpm_detected()
    test_llama_fallback()
    test_minicpm_in_arch_registry()
    print("\nAll checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
