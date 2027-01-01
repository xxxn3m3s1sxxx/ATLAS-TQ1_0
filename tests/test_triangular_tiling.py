"""
Triangular tiling unit test: validate causal mask zone classification
against brute-force per-element masking.

Three zones for tile (Q[b0:b1], K[s0:s1]):
  SKIP:    s0 >= b1       - all keys are future -> no compute needed
  DENSE:   s1 <= b0       - all keys are past   -> full compute, no masking
  PARTIAL: otherwise       - causal mask must be applied per-element

We verify that the tiled scores == naive scores for ALL (b,s) pairs.
"""
import numpy as np

TILE_B = 32
TILE_S = 32


def zone(b0, b1, s0, s1):
    if s0 >= b1:
        return "SKIP"
    if s1 <= b0:
        return "DENSE"
    return "PARTIAL"


def naive_scores(B, head_dim=128, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    q = rng.standard_normal((B, head_dim), dtype=np.float32)
    k = rng.standard_normal((B, head_dim), dtype=np.float32)
    scores = np.zeros((B, B), dtype=np.float32)
    for b in range(B):
        for s in range(B):
            if s > b:
                scores[b, s] = -1e9  # causal mask
            else:
                scores[b, s] = np.dot(q[b], k[s])
    return q, k, scores


def tiled_scores(q, k, B):
    scores = np.full((B, B), -1e9, dtype=np.float32)
    for b0 in range(0, B, TILE_B):
        b1 = min(b0 + TILE_B, B)
        for s0 in range(0, B, TILE_S):
            s1 = min(s0 + TILE_S, B)
            z = zone(b0, b1, s0, s1)
            if z == "SKIP":
                continue
            for bi in range(b0, b1):
                for si in range(s0, s1):
                    if z == "DENSE" or si <= bi:
                        scores[bi, si] = np.dot(q[bi], k[si])
                    else:
                        scores[bi, si] = -1e9
    return scores


def test_zones():
    """Validate tiled scores == naive for B=128."""
    rng = np.random.default_rng(42)
    B = 128
    q, k, ref = naive_scores(B, rng=rng)
    tiled = tiled_scores(q, k, B)

    mask = ref > -1e8
    np.testing.assert_allclose(
        tiled[mask],
        ref[mask],
        rtol=1e-5,
        atol=1e-5,
        err_msg="MISMATCH in valid (non-masked) scores",
    )

    inv_mask = ~mask
    assert np.all(tiled[inv_mask] == -1e9), "MISMATCH: masked cells should stay -1e9"
    print(f"[PASS] B={B}: {mask.sum()} valid scores match, {(~mask).sum()} masked cells correct")


def test_ring_buffer_equivalence():
    """Ring buffer indexing: raw_pos % buf_size maps logical positions for power-of-2."""
    rng = np.random.default_rng(123)
    B = 128
    buf_size = 256
    base = 64  # window [64, 192) fits inside power-of-two buffer without wrap

    q = rng.standard_normal((B, 64), dtype=np.float32)
    k = rng.standard_normal((B, 64), dtype=np.float32)

    ref = np.full((B, B), -1e9, dtype=np.float32)
    for b in range(B):
        for s in range(b + 1):
            ref[b, s] = np.dot(q[b], k[s])

    # Simulate ring-buffer stored positions: logical position p is at ring index p % buf_size.
    ring = np.full((B, B), -1e9, dtype=np.float32)
    for b0_raw in range(base, base + B, TILE_B):
        b0_seq = b0_raw % buf_size
        b1_seq = b0_seq + min(TILE_B, base + B - b0_raw)
        for s0_raw in range(base, b0_raw + TILE_B, TILE_S):
            s0_seq = s0_raw % buf_size
            s1_seq = s0_seq + min(TILE_S, base + B - s0_raw)
            for bi in range(min(TILE_B, b1_seq - b0_seq)):
                for si in range(min(TILE_S, s1_seq - s0_seq)):
                    b_ring = b0_seq + bi
                    s_ring = s0_seq + si
                    b_logical = b_ring - (base % buf_size)
                    s_logical = s_ring - (base % buf_size)
                    if 0 <= b_logical < B and 0 <= s_logical < B and s_ring <= b_ring:
                        ring[b_logical, s_logical] = np.dot(q[b_logical], k[s_logical])

    mask = ref > -1e8
    np.testing.assert_allclose(
        ring[mask],
        ref[mask],
        rtol=1e-5,
        atol=1e-5,
        err_msg="Ring buffer indexing mismatch",
    )
    print(f"[PASS] Ring buffer: base={base} buf={buf_size} - all scores match")


def test_zone_counts():
    """Verify SKIP/DENSE/PARTIAL tile counts follow the exact formulas."""
    for B in [32, 64, 128, 256, 512, 1024]:
        nt = B // 32
        counts = {"SKIP": 0, "DENSE": 0, "PARTIAL": 0}
        for b0 in range(0, B, 32):
            b1 = b0 + 32
            for s0 in range(0, B, 32):
                s1 = s0 + 32
                counts[zone(b0, b1, s0, s1)] += 1

        total = counts["SKIP"] + counts["DENSE"] + counts["PARTIAL"]
        expected_skip = nt * (nt - 1) // 2
        expected_dense = nt * (nt - 1) // 2
        expected_partial = nt
        assert counts["SKIP"] == expected_skip, (B, counts, expected_skip)
        assert counts["DENSE"] == expected_dense, (B, counts, expected_dense)
        assert counts["PARTIAL"] == expected_partial, (B, counts, expected_partial)
        assert total == nt * nt, (B, total, nt * nt)
        skip_pct = 100 * counts["SKIP"] / total
        print(
            f"B={B:4d}: SKIP={counts['SKIP']:4d} ({skip_pct:4.1f}%) "
            f"DENSE={counts['DENSE']:4d} PARTIAL={counts['PARTIAL']:4d} "
            f"total={total}"
        )


def main() -> int:
    test_zones()
    test_ring_buffer_equivalence()
    test_zone_counts()
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
