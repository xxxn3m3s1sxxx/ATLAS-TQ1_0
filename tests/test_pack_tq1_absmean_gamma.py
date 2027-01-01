import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pack_to_atlas import quantize_tq1_absmean  # noqa: E402


def _weights():
    return np.array([[1.0, -1.0, 0.5, -0.5]], dtype=np.float16)


@pytest.mark.parametrize("gamma", [float("nan"), float("inf"), float("-inf"), -1.0, 0.0, True, False])
def test_quantize_tq1_absmean_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError, match="gamma"):
        quantize_tq1_absmean(_weights(), gamma=gamma, block_size=4)


def test_quantize_tq1_absmean_accepts_valid_gamma():
    data, packed_per_row, n_blocks, block_size, nrows = quantize_tq1_absmean(_weights(), gamma=0.5, block_size=4)
    assert nrows == 1
    assert n_blocks == 1
    assert block_size == 4
    assert packed_per_row == 1
    assert isinstance(data, (bytes, bytearray))
    assert len(data) == 3 + 2 * nrows * n_blocks + nrows * packed_per_row
