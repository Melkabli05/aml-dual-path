"""Unit tests for the tx_id -> matrix-row alignment helper used by M1 loading."""

import numpy as np
import pytest

from aml_dual_path.models.m1_fast_path import _as_slice, _TxRowIndex


@pytest.mark.parametrize(
    "tx_ids",
    [
        np.arange(10, 20),  # contiguous
        np.array([15, 11, 19, 10, 13]),  # dense LUT, unsorted
        np.array([5, 10_000_000, 3, 99_000_000]),  # sparse -> binary search
    ],
)
def test_match_maps_every_split_tx_to_its_row(tx_ids: np.ndarray) -> None:
    index = _TxRowIndex(tx_ids)
    candidates = np.concatenate([tx_ids, [-1, 2_000_000_000]])
    src, dst = index.match(candidates)
    np.testing.assert_array_equal(tx_ids[dst], candidates[src])
    assert len(src) == len(tx_ids)


def test_as_slice() -> None:
    assert _as_slice(np.array([3, 4, 5])) == slice(3, 6)
    assert _as_slice(np.array([3, 5])) is None
    assert _as_slice(np.array([], dtype=int)) is None
