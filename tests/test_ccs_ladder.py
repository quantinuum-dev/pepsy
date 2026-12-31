"""Matched open-ladder protocols and truncation controls."""

import numpy as np
import pytest

from examples.ccs_ladder import ccs, dense, loops, score, temporal


def test_ladder_controls():
    ref = dense(4)
    np.testing.assert_allclose(ccs(4, 6), ref, atol=1e-13, rtol=0)
    np.testing.assert_allclose(temporal(4, 16), ref, atol=1e-12, rtol=0)
    assert np.linalg.norm(temporal(4, 4) - ref) > 1e-4
    assert np.linalg.norm(ccs(4, 4) - ref) > 1e-4
    assert np.linalg.norm(loops(4, 4) - ref) < np.linalg.norm(loops(4, 0) - ref)


def test_score_rejects_mismatched_and_duplicate_trajectories(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("control,4,1.23,456," + ",".join(map(str, dense(4))))
    assert list(score([path], 4))[0][2] == 0
    for inputs, steps in (([path], 2), ([path, path], 4)):
        with pytest.raises(ValueError):
            list(score(inputs, steps))
