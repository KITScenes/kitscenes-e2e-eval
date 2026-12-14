"""Map compliance, numpy-only parts: 5 Hz grid from the origin, map frame, heading, footprint, aggregation."""
import numpy as np
import pytest

from kitscenes_e2e_eval.map_compliance import (CHECKS, MAP_METRICS, first_failure_s, footprint_corners, headings,
                                               keyframe_heading, map_grid, not_evaluated, summarize, to_world)
from kitscenes_e2e_eval.predictions import Prediction


def pred(hz, xy):
    return Prediction("s_0040", hz, np.asarray(xy, dtype=float))


def test_metric_names():
    assert MAP_METRICS == ("drivable_compliance_strict_3s", "drivable_compliance_paved_3s",
                           "lanelet_compliance_3s", "centerline_dist_3s")
    assert not any("surviv" in m for m in MAP_METRICS)


def test_grid_5hz_unchanged():
    xy = np.random.default_rng(0).normal(size=(15, 2))
    np.testing.assert_array_equal(map_grid(pred(5.0, xy)), xy)


def test_grid_10hz_every_second_point():
    xy = np.random.default_rng(1).normal(size=(30, 2))
    np.testing.assert_allclose(map_grid(pred(10.0, xy)), xy[1::2])


def test_grid_2hz_from_origin_not_extrapolated():
    # 2 Hz with a lateral kink: 0.2 s lies on the segment origin -> first point (paper ADE would extrapolate)
    g = map_grid(pred(2.0, [[5.0, 1.0], [10.0, 4.0], [15.0, 4.0], [20.0, 4.0], [25.0, 4.0], [30.0, 4.0]]))
    assert g.shape == (15, 2)
    np.testing.assert_allclose(g[0], [2.0, 0.4])
    np.testing.assert_allclose(g[4], [10.0, 4.0])      # 1.0 s = second predicted point, exact


def test_grid_stops_at_3s_and_needs_3s():
    assert map_grid(pred(2.0, np.ones((10, 2)))).shape == (15, 2)   # 5 s prediction: only up to 3 s
    assert map_grid(pred(2.0, np.ones((5, 2)))) is None              # 2.5 s: horizon not reached


def test_to_world_and_heading():
    pose = [100.0, 50.0, 3.0, 0.0, 0.0, np.pi / 2]                  # facing map +y
    np.testing.assert_allclose(to_world(np.array([[1.0, 0.0], [0.0, 2.0]]), pose), [[100.0, 51.0], [98.0, 50.0]],
                               atol=1e-12)
    assert keyframe_heading(pose) == pytest.approx(np.pi / 2)


def test_heading_straight_and_standstill():
    xy = np.column_stack([np.arange(1, 6) * 2.0, np.zeros(5)])
    np.testing.assert_allclose(headings(xy, [0.0, 0.0], 0.3), 0.0)  # moving: direction of travel
    still = np.zeros((4, 2))
    np.testing.assert_allclose(headings(still, [0.0, 0.0], 0.3), 0.3)  # standing: keyframe heading kept


def test_heading_window_five_points():
    xy = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0], [6.0, 0.0], [6.0, 5.0]])
    # last point: mean of the previous 5 points (2..6, 0) = (4, 0) -> direction (2, 5)
    assert headings(xy, [0.0, 0.0], 0.0)[-1] == pytest.approx(np.arctan2(5.0, 2.0))


def test_footprint_box():
    c = footprint_corners(np.array([[0.0, 0.0]]), np.array([0.0]))
    np.testing.assert_allclose(c["fl"], [[2.7, 0.975]])
    np.testing.assert_allclose(c["br"], [[-2.7, -0.975]])
    c = footprint_corners(np.array([[0.0, 0.0]]), np.array([np.pi / 2]))
    np.testing.assert_allclose(c["fr"], [[0.975, 2.7]], atol=1e-12)


def test_first_failure_any_corner():
    t = np.array([0.2, 0.4, 0.6])
    ok = {"fl": [True, True, False], "fr": [True, False, True]}
    assert first_failure_s(ok, t) == 0.4
    assert first_failure_s({"fl": [True] * 3}, t) is None


def _rec(fails, cl):
    return {"first_failure_s": dict(zip(CHECKS, fails)), "centerline_dist_3s": cl}


def test_summarize():
    s = summarize({"a": _rec([None, None, None], 0.2), "b": _rec([1.0, None, 0.6], 0.4),
                   "c": _rec([None, None, 2.0], 0.9), "d": _rec([0.2, 0.2, 0.2], 0.3)})
    assert s["drivable_compliance_strict_3s"] == 50.0
    assert s["drivable_compliance_paved_3s"] == 75.0
    assert s["lanelet_compliance_3s"] == 25.0
    assert s["centerline_dist_3s"] == pytest.approx(0.35)


def test_summarize_none_if_horizon_missing():
    assert all(v is None for v in summarize({"a": _rec([None] * 3, 0.1), "b": None}).values())


def test_not_evaluated():
    r = not_evaluated()
    assert r["evaluated"] is False and all(r[m] is None for m in MAP_METRICS)
