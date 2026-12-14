"""Collision, numpy-only parts: occupancy cells, box test, recorded frame, first collision, aggregation."""
import numpy as np

from kitscenes_e2e_eval.collision import (COLLISION_METRICS, box_in_recorded_frame, first_collision, grid_frames,
                                          in_box, not_evaluated, occupied_cells, summarize)


def cluster(x, y, n=5, z=-1.0):
    """n points in the 0.25 m cell around (x, y), inside the obstacle band."""
    return np.array([[x + 0.01 * i, y + 0.01 * i, z] for i in range(n)])


def test_metric_names():
    assert COLLISION_METRICS == ("collision_free_3s",)


def test_cell_needs_three_points_and_the_band():
    assert len(occupied_cells(cluster(10.1, 0.1, n=2))) == 0
    np.testing.assert_allclose(occupied_cells(cluster(10.1, 0.1, n=3)), [[10.125, 0.125]])
    assert len(occupied_cells(cluster(10.1, 0.1, z=0.3))) == 0     # above the band (overhanging)
    assert len(occupied_cells(cluster(10.1, 0.1, z=-1.8))) == 0    # below the band (road)


def test_cells_of_the_recorded_vehicle_dropped():
    assert len(occupied_cells(cluster(1.0, 0.1))) == 0
    assert len(occupied_cells(cluster(3.1, 0.1))) == 1             # just ahead of its 2.7 m front


def test_no_lateral_limit():
    assert len(occupied_cells(cluster(5.1, 30.1))) == 1             # the paper cropped at |y| = 25 m


def test_box_edges_and_rotation():
    pts = np.array([[2.7, 0.0], [2.8, 0.0], [-2.7, 0.975], [0.0, 1.0]])
    np.testing.assert_array_equal(in_box(pts, (0, 0), 0.0), [True, False, True, False])
    np.testing.assert_array_equal(in_box(np.array([[0.0, 2.6], [2.0, 0.0]]), (0, 0), np.pi / 2), [True, False])


def test_recorded_frame():
    # recorded vehicle 10 m ahead, turned left by 90 deg; prediction 12 m ahead, heading straight
    c, y = box_in_recorded_frame(np.array([[12.0, 0.0]]), np.array([0.0]), np.array([[10, 0, 0, 0, 0, np.pi / 2]]))
    np.testing.assert_allclose(c, [[0.0, -2.0]], atol=1e-12)
    np.testing.assert_allclose(y, [-np.pi / 2])


def test_first_collision_time_direction_and_missing_sweeps():
    t = np.array([0.2, 0.4, 0.6])
    centres, yaws = np.zeros((3, 2)), np.zeros(3)
    free, ahead, behind = np.array([[10.0, 0.0]]), np.array([[2.0, 0.0]]), np.array([[-2.0, 0.5]])
    assert first_collision(centres, yaws, [free, free, free], t) == {"first_collision_s": None, "direction": None}
    assert first_collision(centres, yaws, [free, ahead, behind], t) == {"first_collision_s": 0.4, "direction": "frontal"}
    assert first_collision(centres, yaws, [behind, ahead, free], t)["direction"] == "rear"
    both = np.vstack([ahead, behind])
    assert first_collision(centres, yaws, [both, free, free], t)["direction"] == "mixed_or_side"
    r = first_collision(centres, yaws, [None, free, ahead], t)
    assert r == {"first_collision_s": 0.6, "direction": "frontal", "unchecked_s": [0.2]}


def test_grid_frames():
    assert grid_frames({"keyframe": 40}) == list(range(42, 71, 2))


def test_summary():
    s = summarize({"a": {"first_collision_s": None, "direction": None},
                   "b": {"first_collision_s": 1.2, "direction": "rear"},
                   "c": {"first_collision_s": None, "direction": None},
                   "d": {"first_collision_s": 0.4, "direction": "frontal"}})
    assert s["collision_free_3s"] == 50.0
    assert s["collisions_by_direction"] == {"frontal": 1, "rear": 1, "mixed_or_side": 0}
    assert summarize({"a": None})["collision_free_3s"] is None
    assert not_evaluated()["evaluated"] is False


def test_cache_round_trip_and_key(tmp_path):
    from kitscenes_e2e_eval.collision import _load_layers, _save_layers, cache_folder

    layers = [occupied_cells(np.vstack([cluster(10.1, 0.1), cluster(-30.6, 12.4)])), None, np.zeros((0, 2))]
    _save_layers(tmp_path / "r.npz", layers)
    back = _load_layers(tmp_path / "r.npz")
    np.testing.assert_array_equal(back[0], layers[0])
    assert back[1] is None and back[2].shape == (0, 2)
    a = cache_folder(tmp_path, {"meta": {"dataset_release": "v2.0.0", "orientation": "imu_refined"}})
    b = cache_folder(tmp_path, {"meta": {"dataset_release": "v2.0.0", "orientation": "poses_txt"}})
    assert a != b and (a / "params.json").exists()
