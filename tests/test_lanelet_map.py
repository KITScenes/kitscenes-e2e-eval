"""Map compliance on a small synthetic Lanelet2 map (skipped without lanelet2: pip install ".[map]").

Map (local metric frame, x east = driving direction, y north; all lanelets one-way in +x):

    y  5.25 +-----------------+-----------------+
            |   D (road)      |   F (road)      |    D -> F successor
    y  1.75 +- - dashed - - - +==== solid ======+    A|D lane change allowed, B|F not
            |   A (road)      |   B (road)      |    A -> B successor
    y -1.75 +-----------------+.... virtual ....+
       C (bicycle_lane), y -3.75..-1.25,        |   V (road)      |    B|V virtual boundary
       overlaps A by 0.5 m, x 0..20             +-----------------+ y -5.25
            x=0               x=20              x=40
    X (crosswalk), x 0..20, y 7..10 (not connected to the road)
"""
import numpy as np
import pytest

lanelet2 = pytest.importorskip("lanelet2")
from lanelet2.core import AttributeMap, Lanelet, LineString3d, Point3d, getId  # noqa: E402

from kitscenes_e2e_eval.lanelet_map import LaneletMap, map_path  # noqa: E402
from kitscenes_e2e_eval.map_compliance import evaluate_record  # noqa: E402
from kitscenes_e2e_eval.predictions import Prediction  # noqa: E402

LAT, LON = 49.0, 8.4


def _build(path):
    pts = {}

    def pt(x, y):  # shared points, so that adjacent lanelets share boundaries (routing needs that)
        if (x, y) not in pts:
            pts[(x, y)] = Point3d(getId(), x, y, 0.0)
        return pts[(x, y)]

    def ls(xs, y, type_, subtype=None):
        attrs = {"type": type_, **({"subtype": subtype} if subtype else {})}
        return LineString3d(getId(), [pt(x, y) for x in xs], AttributeMap(attrs))

    def ll(left, right, subtype="road"):
        return Lanelet(getId(), left, right,
                       AttributeMap({"type": "lanelet", "subtype": subtype, "location": "urban", "one_way": "yes"}))

    l1, l2 = (0.0, 20.0), (20.0, 40.0)
    ad, bf, bv = ls(l1, 1.75, "line_thin", "dashed"), ls(l2, 1.75, "line_thin", "solid"), ls(l2, -1.75, "virtual")
    lanelets = {
        "A": ll(ad, ls(l1, -1.75, "curbstone")),
        "D": ll(ls(l1, 5.25, "curbstone"), ad),
        "F": ll(ls(l2, 5.25, "curbstone"), bf),
        "B": ll(bf, bv),
        "V": ll(bv, ls(l2, -5.25, "curbstone")),
        "C": ll(ls(l1, -1.25, "line_thin", "solid"), ls(l1, -3.75, "curbstone"), "bicycle_lane"),
        "X": ll(ls(l1, 10.0, "line_thin", "zebra_marking"), ls(l1, 7.0, "line_thin", "zebra_marking"), "crosswalk"),
    }
    m = lanelet2.core.LaneletMap()
    for lanelet in lanelets.values():
        m.add(lanelet)
    lanelet2.io.write(str(path), m, lanelet2.projection.UtmProjector(lanelet2.io.Origin(LAT, LON)))


@pytest.fixture(scope="module")
def osm(tmp_path_factory):
    path = tmp_path_factory.mktemp("map") / "map.osm"
    _build(path)
    return path


@pytest.fixture(scope="module")
def maps(osm):
    return {h: LaneletMap(osm, LAT, LON, max_hops=h) for h in (1, 3)}


def labels(maps, points, hops=3):
    return maps[hops].routing_labels(np.array(points, dtype=float))


def test_loads_without_errors(maps):
    assert maps[3].parse_errors == []


def test_map_path():
    assert str(map_path("/r", "val", "abc")) == "/r/data/val/abc/maps/map.osm"


# --- lanelet (routing) compliance ---

def test_straight_along_successors(maps):
    assert labels(maps, [(5, 0), (15, 0), (25, 0), (35, 0)], 1) == ["valid"] * 4


def test_dashed_lane_change_valid(maps):
    assert labels(maps, [(5, 0), (10, 3.5)], 1) == ["valid", "valid"]


def test_solid_line_crossing(maps):
    assert labels(maps, [(25, 0), (30, 3.5)], 1) == ["valid", "non_consecutive"]


def test_virtual_boundary_crossable(maps):
    assert labels(maps, [(25, 0), (30, -3.5)], 1) == ["valid", "valid"]


def test_hops_absorb_detour(maps):
    # B -> F via B <- A (predecessor) -> D (lane change) -> F (successor): 3 hops
    assert labels(maps, [(25, 0), (30, 3.5)], 3) == ["valid", "valid"]


def test_off_map_keeps_acceptable_set(maps):
    assert labels(maps, [(5, 0), (5, 20), (25, 0)], 1) == ["valid", "off_map", "valid"]
    assert labels(maps, [(-5, 0), (5, 0)]) == ["off_map", "valid"]


def test_walk_continues_from_non_consecutive_point(maps):
    assert labels(maps, [(25, 0), (30, 3.5), (35, 3.5)], 1) == ["valid", "non_consecutive", "valid"]


def test_start_on_bicycle_lane_not_valid(maps):
    assert labels(maps, [(5, -3.0), (10, -3.0), (15, 0)]) == ["non_consecutive", "non_consecutive", "valid"]


def test_enter_bicycle_lane_via_overlap_not_valid(maps):
    assert labels(maps, [(5, 0), (8, -1.5), (11, -3.0), (14, -3.0)]) == \
        ["valid", "valid", "non_consecutive", "non_consecutive"]


def test_lanelet_never_weaker_than_strict_drivable(maps):
    pts = np.array([(5, 0), (8, -1.5), (11, -3.0), (14, -3.0), (16, 20), (5, 8.5), (25, 0), (30, 3.5)], dtype=float)
    for lab, ok in zip(labels(maps, pts), maps[3].drivable(pts)):
        assert ok or lab != "valid"


# --- drivable compliance ---

def test_drivable_strict_and_paved(maps):
    pts = np.array([(5, 0), (5, -1.5), (5, -3.0), (5, 8.5), (5, 20), (30, -3.5)], dtype=float)
    #               road   road+bike  bike only  crosswalk off map  road (V)
    assert maps[3].drivable(pts) == [True, True, False, False, False, True]
    assert maps[3].drivable(pts, paved=True) == [True, True, True, False, False, True]


# --- centreline distance ---

def test_centerline_distance(maps):
    d = maps[3].centerline_distance(np.array([(5, 0), (5, 1.0), (30, 3.5), (30, -2.0), (5, 30.0)], dtype=float))
    np.testing.assert_allclose(d, [0.0, 1.0, 0.0, 1.5, 26.5], atol=1e-6)


def test_centerline_ignores_non_vehicle_lanelets(maps):
    # on the bicycle lane's centreline (y = -2.5): the nearest vehicle centreline is A's (y = 0)
    assert maps[3].centerline_distance(np.array([(5, -2.5)]))[0] == pytest.approx(2.5)


# --- one keyframe end to end ---

RECORD = {"keyframe_pose_world": [5.0, 0.0, 0.0, 0.0, 0.0, 0.0]}  # at (5, 0) in A, facing +x (box fully on A)


def _evaluate(maps, xy):
    return evaluate_record(maps[3], RECORD, Prediction("s_0040", 5.0, np.asarray(xy, dtype=float)))


def test_record_straight_compliant(maps):
    t = np.arange(1, 16) / 5.0
    r = _evaluate(maps, np.column_stack([10.0 * t, np.zeros(15)]))  # 10 m/s along A into B
    assert r["first_failure_s"] == {"drivable_strict": None, "drivable_paved": None, "lanelet": None}
    assert r["centerline_dist_3s"] == pytest.approx(0.0, abs=1e-6)


def test_record_drift_onto_bicycle_lane(maps):
    t = np.arange(1, 16) / 5.0
    r = _evaluate(maps, np.column_stack([3.0 * t, -0.4 * t]))  # slow drift to the right
    f = r["first_failure_s"]
    assert f["drivable_paved"] is None                          # right corners on the bicycle lane: paved
    assert f["drivable_strict"] is not None and f["lanelet"] is not None
    assert f["lanelet"] <= f["drivable_strict"]


def test_record_short_prediction(maps):
    assert _evaluate(maps, np.ones((10, 2))) is None             # 2 s: 3 s horizon not reached
