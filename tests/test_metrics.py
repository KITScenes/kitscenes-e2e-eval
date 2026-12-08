"""Displacement errors in the paper convention, prediction parsing and coverage."""
import json
from pathlib import Path

import numpy as np
import pytest

from kitscenes_e2e_eval.build_eval_set import load_eval_set
from kitscenes_e2e_eval.evaluate import evaluate, reference_xy
from kitscenes_e2e_eval.metrics import displacement_errors, grid_times, paper_round, resample_linear
from kitscenes_e2e_eval.predictions import Prediction, check_coverage, load_predictions, parse_prediction

SMOKE = Path(__file__).resolve().parents[1] / "data" / "kitscenes_e2e_smoke.json"


def straight(hz: float, horizon_s: float, speed: float = 10.0) -> Prediction:
    t = np.arange(1, round(hz * horizon_s) + 1) / hz
    return Prediction("s_0040", hz, np.stack([speed * t, np.zeros_like(t)], axis=1))


def reference(speed: float = 10.0) -> np.ndarray:
    t = np.arange(1, 51) / 10.0
    return np.stack([speed * t, np.zeros_like(t)], axis=1)


def test_resample_linear_interpolates_and_extrapolates():
    t = np.array([0.5, 1.0, 1.5])
    y = np.array([[1.0, 0.0], [2.0, 1.0], [4.0, 1.0]])
    out = resample_linear(t, y, np.array([0.2, 0.75, 1.0, 1.6]))
    np.testing.assert_allclose(out, [[0.4, -0.6], [1.5, 0.5], [2.0, 1.0], [4.4, 1.0]])


def test_resample_linear_matches_scipy():
    scipy = pytest.importorskip("scipy.interpolate")
    rng = np.random.default_rng(0)
    for hz, n in ((2.0, 6), (2.0, 8), (5.0, 15), (10.0, 30), (4.0, 12)):
        t = np.arange(1, n + 1) / hz
        y = np.cumsum(rng.normal(size=(n, 2)), axis=0)
        t_new = grid_times(5)
        expected = scipy.interp1d(t, y, axis=0, fill_value="extrapolate")(t_new)
        np.testing.assert_allclose(resample_linear(t, y, t_new), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("hz", [2.0, 4.0, 5.0, 10.0])
def test_perfect_prediction_has_zero_error(hz):
    err = displacement_errors(straight(hz, 3.0), reference(), horizons_s=(1, 2, 3))
    assert all(abs(v) < 1e-12 for v in err.values())


def test_constant_offset():
    pred = straight(2.0, 3.0)
    shifted = Prediction(pred.id, pred.hz, pred.xy + [0.0, 1.5])
    err = displacement_errors(shifted, reference(), horizons_s=(1, 3))
    assert err["ade_3s"] == pytest.approx(1.5) and err["fde_1s"] == pytest.approx(1.5)


def test_horizon_beyond_prediction_is_not_scored():
    err = displacement_errors(straight(2.0, 3.0), reference(), horizons_s=(1, 3, 4, 5))
    assert err["ade_3s"] is not None
    assert err["ade_4s"] is None and err["fde_5s"] is None


def test_extrapolation_on_request():
    err = displacement_errors(straight(2.0, 3.0), reference(), horizons_s=(5,), extrapolate=True)
    assert err["ade_5s"] == pytest.approx(0.0, abs=1e-12)  # constant velocity continues the straight line


def test_fde_uses_point_at_horizon():
    pred = straight(5.0, 3.0)
    xy = pred.xy.copy()
    xy[-1, 1] = 2.0                              # only the 3.0 s point is off
    err = displacement_errors(Prediction(pred.id, 5.0, xy), reference(), horizons_s=(3,))
    assert err["fde_3s"] == pytest.approx(2.0)
    assert err["ade_3s"] == pytest.approx(2.0 / 15)


def test_paper_round():
    assert paper_round(2.4848) == "2.49"         # 3 decimals first, then half-up
    assert paper_round(0.865) == "0.87"
    assert paper_round(None) == "—"


@pytest.mark.parametrize("record, message", [
    ({"scenario_id": "a", "keyframe_id": 1, "prediction_frequency_hz": 2}, "missing key"),
    ({"scenario_id": "a", "keyframe_id": "x", "prediction_frequency_hz": 2, "future_trajectory": [[0, 0], [1, 0]]},
     "integer"),
    ({"scenario_id": "a", "keyframe_id": 1, "prediction_frequency_hz": 0, "future_trajectory": [[0, 0], [1, 0]]},
     "> 0"),
    ({"scenario_id": "a", "keyframe_id": 1, "prediction_frequency_hz": 2, "future_trajectory": [[0, 0]]},
     "at least 2"),
    ({"scenario_id": "a", "keyframe_id": 1, "prediction_frequency_hz": 2, "future_trajectory": [[0], [1]]},
     "points"),
    ({"scenario_id": "a", "keyframe_id": 1, "prediction_frequency_hz": 2,
      "future_trajectory": [[0, 0], [float("nan"), 0]]}, "NaN"),
])
def test_invalid_predictions(record, message):
    with pytest.raises(ValueError, match=message):
        parse_prediction(record)


def test_prediction_id_and_z_ignored():
    p = parse_prediction({"scenario_id": "abc", "keyframe_id": "40", "prediction_frequency_hz": 2,
                          "future_trajectory": [[1, 2, 3], [4, 5, 6]]})
    assert p.id == "abc_0040" and p.xy.shape == (2, 2) and p.horizon_s == 1.0


def test_duplicate_and_coverage(tmp_path):
    line = json.dumps({"scenario_id": "a", "keyframe_id": 1, "prediction_frequency_hz": 2,
                       "future_trajectory": [[0, 0], [1, 0]]})
    path = tmp_path / "p.jsonl"
    path.write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="second prediction"):
        load_predictions(path)
    path.write_text(line + "\n")
    preds = load_predictions(path)
    check_coverage(preds, ["a_0001"])
    with pytest.raises(ValueError, match="no prediction"):
        check_coverage(preds, ["a_0001", "b_0002"])
    with pytest.raises(ValueError, match="outside"):
        check_coverage(preds, [])


def test_smoke_set_reference_as_prediction_scores_zero():
    eval_set = load_eval_set(SMOKE)
    preds = {r["id"]: Prediction(r["id"], 10.0, reference_xy(r)) for r in eval_set["records"]}
    result = evaluate(eval_set, preds)
    assert result["n"] == 4
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in result["summary"].values())
    assert sum(g["n"] for g in result["by_scenario"].values()) == 4
