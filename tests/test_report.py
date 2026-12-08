"""Results table and the map-compliance placeholder."""
from pathlib import Path

from kitscenes_e2e_eval.build_eval_set import load_eval_set
from kitscenes_e2e_eval.evaluate import evaluate, reference_xy
from kitscenes_e2e_eval.map_compliance import AVAILABLE, MAP_METRICS
from kitscenes_e2e_eval.predictions import Prediction
from kitscenes_e2e_eval.report import results_table

SMOKE = Path(__file__).resolve().parents[1] / "data" / "kitscenes_e2e_smoke.json"


def _results(offset):
    eval_set = load_eval_set(SMOKE)
    preds = {r["id"]: Prediction(r["id"], 10.0, reference_xy(r) + [0.0, offset]) for r in eval_set["records"]}
    return evaluate(eval_set, preds)


def test_map_placeholder_is_never_a_number():
    result = _results(0.0)
    assert result["map"]["available"] is AVAILABLE is False
    assert all(result["map"][m] is None for m in MAP_METRICS)


def test_table_sorted_by_ade_with_dashes_for_map():
    table = results_table([("worse", _results(2.0)), ("better", _results(0.5))])
    rows = table.splitlines()[2:]
    assert rows[0].startswith("| better | 0.50 | 0.50 | — | — | — |")
    assert rows[1].startswith("| worse | 2.00 | 2.00 | — | — | — |")
