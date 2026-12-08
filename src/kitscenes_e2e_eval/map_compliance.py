"""Map compliance: drivable-area and lanelet survival and the centreline distance.

**Not part of this release.** The interface is in place so that results, tables and the JSON
output already carry these fields; every value is ``None`` ("not evaluated", shown as "—") until
the map evaluation is released.
"""
from __future__ import annotations

from typing import Dict, Optional

from kitscenes_e2e_eval.metrics import MAIN_HORIZON_S

MAP_METRICS = (
    f"drivable_survival_{MAIN_HORIZON_S}s",   # % of keyframes whose footprint stays on drivable area up to 3 s
    f"lanelet_survival_{MAIN_HORIZON_S}s",    # % of keyframes whose footprint stays in the lanelet graph up to 3 s
    f"centerline_dist_{MAIN_HORIZON_S}s",     # median distance to the nearest lanelet centreline at 3 s (m)
)
AVAILABLE = False
NOT_AVAILABLE_MESSAGE = "map compliance is not part of this release; its columns are shown as '—'"


def evaluate_map(eval_set: dict, predictions: dict) -> Dict[str, object]:
    """Aggregated map-compliance metrics of a prediction file. Placeholder: every metric is None."""
    values: Dict[str, Optional[float]] = {m: None for m in MAP_METRICS}
    return {"available": AVAILABLE, "note": NOT_AVAILABLE_MESSAGE, **values}
