"""Results tables (Markdown) from evaluation results."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from kitscenes_e2e_eval.collision import COLLISION_METRICS
from kitscenes_e2e_eval.map_compliance import MAP_METRICS
from kitscenes_e2e_eval.metrics import MAIN_HORIZON_S, paper_round

ADE = f"ade_{MAIN_HORIZON_S}s"
FDE = f"fde_{MAIN_HORIZON_S}s"
MAP_HEADERS = {
    MAP_METRICS[0]: "Drv. strict ↑",
    MAP_METRICS[1]: "Drv. paved ↑",
    MAP_METRICS[2]: "Lanelet ↑",
    MAP_METRICS[3]: "CL dist. ↓",
    COLLISION_METRICS[0]: "Coll.-free ↑",
}


def _fmt_map(metric: str, value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}" if metric.startswith("centerline") else f"{value:.1f}"


def results_table(results: Sequence[Tuple[str, dict]]) -> str:
    """Markdown table: one row per model, sorted by ADE@3s (models without one last).

    Columns: FDE / ADE at the main horizon, the map metrics, the collision-free rate and ADE per scenario (with n).
    """
    scenarios: List[str] = sorted({s for _, r in results for s in r["by_scenario"]})
    n_by_scenario = {}
    for _, r in results:
        for s, g in r["by_scenario"].items():
            n_by_scenario.setdefault(s, g["n"])

    def key(item):
        ade = item[1]["summary"][ADE]
        return (ade is None, ade if ade is not None else 0.0, item[0])

    header = (["Model", f"FDE@{MAIN_HORIZON_S}s ↓", f"ADE@{MAIN_HORIZON_S}s ↓"]
              + [MAP_HEADERS[m] for m in MAP_METRICS + COLLISION_METRICS]
              + [f"{s} (n={n_by_scenario[s]})" for s in scenarios])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, r in sorted(results, key=key):
        cells = [name, paper_round(r["summary"][FDE]), paper_round(r["summary"][ADE])]
        cells += [_fmt_map(m, r["map"][m]) for m in MAP_METRICS]
        cells += [_fmt_map(m, r.get("collision", {}).get(m)) for m in COLLISION_METRICS]
        cells += [paper_round(r["by_scenario"][s][ADE]) if s in r["by_scenario"] else "—" for s in scenarios]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
