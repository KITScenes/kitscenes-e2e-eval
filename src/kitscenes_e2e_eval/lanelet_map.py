"""Point queries against a scene's Lanelet2 map, for the map-compliance metrics (docs/METRICS.md).

Needs lanelet2 (``pip install ".[map]"``); the rest of the package does not import this module.
All queries are 2-D (x, y in the map's local frame, i.e. the frame of ``keyframe_pose_world``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

import lanelet2

# Lanelet subtypes that are paved road but not passable for vehicles under the German traffic rules.
# They pass the "paved" drivable check: advisory cycle lanes, for example, are often only a painted strip
# that cars touch in normal driving.
PAVED_EXTRA_SUBTYPES = frozenset({"bicycle_lane", "emergency_lane", "bus_lane"})

MAX_HOPS = 3            # routing tolerance: lanelets reachable within this many hops are acceptable
CENTERLINE_NEAREST = 5  # nearest vehicle lanelets searched for the closest centreline

VALID, NON_CONSECUTIVE, OFF_MAP = "valid", "non_consecutive", "off_map"


def map_path(root, split: str, scene_id: str) -> Path:
    """``<root>/data/<split>/<scene_id>/maps/map.osm`` (root: the dataset root, default ``$KITSCENES_ROOT``)."""
    if root is None:
        root = os.environ.get("KITSCENES_ROOT")
        if not root:
            raise ValueError("dataset root not given: pass --root or set KITSCENES_ROOT")
    return Path(root) / "data" / split / scene_id / "maps" / "map.osm"


class LaneletMap:
    """A scene's Lanelet2 map with the vehicle traffic rules (Germany) and routing graph.

    Maps are loaded with ``lanelet2.io.loadRobust``: malformed primitives are dropped (listed in
    ``parse_errors``) and the rest of the map is used.
    """

    def __init__(self, path, latitude: float, longitude: float, max_hops: int = MAX_HOPS):
        if max_hops < 1:
            raise ValueError(f"max_hops must be >= 1, got {max_hops}")
        self.max_hops = max_hops
        projector = lanelet2.projection.UtmProjector(lanelet2.io.Origin(latitude, longitude))
        self.map, errors = lanelet2.io.loadRobust(str(path), projector)
        self.parse_errors: List[str] = list(errors)
        self.rules = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany,
                                                   lanelet2.traffic_rules.Participants.Vehicle)
        self.graph = lanelet2.routing.RoutingGraph(self.map, self.rules)
        # vehicle lanelets only, for the centreline distance
        self._vehicle = lanelet2.core.createSubmapFromLanelets(
            [ll for ll in self.map.laneletLayer if self.rules.canPass(ll)])

    def _hits(self, x: float, y: float):
        """All lanelets whose polygon contains the point (they overlap at intersections and crosswalks)."""
        return [ll for _, ll in lanelet2.geometry.findWithin2d(self.map.laneletLayer,
                                                                lanelet2.core.BasicPoint2d(x, y), 0.0)]

    def _drivable(self, ll, paved: bool) -> bool:
        if self.rules.canPass(ll):
            return True
        return paved and "subtype" in ll.attributes and ll.attributes["subtype"] in PAVED_EXTRA_SUBTYPES

    def drivable(self, xy: np.ndarray, paved: bool = False) -> List[bool]:
        """Per point: inside at least one lanelet that vehicles may use (strict), or that is paved road
        (``paved=True``: bicycle, emergency and bus lanes too). Off-map points fail."""
        return [any(self._drivable(ll, paved) for ll in self._hits(float(x), float(y)))
                for x, y in np.asarray(xy, dtype=np.float64)[:, :2]]

    def routing_labels(self, xy: np.ndarray) -> List[str]:
        """Walk the points through the vehicle routing graph; per point ``valid``, ``non_consecutive`` or ``off_map``.

        Only lanelets that vehicles may use count. The first point in such a lanelet is valid; a later one is
        valid if its lanelets intersect the acceptable set of the previous such point (its own lanelets and all
        lanelets within ``max_hops`` hops). A point only on non-vehicle lanelets (bicycle lane, crosswalk) is
        non-consecutive. Off-map and non-vehicle-only points keep the previous acceptable set.
        """
        labels: List[str] = []
        acceptable: Optional[set] = None
        for x, y in np.asarray(xy, dtype=np.float64)[:, :2]:
            hits = self._hits(float(x), float(y))
            if not hits:
                labels.append(OFF_MAP)
                continue
            lls = [ll for ll in hits if self.rules.canPass(ll)]
            if not lls:
                labels.append(NON_CONSECUTIVE)
                continue
            ids = {ll.id for ll in lls}
            labels.append(VALID if acceptable is None or ids & acceptable else NON_CONSECUTIVE)
            acceptable = self._reachable(ids, lls)
        return labels

    def _virtual_neighbours(self, ll) -> list:
        """Laterally adjacent lanelets across a ``type=virtual`` boundary: a split of one physical lane, not a
        marking, so always crossable (the routing graph does not allow a lane change there)."""
        out = []
        bounds = {ll.leftBound.id, ll.rightBound.id}
        for adjacent in (self.graph.adjacentLeft(ll), self.graph.adjacentRight(ll)):
            if adjacent is None:
                continue
            for ls_id in bounds & {adjacent.leftBound.id, adjacent.rightBound.id}:
                attrs = self.map.lineStringLayer[ls_id].attributes
                if "type" in attrs and attrs["type"] == "virtual":
                    out.append(adjacent)
                    break
        return out

    def _reachable(self, ids: set, lls: Sequence) -> set:
        """``ids`` plus all lanelets within ``max_hops`` hops; one hop: successors and allowed lane changes,
        predecessors, or a virtual-boundary neighbour."""
        reachable, frontier = set(ids), list(lls)
        for _ in range(self.max_hops):
            nxt = []
            for ll in frontier:
                neighbours = list(self.graph.following(ll, True)) + list(self.graph.previous(ll, True))
                for n in neighbours + self._virtual_neighbours(ll):
                    if n.id not in reachable:
                        reachable.add(n.id)
                        nxt.append(n)
            if not nxt:
                break
            frontier = nxt
        return reachable

    def centerline_distance(self, xy: np.ndarray) -> List[float]:
        """Per point: 2-D distance to the closest centreline of the ``CENTERLINE_NEAREST`` nearest vehicle
        lanelets (nan if the map has none)."""
        out = []
        for x, y in np.asarray(xy, dtype=np.float64)[:, :2]:
            p = lanelet2.core.BasicPoint2d(float(x), float(y))
            near = lanelet2.geometry.findNearest(self._vehicle.laneletLayer, p, CENTERLINE_NEAREST)
            out.append(min(lanelet2.geometry.distanceToCenterline2d(ll, p) for _, ll in near) if near
                       else float("nan"))
        return out
