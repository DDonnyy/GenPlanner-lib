"""
Generation of a plan: streets first, then zones, then parcels.

1. Outside roads go on inside the site and cut it into districts and microdistricts.
2. Microdistricts are divided into small cells. Every cell gets a zone, so that the shares, the minimum area of each
   zone, the relation matrix, fixed points, sanitary gaps, access to parks and the surroundings are respected.
3. Cells of one zone form patches, and each patch is divided into parcels of the size of its zone.
"""

import time
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge

from genplanner._config import config
from genplanner._rust import assign_zones  # pylint: disable=no-name-in-module
from genplanner.norms import PlanningNorms
from genplanner.tasks.outside_roads import ARTERIAL, DISTRICT, continue_roads, cut_by_lines, find_entries
from genplanner.tasks.polygon_splitter import patch_holes, split_polygon
from genplanner.tasks.steep_streets import drop_steep_streets
from genplanner.tasks.street_net import smooth_streets
from genplanner.tasks.terrain import Terrain
from genplanner.utils import join_shapes
from genplanner.zone_relations.relation_matrix import Relation, ZoneRelationMatrix
from genplanner.zones import BasicZone, TerritoryZone, TerritoryZoneKind

logger = config.logger

MAX_PARTS = 8  # the optimizer divides a polygon into this many parts at most
CLEAR_SPLIT_ATTEMPTS = 20  # divisions tried until no line covers a fixed point
STEEP_SPLIT_ATTEMPTS = 4  # divisions compared where the ground is too steep for some streets
EQUAL_SPLIT_ITERATIONS = 300  # more iterations do not make equal parts more accurate
MAX_CELLS = 6000

_R, _I, _B, _G = (
    TerritoryZoneKind.RESIDENTIAL,
    TerritoryZoneKind.INDUSTRIAL,
    TerritoryZoneKind.BUSINESS,
    TerritoryZoneKind.RECREATION,
)
_T, _A, _S = TerritoryZoneKind.TRANSPORT, TerritoryZoneKind.AGRICULTURE, TerritoryZoneKind.SPECIAL

# How much two kinds of zones gain from a common border; negative values keep them apart.
_AFFINITY = {
    (_R, _R): 0.7,
    (_R, _I): -4.0,
    (_R, _B): 0.5,
    (_R, _G): 0.35,
    (_R, _T): -0.5,
    (_R, _A): -1.0,
    (_R, _S): -3.0,
    (_I, _I): 1.6,
    (_I, _B): 0.1,
    (_I, _G): 0.0,
    (_I, _T): 1.0,
    (_I, _A): 0.2,
    (_I, _S): 0.4,
    (_B, _B): 0.2,
    (_B, _G): 0.2,
    (_B, _T): 0.4,
    (_B, _A): -1.0,
    (_B, _S): -1.0,
    (_G, _G): 0.8,
    (_G, _T): -0.2,
    (_G, _A): 0.3,
    (_G, _S): 0.1,
    (_T, _T): 1.2,
    (_T, _A): 0.0,
    (_T, _S): 0.2,
    (_A, _A): 1.6,
    (_A, _S): 0.3,
    (_S, _S): 1.4,
}
# Extra cost on an arterial or district road, extra cost inside, cost towards the centre, cost towards the edge.
_PLACE = {
    _B: (-1.2, 1.2, 0.0, 0.8),
    _T: (-0.6, 0.8, 0.0, 0.0),
    _I: (0.0, 0.0, 2.5, 0.0),
    _S: (0.0, 0.0, 3.0, 0.0),
    _A: (0.0, 0.0, 4.0, 0.0),
}
_GAP_WEIGHT = {_R: 8.0}  # other protected kinds
_OTHER_GAP_WEIGHT = 2.0
_FORBIDDEN_COST = 12.0
_SLOPE_COST = 8.0  # of a cell on ground at the slope limit of its zone
_LOCAL_LEVELS = ("local road, level 1", "local road, level 2")


def _affinity(a: TerritoryZoneKind, b: TerritoryZoneKind) -> float:
    return _AFFINITY.get((a, b), _AFFINITY.get((b, a), 0.0))


@dataclass
class PlanInput:
    """
    Prepared data of one generation; all geometries share one projected CRS.

    ``fixed_points`` hold their zone in any case. ``continued_points`` mark where an existing zone goes on; they do not
    keep a zone whose remaining share is smaller than one parcel.
    """

    polygons: list[Polygon]
    ratios: dict[TerritoryZone, float]
    relations: ZoneRelationMatrix
    norms: PlanningNorms
    crs: object
    fixed_points: list[tuple[TerritoryZone, Point]] = field(default_factory=list)
    continued_points: list[tuple[TerritoryZone, Point]] = field(default_factory=list)
    surroundings: list[tuple[TerritoryZone, object]] = field(default_factory=list)
    outside_roads: list[tuple[LineString, int]] = field(default_factory=list)
    inside_roads: list[tuple[LineString, float]] = field(default_factory=list)
    terrain: Terrain | None = None
    split_parcels: bool = True
    road_widths: dict[str, float] = field(default_factory=lambda: dict(config.roads_width_def))
    simplify: float = 0.01
    max_iterations: int = 2000
    write_logs: bool = False
    run_name: str = "plan"
    deadline: float | None = None
    seed: int | None = None
    workers: int = 1


class _Splitter:
    """Divides polygons into equal parts, several at a time."""

    def __init__(self, data: PlanInput, pool: ThreadPoolExecutor, seed: int):
        self.data, self.pool, self.seed, self.count = data, pool, seed, 0
        self.points = np.array([point for _, point in data.fixed_points], dtype=object)
        self.held = shapely.multipoints(self.points) if len(self.points) else None

    def _split(self, job) -> tuple[list[Polygon], list[LineString]]:
        """Parts and the lines between them; other seeds are tried while a line covers a fixed point with a road."""
        polygon, parts, number, road_width, max_grade = job
        inside = self.points[shapely.intersects(self.points, polygon)] if len(self.points) else []
        terrain = self.data.terrain
        if terrain is not None and terrain.steepest(polygon) <= max_grade:
            terrain = None
        best = None
        least = STEEP_SPLIT_ATTEMPTS if terrain is not None else 1
        for attempt in range(max(CLEAR_SPLIT_ATTEMPTS if len(inside) else 1, least)):
            pieces, lines = self._split_once(polygon, parts, number + attempt * 1_000_003, terrain, max_grade)
            if len(pieces) < 2 < parts:  # a narrow polygon can still be halved
                pieces, lines = self._split_once(polygon, 2, number + attempt * 1_000_003, terrain, max_grade)
            covered = (
                int((shapely.distance(inside, shapely.union_all(lines)) < road_width / 2 + 2).sum())
                if lines and len(inside)
                else 0
            )
            steep = terrain.steep_length(lines, max_grade) if terrain is not None else 0
            if best is None or (covered, steep) < best[0]:
                best = (covered, steep), pieces, lines
            if best[0] == (0, 0) or best[0][0] == 0 and attempt + 1 >= least:
                break
        return best[1], best[2]

    def _split_once(self, polygon, parts, number, terrain, max_grade) -> tuple[list[Polygon], list[LineString]]:
        zones, _ = split_polygon(
            polygon_to_split=polygon,
            zone_ratios={BasicZone(name=f"part_{i}"): 1 / parts for i in range(parts)},
            zone_neighbors=[],
            zone_forbidden=[],
            zone_fixed_point={},
            local_crs=self.data.crs,
            run_name=f"{self.data.run_name}_s{number}n{parts}",
            geom_simplify_tol=self.data.simplify,
            write_logs=self.data.write_logs,
            seed=(self.seed + number) & 0xFFFFFFFF,
            max_iterations=min(EQUAL_SPLIT_ITERATIONS, self.data.max_iterations),
            deadline=self.data.deadline,
            terrain=terrain if terrain is not None and terrain.heights is not None else None,
            max_grade=max_grade,
        )
        pieces = [piece for piece in shapely.get_parts(zones.geometry.values) if piece.geom_type == "Polygon"]
        return pieces, borders(pieces)

    def level(self, items: list[tuple[Polygon, float]], road_width: float, max_grade: float, at_least: bool = False):
        """
        Divide each polygon into parts of about its target area, or of at least the target with ``at_least``.

        Roads of ``road_width`` between the parts keep off the fixed points and, if they can, off slopes that make
        them steeper than ``max_grade``.

        Returns:
            The parts with the number of their source polygon, and the lines between parts with the same number.
        """
        done, lines = [], []
        todo = [(polygon, i, target) for i, (polygon, target) in enumerate(items)]
        while todo:
            jobs = []
            for polygon, i, target in todo:
                parts = int(polygon.area / target + (1e-9 if at_least else 0.5))
                if parts < 2:
                    done.append((polygon, i))
                    continue
                if parts > MAX_PARTS:  # two steps keep the parts compact
                    parts = min(MAX_PARTS, max(2, round(parts**0.5)))
                jobs.append((polygon, i, target, parts, self.count))
                self.count += 1
            todo = []
            results = self.pool.map(
                self._split, [(polygon, parts, number, road_width, max_grade) for polygon, _, _, parts, number in jobs]
            )
            for (polygon, i, target, _, _), (pieces, between) in zip(jobs, results):
                if len(pieces) < 2:
                    logger.debug(f"a part of {polygon.area / 1e4:.1f} ha stays whole: no division was found")
                    done.append((polygon, i))
                    continue
                lines += [(line, i) for line in between]
                todo += [(piece, i, target) for piece in pieces]
        order = sorted(range(len(done)), key=lambda k: done[k][1])
        return [done[k] for k in order], lines


def borders(polygons: list[Polygon], groups=None) -> list[LineString]:
    """Common borders of neighbouring polygons, only within one group if groups are given."""
    if len(polygons) < 2:
        return []
    shapes = np.array(polygons, dtype=object)
    a, b = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=0.05)
    keep = a < b
    if groups is not None:
        groups = np.asarray(groups)
        keep &= groups[a] == groups[b]
    a, b = a[keep], b[keep]
    common = shapely.intersection(shapely.boundary(shapes[a]), shapely.buffer(shapes[b], 0.05))
    lines = []
    for line in common:
        parts = [part for part in shapely.get_parts(line) if part.geom_type == "LineString"]
        if parts:
            merged = linemerge(parts) if len(parts) > 1 else parts[0]
            lines += [part for part in shapely.get_parts(merged) if part.length > 1]
    return lines


def _group_small_parts(parts: list[Polygon], target: float) -> np.ndarray:
    """Microdistrict number of each part: small neighbours, for example blocks between existing roads, join."""
    shapes = np.array(parts, dtype=object)
    area = dict(enumerate(shapely.area(shapes)))
    members = {i: [i] for i in area}
    near: dict[int, set[int]] = {i: set() for i in area}
    for a, b in zip(*shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=30)):
        if a != b:
            near[int(a)].add(int(b))
    waiting = {i for i in area if area[i] < target / 3}
    while waiting:
        i = min(waiting, key=lambda k: (area[k], k))
        waiting.discard(i)
        fitting = [j for j in near[i] if area[i] + area[j] <= 1.3 * target]
        if not fitting:
            continue
        j = min(fitting, key=lambda k: (area[k], k))
        area[j] += area.pop(i)
        members[j] += members.pop(i)
        for k in near.pop(i):
            near[k].discard(i)
            if k != j:
                near[k].add(j)
                near[j].add(k)
        if area[j] >= target / 3:
            waiting.discard(j)
    group = np.zeros(len(parts), dtype=int)
    for number, parts_of in enumerate(members.values()):
        group[parts_of] = number
    return group


def fitting_ratios(ratios: dict[TerritoryZone, float], area: float, held: Iterable[TerritoryZone] = ()) -> dict:
    """Shares that sum to 1 without the zones whose share of the site is much smaller than one parcel."""
    ratios, held = {zone: ratio for zone, ratio in ratios.items() if ratio > 0}, set(held)
    while True:
        total = sum(ratios.values())
        small = [z for z in ratios if z not in held and ratios[z] / total * area < 0.8 * z.min_block_area]
        if not small or len(ratios) == 1:
            break
        smallest = min(small, key=lambda z: ratios[z] / z.min_block_area)
        logger.info(f"{smallest.name} is left out: its share is smaller than one parcel")
        del ratios[smallest]
    return {zone: ratio / total for zone, ratio in ratios.items()}


def _cut_cells_with_several_points(cells, owner, fixed_points):
    """A cell with fixed points of different zones is divided between the points."""
    cells, owner = list(cells), list(owner)
    points = np.array([point for _, point in fixed_points], dtype=object)
    in_cell = defaultdict(list)
    if len(points):
        nearest = shapely.STRtree(cells).nearest(points)
        for k, cell in enumerate(nearest):
            in_cell[int(cell)].append(k)
    for cell, inside in in_cell.items():
        if len({fixed_points[k][0] for k in inside}) < 2:
            continue
        whole = cells[cell]
        faces = shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(list(points[inside])), extend_to=whole))
        by_zone = defaultdict(list)
        for k in inside:
            face = next((f for f in faces if f.intersects(points[k])), None)
            if face is not None:
                by_zone[fixed_points[k][0]].append(face)
        pieces = [
            piece
            for zone_faces in by_zone.values()
            for piece in shapely.get_parts(whole.intersection(shapely.union_all(zone_faces)))
            if piece.geom_type == "Polygon" and piece.area > 1
        ]
        if len(pieces) > 1:
            cells[cell] = pieces[0]
            cells += pieces[1:]
            owner += [owner[cell]] * (len(pieces) - 1)
    return cells, np.array(owner, dtype=int)


class _Assignment:
    """Input of the zone assignment in Rust."""

    def __init__(self, data: PlanInput, cells, district, main_roads, ratios):
        self.data, self.ratios = data, ratios
        self.zones = list(ratios)
        self.kinds = [zone.kind for zone in self.zones]
        self.cells = np.array(cells, dtype=object)
        self.district = np.unique(district, return_inverse=True)[1]
        self.area = shapely.area(self.cells)
        self.centres = shapely.centroid(self.cells)
        self.tree = shapely.STRtree(self.cells)
        self.main_roads = main_roads
        self.around = defaultdict(list)
        for zone, geometry in data.surroundings:
            self.around[zone].append(geometry)
        self.around = {zone: shapely.union_all(shapes) for zone, shapes in self.around.items()}

    def _zones_of(self, kinds) -> list[int]:
        return [k for k, kind in enumerate(self.kinds) if kind in kinds]

    def _adjacent(self) -> list[tuple[int, int]]:
        """Cells with a common border, also across an existing road."""
        a, b = self.tree.query(self.cells, predicate="dwithin", distance=1)
        keep = a < b
        a, b = a[keep], b[keep]
        common = shapely.length(shapely.intersection(shapely.buffer(self.cells[a], 1), shapely.boundary(self.cells[b])))
        enough = common > np.minimum(30, 0.15 * np.sqrt(np.minimum(self.area[a], self.area[b])) + 2)
        return list(zip(a[enough].tolist(), b[enough].tolist()))

    def _relation(self, a: TerritoryZone, b: TerritoryZone) -> Relation:
        """Relation of two zones; an unknown zone of the surroundings behaves like the known ones of its kind."""
        known = set(self.data.relations.zones)
        first = [a] if a in known else [z for z in known if z.kind == a.kind]
        second = [b] if b in known else [z for z in known if z.kind == b.kind]
        found = {self.data.relations.get(x, y) for x in first for y in second}
        return found.pop() if len(found) == 1 else Relation.NEUTRAL

    def _cost(self) -> np.ndarray:
        middle = shapely.centroid(shapely.union_all(self.centres))
        distance = shapely.distance(self.centres, middle)
        distance = distance / max(distance.max(), 1)
        on_road = (
            shapely.distance(self.cells, self.main_roads) < 15
            if self.main_roads is not None
            else np.zeros(len(self.cells), dtype=bool)
        )
        cost = np.zeros((len(self.cells), len(self.zones)))
        for k, kind in enumerate(self.kinds):
            if kind in _PLACE:
                road, inside, centre, edge = _PLACE[kind]
                cost[:, k] = np.where(on_road, road, inside) + centre * (1 - distance) + edge * distance
        weight = self.area / self.area.mean()
        gaps = self.data.norms.sanitary_gaps
        for zone, shape in self.around.items():
            away = shapely.distance(self.cells, shape)
            for k, (own, kind) in enumerate(zip(self.zones, self.kinds)):
                cost[:, k] -= (away < 60) * _affinity(kind, zone.kind)
                if self._relation(own, zone) == Relation.FORBIDDEN:
                    cost[:, k] += (away < 60) * _FORBIDDEN_COST
                if zone.kind in self.data.norms.protected_kinds and gaps.get(kind, 0) > 0:
                    cost[:, k] += (away < gaps[kind]) * weight * _GAP_WEIGHT.get(zone.kind, _OTHER_GAP_WEIGHT)
        if self.data.terrain is not None:
            limits = np.array([self.data.norms.slope_limits.get(kind, np.inf) for kind in self.kinds])
            # 0 up to half of the limit, 1 at the limit, at most 3
            excess = self.data.terrain.average(self.cells, lambda slope: np.clip(2 * slope[:, None] / limits - 1, 0, 3))
            cost += _SLOPE_COST * weight[:, None] * excess
        return cost

    def _pairs(self, shapes, distance) -> list[tuple[int, int]]:
        a, b = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=distance)
        keep = a < b
        return list(zip(a[keep].tolist(), b[keep].tolist()))

    def _outside(self, kinds, distance) -> list[int]:
        shapes = [shape for zone, shape in self.around.items() if zone.kind in kinds]
        if not shapes:
            return []
        return np.flatnonzero(shapely.distance(self.cells, shapely.union_all(shapes)) < distance).tolist()

    def _rules(self) -> list[tuple]:
        norms = self.data.norms
        rules = []
        for harmful, gap in norms.sanitary_gaps.items():
            what = self._zones_of([harmful])
            outside = self._outside([harmful], gap)
            if gap <= 0 or not (what or outside):
                continue
            pairs = self._pairs(self.cells, max(gap - 5, 0)) if what else []
            for kind in norms.protected_kinds:
                who = self._zones_of([kind])
                if who and kind != harmful:
                    rules.append((who, what, False, _GAP_WEIGHT.get(kind, _OTHER_GAP_WEIGHT), pairs, outside))
        # half a cell from the centre to its housing is a part of the way
        half = 0.25 * float(np.sqrt(np.median(self.area)))
        homes = self._zones_of([_R])
        for kind, way, weight in ((_G, norms.park_access, 2.5), (_B, norms.business_access, 1.5)):
            what = self._zones_of([kind])
            if homes and what:
                near = max(way - half, 1)
                rules.append((homes, what, True, weight, self._pairs(self.centres, near), self._outside([kind], near)))
        return rules

    def run(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        data, zones = self.data, self.zones
        pairs = [(a, b) for a in range(len(zones)) for b in range(a + 1, len(zones))]
        relation = {(a, b): data.relations.get(zones[a], zones[b]) for a, b in pairs}
        affinity = [[_affinity(a, b) for b in self.kinds] for a in self.kinds]
        for (a, b), value in relation.items():
            if value == Relation.NEIGHBOR:
                affinity[a][b] = affinity[b][a] = max(affinity[a][b], 0.6)
        locked = {}
        for zone, point in data.fixed_points:
            if zone in self.ratios:
                locked[int(self.tree.nearest(point))] = zones.index(zone)
        total = self.area.sum()
        zone, patch = assign_zones(
            cell_area=self.area.tolist(),
            district=self.district.tolist(),
            adjacent=self._adjacent(),
            cost=self._cost().tolist(),
            affinity=affinity,
            forbidden=[pair for pair, value in relation.items() if value == Relation.FORBIDDEN],
            wanted=[pair for pair, value in relation.items() if value == Relation.NEIGHBOR],
            target_area=[total * self.ratios[z] for z in zones],
            min_area=[float(z.min_block_area) for z in zones],
            locked=list(locked.items()),
            rules=self._rules(),
            seed=seed,
            threads=min(8, data.workers),
        )
        return np.array(zone), np.array(patch)


def _dissolve(cells: np.ndarray, whole: Polygon | None) -> list[Polygon]:
    """Outline of neighbouring cells without the hairline gaps between them."""
    if whole is not None:
        return [whole]
    if len(cells) == 1:
        return [cells[0]]
    shapes = []
    for shape in shapely.get_parts(join_shapes(cells)):
        holes = [ring for ring in shape.interiors if Polygon(ring).area > 100]
        shapes.append(Polygon(shape.exterior, holes))
    return shapes


@dataclass(frozen=True)
class _Block:
    """Ground of one zone between streets, before it is divided into parcels."""

    shape: Polygon
    zone: TerritoryZone
    part: int
    patch: int


def _cells_as_parcels(cells: np.ndarray, smallest: float) -> list[Polygon] | None:
    """The cells as parcels, small ones joined to a neighbour; None if the parcels must be much larger than cells."""
    if len(cells) < 2 or smallest > 1.5 * np.median(shapely.area(cells)):
        return None
    parcels = list(cells)
    while len(parcels) > 1:
        k = min(range(len(parcels)), key=lambda i: parcels[i].area)
        if parcels[k].area >= smallest:
            break
        small = parcels.pop(k)
        common = [sum(line.length for line in borders([parcel, small])) for parcel in parcels]
        j = int(np.argmax(common))
        joined = _dissolve(np.array([parcels[j], small], dtype=object), None)
        if common[j] == 0 or len(joined) != 1:
            return None
        parcels[j] = joined[0]
    return parcels


def _streets_between(blocks: list[_Block]) -> list[tuple[LineString, int]]:
    """Borders of blocks within a part, with the number of the part."""
    shapes = np.array([block.shape for block in blocks], dtype=object)
    a, b = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=0.05)
    return [
        (line, blocks[i].part)
        for i, j in zip(a.tolist(), b.tolist())
        if i < j and blocks[i].part == blocks[j].part
        for line in borders([blocks[i].shape, blocks[j].shape])
    ]


def generate_plan(data: PlanInput) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Zones with the column ``territory_zone`` and roads with ``road_lvl`` and ``roads_width``."""
    started = time.perf_counter()
    seed = data.seed if data.seed is not None else int(np.random.SeedSequence().generate_state(1)[0])
    norms = data.norms
    local_width = data.road_widths["local road"]
    width = {
        "regulated highway, arterial": data.road_widths["high speed highway"],
        "regulated highway, district": data.road_widths["regulated highway"],
        **{level: local_width for level in _LOCAL_LEVELS},
    }
    arterial, collector = "regulated highway, arterial", "regulated highway, district"
    terrain = data.terrain
    arterial_grade, collector_grade, local_grade = norms.max_grades
    grade = {arterial: arterial_grade, collector: collector_grade, **{level: local_grade for level in _LOCAL_LEVELS}}
    radius = {level: norms.curve_radii[2] for level in _LOCAL_LEVELS}
    radius[arterial], radius[collector] = norms.curve_radii[:2]
    roads: list[tuple[LineString, str]] = []

    kept_streets = []  # the plan has a gap under these lines, so they stay on any slope
    polygons = []
    for polygon in data.polygons:
        if polygon.area < 1:
            continue
        polygon, links = patch_holes(polygon)
        polygons.append(polygon)
        kept_streets += [(link, _LOCAL_LEVELS[0]) for link in links]
    total = sum(polygon.area for polygon in polygons)
    held = {zone for zone, _ in data.fixed_points}
    ratios = fitting_ratios(data.ratios, total, held)
    continued = [(zone, point) for zone, point in data.continued_points if zone in ratios]
    data = replace(data, fixed_points=data.fixed_points + continued)

    with ThreadPoolExecutor(data.workers) as pool:
        splitter = _Splitter(data, pool, seed)

        def smooth(parents, found, lines, spacing, level, smallest=None):
            """Parts with their parents, and the streets between them, after the streets of a level are smoothed."""
            return smooth_streets(
                parents,
                [part for part, _ in found],
                [i for _, i in found],
                lines,
                spacing,
                radius[level],
                fixed_points=splitter.held,
                clearance=width[level] / 2 + 2,
                terrain=terrain,
                max_grade=grade[level],
                smallest=smallest,
                square=level in _LOCAL_LEVELS,
            )

        # 1. streets
        main_lines, entries = [], []
        if data.outside_roads:
            site = join_shapes(polygons)
            inside = shapely.union_all([line for line, _ in data.inside_roads]) if data.inside_roads else None
            entries = find_entries(data.outside_roads, site, inside)
            for rank, level in ((ARTERIAL, arterial), (DISTRICT, collector)):
                lines = continue_roads(
                    [e for e in entries if e["rank"] == rank],
                    site,
                    main_lines,
                    terrain=terrain,
                    max_grade=grade[level],
                    built=inside,
                )
                main_lines += lines
                clipped = shapely.get_parts(shapely.intersection(np.array(lines, dtype=object), site)) if lines else []
                roads += [(line, level) for line in clipped if line.geom_type == "LineString" and line.length > 1]
        scrap = min(60_000, 0.15 * norms.microdistrict_area)
        parts = [part for polygon in polygons for part in cut_by_lines(polygon, main_lines, scrap)]
        large = 1.25 * norms.district_area
        arterial_spacing, district_spacing, local_spacing = norms.junction_spacing
        found, lines = splitter.level(
            [(p, norms.district_area if p.area > large else 2 * p.area) for p in parts], width[arterial], arterial_grade
        )
        parts, _, lines = smooth(parts, found, lines, arterial_spacing, arterial)
        roads += [(line, arterial) for line, _ in lines]
        found, lines = splitter.level(
            [(part, norms.microdistrict_area) for part in parts], width[collector], collector_grade
        )
        parts, _, lines = smooth(parts, found, lines, district_spacing, collector)
        roads += [(line, collector) for line, _ in lines]
        microdistrict = _group_small_parts(parts, norms.microdistrict_area)

        # 2. zones
        smallest = min(zone.min_block_area for zone in ratios)
        cell_area = max(min(2.1 * smallest, total / 60), 0.5 * smallest, total / MAX_CELLS)
        found, lines = splitter.level([(part, cell_area) for part in parts], local_width, local_grade)
        cells, part_of, _ = smooth(parts, found, lines, 2 * local_spacing, _LOCAL_LEVELS[0])
        cells, part_of = _cut_cells_with_several_points(cells, part_of, data.fixed_points)
        main = [line for line, level in roads if level in (arterial, collector)]
        main += [line for line, line_width in data.inside_roads if line_width >= width[collector]]
        assignment = _Assignment(data, cells, microdistrict[part_of], shapely.union_all(main) if main else None, ratios)
        zone_of, patch_of = assignment.run(seed & 0xFFFFFFFF)
        cells = assignment.cells

        # 3. parcels
        members = defaultdict(list)
        for i, key in enumerate(zip(part_of.tolist(), patch_of.tolist())):
            members[key].append(i)
        cells_in_part = np.bincount(part_of)
        blocks: list[_Block] = []
        for patch, ((part, _), inside_patch) in enumerate(members.items()):
            zone = assignment.zones[zone_of[inside_patch[0]]]
            whole = parts[part] if len(inside_patch) == cells_in_part[part] else None
            shapes = None
            if data.split_parcels:  # streets between cells go on across the borders of zones
                shapes = _cells_as_parcels(cells[inside_patch], 1.25 * zone.min_block_area)
            blocks += [_Block(shape, zone, part, patch) for shape in shapes or _dissolve(cells[inside_patch], whole)]
        blocks.sort(key=lambda block: block.part)
        shapes, owner, lines = smooth(
            parts,
            [(block.shape, block.part) for block in blocks],
            _streets_between(blocks),
            2 * local_spacing,
            _LOCAL_LEVELS[0],
            [1.12 * block.zone.min_block_area for block in blocks],  # the streets still take their width
        )
        order = {part: [block for block in blocks if block.part == part] for part in set(owner)}
        blocks = [
            replace(block, shape=shape)
            for shape, block in zip(shapes, (block for part in dict.fromkeys(owner) for block in order[part]))
        ]
        tree = shapely.STRtree([block.shape for block in blocks])
        for line, _ in lines:
            sides = tree.query(line.interpolate(0.5, normalized=True), predicate="dwithin", distance=0.5)
            between_zones = len({blocks[k].patch for k in sides}) > 1
            roads.append((line, _LOCAL_LEVELS[0 if between_zones else 1]))
        if data.split_parcels:
            solid = []
            for block in blocks:
                shape, links = patch_holes(block.shape)
                solid.append(shape)
                kept_streets += [(link, _LOCAL_LEVELS[1]) for link in links]
            goals = [(shape, 1.25 * block.zone.min_block_area) for shape, block in zip(solid, blocks)]
            found, lines = splitter.level(goals, local_width, local_grade, at_least=True)
            shapes, owner, lines = smooth(
                solid,
                found,
                lines,
                2 * local_spacing,
                _LOCAL_LEVELS[1],
                [1.12 * blocks[i].zone.min_block_area for _, i in found],
            )
            roads += [(line, _LOCAL_LEVELS[1]) for line, _ in lines]
            zones = [blocks[i].zone for i in owner]
        else:
            shapes, zones = [block.shape for block in blocks], [block.zone for block in blocks]

    if terrain is not None:
        # short stubs outside the site stand for the roads that enter it
        stubs = [LineString([e["point"] - 10 * e["heading"], e["point"]]) for e in entries]
        others = [line for line, _ in data.inside_roads] + [line for line, _ in kept_streets] + stubs
        served = [shape for shape, zone in zip(shapes, zones) if zone.kind != _G]
        stay = drop_steep_streets([(line, grade[level]) for line, level in roads], served, terrain, others)
        roads = [(part, level) for (_, level), parts_of in zip(roads, stay) for part in parts_of]
    roads = kept_streets + roads
    if terrain is not None:
        steep = sum(terrain.steep_length([line], grade[level]) for line, level in roads)
        if steep > 0:
            logger.warning(
                f"{steep:.0f} m of streets are steeper than norms.max_grades: no gentler way was found to join them"
            )
    logger.debug(f"{len(shapes)} zones, {len(cells)} cells in {time.perf_counter() - started:.1f} s")
    zones_gdf = gpd.GeoDataFrame({"territory_zone": zones}, geometry=shapes, crs=data.crs)
    roads_gdf = gpd.GeoDataFrame(
        {"road_lvl": [level for _, level in roads], "roads_width": [float(width[level]) for _, level in roads]},
        geometry=[line for line, _ in roads],
        crs=data.crs,
    )
    return zones_gdf, roads_gdf
