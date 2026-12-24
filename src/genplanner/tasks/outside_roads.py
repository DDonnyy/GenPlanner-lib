"""Continuation of the roads that reach a site from outside."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, nearest_points, substring

from genplanner.utils import extend_linestring, join_shapes

ARTERIAL, DISTRICT = 0, 1

_HIGHWAY_RANK = {
    "motorway": ARTERIAL,
    "trunk": ARTERIAL,
    "primary": ARTERIAL,
    "secondary": ARTERIAL,
    "tertiary": DISTRICT,
}
_LEVEL_RANK = {
    "high speed highway": ARTERIAL,
    "regulated highway, arterial": ARTERIAL,
    "regulated highway": DISTRICT,
    "regulated highway, district": DISTRICT,
}


def road_ranks(roads: gpd.GeoDataFrame, widths: dict[str, float]) -> pd.Series:
    """
    Rank of each road: 0 for arterial roads, 1 for district roads, missing for local ones.

    The OSM column ``highway`` counts first, then ``road_lvl`` of GenPlanner, then ``roads_width``.
    """
    rank = pd.Series(np.nan, index=roads.index, dtype=float)
    if "highway" in roads.columns:
        # OSMnx keeps several values of a merged edge as a list
        first = roads["highway"].map(lambda value: value[0] if isinstance(value, (list, tuple)) and value else value)
        rank = first.map(_HIGHWAY_RANK).astype(float)
        known = first.notna()
    else:
        known = pd.Series(False, index=roads.index)
    if "road_lvl" in roads.columns:
        level = roads["road_lvl"].map(_LEVEL_RANK).astype(float)
        rank = rank.where(known, level)
        known |= level.notna()
    if "roads_width" in roads.columns:
        width = pd.to_numeric(roads["roads_width"], errors="coerce")
        by_width = pd.Series(np.nan, index=roads.index, dtype=float)
        by_width[width >= widths["regulated highway"]] = DISTRICT
        by_width[width >= widths["high speed highway"]] = ARTERIAL
        rank = rank.where(known, by_width)
    return rank


def _parts(geometry) -> list:
    return [part for part in getattr(geometry, "geoms", [geometry]) if not part.is_empty]


def _angle(u, v) -> float:
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def find_entries(roads: list[tuple[LineString, int]], site, inside_roads=None, merge: float = 70) -> list[dict]:
    """
    Points where outside roads meet the border of the site, with the inward direction of the road.

    The carriageways of one road give one entry. A road that already goes on inside the site gives none.
    """
    border = site.boundary
    found = []
    for rank in (ARTERIAL, DISTRICT):
        lines = [line for line, line_rank in roads if line_rank == rank]
        if not lines:
            continue
        outside = shapely.union_all(lines).difference(site)
        merged = linemerge(outside) if outside.geom_type == "MultiLineString" else outside
        for line in _parts(merged):
            if line.geom_type != "LineString" or line.length < 30:
                continue
            back = min(80, line.length)
            for end, behind in (
                (line.coords[0], line.interpolate(back)),
                (line.coords[-1], line.interpolate(line.length - back)),
            ):
                end = np.array(end[:2])
                if border.distance(Point(end)) > 30:
                    continue
                heading = end - np.array(behind.coords[0][:2])
                length = np.linalg.norm(heading)
                if length < 1 or not site.contains(Point(end + heading / length * 60)):
                    continue
                on_border = np.array(nearest_points(border, Point(end))[0].coords[0])
                if inside_roads is not None and inside_roads.distance(Point(on_border)) < 40:
                    continue
                found.append((rank, on_border, heading / length))
    entries: list[dict] = []
    for rank, point, heading in found:
        same = next(
            (e for e in entries if np.linalg.norm(e["point"] - point) < merge and e["heading"] @ heading > 0.5), None
        )
        if same is None:
            entries.append({"rank": rank, "point": point, "heading": heading, "carriageways": [point]})
        elif same["rank"] == rank:
            same["carriageways"].append(point)
    for entry in entries:
        middle = Point(np.mean(entry["carriageways"], axis=0))
        entry["point"] = np.array(nearest_points(border, middle)[0].coords[0])
    return entries


def _smooth_link(a: dict, b: dict) -> LineString:
    """Bezier curve that leaves both entries along their headings."""
    handle = np.linalg.norm(b["point"] - a["point"]) * 0.4
    t = np.linspace(0, 1, 25)[:, None]
    p0, p3 = a["point"], b["point"]
    p1, p2 = p0 + a["heading"] * handle, p3 + b["heading"] * handle
    return LineString((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3)


def continue_roads(
    entries: list[dict],
    site,
    existing: list[LineString],
    turn: float = 45,
    terrain=None,
    max_grade: float = 0.06,
    built=None,
) -> list[LineString]:
    """
    Lines that continue the entries inside the site.

    Opposite entries are joined by a smooth line. An entry without a pair runs straight to the first road or to the
    opposite border. Lines that would follow another road side by side are left out. With a terrain, a line that climbs
    more than ``max_grade`` goes round the steep ground if it can.

    ``existing`` are the lines continued before, ``built`` is the union of the roads that are already inside the site.
    Entries are not joined across several built roads, because these roads already connect them.
    """
    lines: list[LineString] = []
    beside_built = built.buffer(60) if built is not None else Polygon()

    def doubles(line):
        others = [other.buffer(60) for other in existing + lines] + [beside_built]
        return any(line.intersection(other).length > 250 for other in others)

    def crossings(line):
        return len(_parts(substring(line, 5, line.length - 5).intersection(built))) if built is not None else 0

    def around_slopes(line):
        steep = terrain.steep_length([line], max_grade) if terrain is not None else 0
        if steep == 0:
            return line
        way = terrain.route(line.coords[0], line.coords[-1], site, max_grade)
        if way is None or way.length > 2.5 * line.length or terrain.steep_length([way], max_grade) > 0.7 * steep:
            return line
        inside = substring(way, 5, way.length - 5)
        if way.difference(site).length > 0.02 * way.length or doubles(way) or crossings(way) > crossings(line):
            return line
        crossed = [other for other in existing + lines if inside.intersects(other) and not line.crosses(other)]
        return line if crossed else way

    pairs = []
    for i, a in enumerate(entries):
        for j in range(i):
            b = entries[j]
            across = b["point"] - a["point"]
            if np.linalg.norm(across) < 400:
                continue
            turns = _angle(a["heading"], across), _angle(b["heading"], -across)
            if max(turns) < turn:
                pairs.append((sum(turns), i, j))
    joined: set[int] = set()
    for _, i, j in sorted(pairs):
        if i in joined or j in joined:
            continue
        line = around_slopes(_smooth_link(entries[i], entries[j]))
        if line.difference(site).length > 0.02 * line.length or doubles(line) or crossings(line) > 1:
            continue
        if any(len(_parts(line.intersection(other))) > 1 for other in existing + lines):
            continue
        joined |= {i, j}
        lines.append(line)

    west, south, east, north = site.bounds
    reach = 2 * max(east - west, north - south)
    for i, entry in enumerate(entries):
        if i in joined:
            continue
        start, heading = entry["point"], entry["heading"]
        ray = LineString([start + heading, start + heading * reach]).intersection(site)
        rays = [part for part in _parts(ray) if part.geom_type == "LineString"]
        if not rays:
            continue
        ray = min(rays, key=lambda part: part.distance(Point(start)))
        stops = [
            ray.project(point)
            for other in existing + lines + ([built] if built is not None else [])
            for point in _parts(ray.intersection(other))
            if point.geom_type == "Point"
        ]
        ray = substring(ray, 0, min((stop for stop in stops if stop > 30), default=ray.length))
        line = LineString([start, *ray.coords[1:]])
        if line.length > 60:
            line = around_slopes(line)
            if not doubles(line):
                lines.append(line)
    return lines


def _longer(line: LineString) -> LineString:
    """The line with its ends moved outwards a little, so that an end on a border cuts it."""
    grown = scale(line, 1.0005, 1.0005)
    ends = shapely.get_coordinates(line)[[1, 0, -2, -1]]
    moved = shapely.get_coordinates(grown)[[0, -1]] - ends[[1, 3]]
    outwards = ((ends[[1, 3]] - ends[[0, 2]]) * moved).sum(axis=1) > 0
    return grown if outwards.all() else extend_linestring(line, 1)  # an end of a winding line can move inwards


def cut_by_lines(polygon: Polygon, lines: list[LineString], smallest: float) -> list[Polygon]:
    """Parts of the polygon between the lines; a scrap joins the neighbour with the longest common border."""
    crossing = [line for line in lines if line.intersects(polygon)]
    if not crossing:
        return [polygon]
    longer = [_longer(line) for line in crossing]
    faces = shapely.get_parts(
        shapely.polygonize(shapely.get_parts(shapely.node(shapely.union_all([polygon.boundary, *longer]))))
    )
    parts = [face for face in faces if polygon.contains(face.representative_point())]
    alone = []
    while len(parts) > 1:
        k = min(range(len(parts)), key=lambda i: parts[i].area)
        if parts[k].area >= smallest:
            break
        scrap = parts.pop(k)
        common = [shapely.length(shapely.intersection(part, scrap)) for part in parts]
        j = int(np.argmax(common))
        if common[j] == 0:
            alone.append(scrap)
            continue
        union = join_shapes([parts[j], scrap])
        # two slivers can vanish in the union
        parts[j] = max([*_parts(union), parts[j]], key=lambda part: part.area)
    return parts + alone or [polygon]
