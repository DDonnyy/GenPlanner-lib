import json
import math
import time
from collections import defaultdict

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely import (
    GeometryCollection,
    LineString,
    Point,
    STRtree,
    intersection,
    linestrings,
    points,
    union_all,
    voronoi_polygons,
)
from shapely.geometry import MultiPoint, MultiPolygon, Polygon
from shapely.ops import nearest_points, polygonize, unary_union

from genplanner._config import config
from genplanner._rust import optimize_territory_zoning  # pylint: disable=no-name-in-module
from genplanner.errors.errors import SplitPolygonValidationError
from genplanner.utils import (
    denormalize_coords,
    geom2multilinestring,
    normalize_coords,
    polygon_angle,
    rotate_coords,
)
from genplanner.zones.abc_zone import Zone

logger = config.logger
roads_width_def = config.roads_width_def.copy()

GLOBAL_POINT_POOL_SEED = config.point_pool_seed
GLOBAL_POINT_POOL_SIZE = config.point_pool_size
_rng_global = np.random.default_rng(GLOBAL_POINT_POOL_SEED)

GLOBAL_POINT_POOL_U01 = _rng_global.random((GLOBAL_POINT_POOL_SIZE, 2), dtype=np.float64)


def _zones_from_voronoi(voronoi_polys, voronoi_points, point2zone_list, local_crs):
    """Match cells to sites and dissolve each zone in polygon-first order."""
    point_indices, polygon_indices = STRtree(voronoi_polys).query(voronoi_points, predicate="within")
    # GeoPandas sjoin visits each left polygon before its matching points.
    order = np.lexsort((point_indices, polygon_indices))
    groups = defaultdict(list)
    for polygon_index, point_index in zip(polygon_indices[order], point_indices[order]):
        groups[point2zone_list[point_index]].append(voronoi_polys[polygon_index])
    zone_ids = sorted(groups)
    return gpd.GeoDataFrame(
        {"zone_id": zone_ids},
        geometry=[union_all(groups[zone_id]) for zone_id in zone_ids],
        crs=local_crs,
    )


def _clip_zones(zones_gdf, polygon):
    """Clip polygonal zones directly, retaining GeoPandas handling for collections."""
    # GeoPandas clip returns candidates in spatial-index order, including in the final output.
    positions = zones_gdf.sindex.query(polygon, predicate="intersects")
    selected = zones_gdf.iloc[positions].copy()
    clipped = intersection(selected.geometry.array, polygon)
    if any(geometry.geom_type == "GeometryCollection" for geometry in clipped):
        return zones_gdf.clip(polygon, keep_geom_type=True)
    selected.geometry = clipped
    result = selected.loc[selected.geom_type.isin(["Polygon", "MultiPolygon"])]
    return result


def _is_finite_number(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


class MultiPolygonSplitError(Exception):
    """Raised when optimizer returns MultiPolygon and allow_multipolygon is False."""

    pass


def _validate_zone_ratios(zone_ratios, *, run_name: str | None = None):
    if not isinstance(zone_ratios, dict):
        raise SplitPolygonValidationError(
            "zone_ratios",
            f"expected dict[BaseZone, float], got {type(zone_ratios).__name__}",
            run_name=run_name,
        )
    if not zone_ratios:
        raise SplitPolygonValidationError("zone_ratios", "must be non-empty", run_name=run_name)

    for k, v in zone_ratios.items():
        if not isinstance(k, Zone):
            raise SplitPolygonValidationError(
                "zone_ratios",
                f"all keys must be BaseZone, got key {k!r} of type {type(k).__name__}",
                run_name=run_name,
            )
        if not _is_finite_number(v):
            raise SplitPolygonValidationError(
                "zone_ratios",
                f"all values must be finite numbers (float), got {v!r} of type {type(v).__name__}",
                run_name=run_name,
            )
        if v <= 0.0:
            raise SplitPolygonValidationError("zone_ratios", f"ratio for {k!r} must be > 0, got {v}", run_name=run_name)


def _validate_zone_pairs(field: str, pairs, *, run_name: str | None = None):
    if not isinstance(pairs, list):
        raise SplitPolygonValidationError(
            field,
            f"expected list[tuple[BaseZone, BaseZone]], got {type(pairs).__name__}",
            run_name=run_name,
        )
    if not pairs:
        return

    seen_undirected: set[frozenset["Zone"]] = set()

    for i, item in enumerate(pairs):
        if not isinstance(item, tuple) or len(item) != 2:
            raise SplitPolygonValidationError(
                field,
                f"item #{i} must be tuple(BaseZone, BaseZone), got {item!r}",
                run_name=run_name,
            )
        a, b = item
        if not isinstance(a, Zone) or not isinstance(b, Zone):
            raise SplitPolygonValidationError(
                field,
                f"item #{i} must contain BaseZone objects, got ({type(a).__name__}, {type(b).__name__})",
                run_name=run_name,
            )
        if a == b:
            raise SplitPolygonValidationError(
                field,
                f"item #{i}: self-pair ({a!r}, {b!r}) is not allowed",
                run_name=run_name,
            )
        key = frozenset((a, b))
        if key in seen_undirected:
            raise SplitPolygonValidationError(
                field,
                f"duplicate undirected pair found at item #{i}: ({a!r}, {b!r}) (duplicates also include reversed order)",
                run_name=run_name,
            )
        seen_undirected.add(key)


def _validate_zone_fixed_point(zone_fixed_point, *, run_name: str | None = None):
    if not isinstance(zone_fixed_point, dict):
        raise SplitPolygonValidationError(
            "zone_fixed_point",
            f"expected dict[BaseZone, Point], got {type(zone_fixed_point).__name__}",
            run_name=run_name,
        )

    if not zone_fixed_point:
        return {}

    for k, v in zone_fixed_point.items():
        if not isinstance(k, Zone):
            raise SplitPolygonValidationError(
                "zone_fixed_point",
                f"key must be BaseZone, got {type(k).__name__}",
                run_name=run_name,
            )

        if not isinstance(v, Point):
            raise SplitPolygonValidationError(
                "zone_fixed_point",
                f"value for {k!r} must be shapely.geometry.Point, got {type(v).__name__}",
                run_name=run_name,
            )

        if v.is_empty or not v.is_valid:
            raise SplitPolygonValidationError(
                "zone_fixed_point",
                f"Point for {k!r} must be non-empty and valid",
                run_name=run_name,
            )


def _validate_bool(field: str, v, *, run_name: str | None = None):
    if not isinstance(v, bool):
        raise SplitPolygonValidationError(field, f"expected bool, got {type(v).__name__}", run_name=run_name)


def _validate_run_name(run_name, *, run_name_for_error: str | None = None):
    if not isinstance(run_name, str):
        raise SplitPolygonValidationError(
            "run_name", f"expected str, got {type(run_name).__name__}", run_name=run_name_for_error
        )
    if not run_name.strip():
        raise SplitPolygonValidationError("run_name", "must be a non-empty string", run_name=run_name_for_error)


def _validate_split_polygon_args(
    zone_ratios: dict[Zone, float],
    zone_neighbors: list[tuple[Zone, Zone]],
    zone_forbidden: list[tuple[Zone, Zone]],
    zone_fixed_point: dict[Zone, Point],
    run_name: str,
    normalize_rotation: bool = True,
    allow_multipolygon=False,
    write_logs=False,
) -> None:
    _validate_run_name(run_name, run_name_for_error=None)

    _validate_zone_ratios(zone_ratios, run_name=run_name)
    _validate_zone_pairs("zone_neighbors", zone_neighbors, run_name=run_name)
    _validate_zone_pairs("zone_forbidden", zone_forbidden, run_name=run_name)
    _validate_zone_fixed_point(zone_fixed_point, run_name=run_name)
    _validate_bool("allow_multipolygon", allow_multipolygon, run_name=run_name)
    _validate_bool("write_logs", write_logs, run_name=run_name)
    _validate_bool("normalize_rotation", normalize_rotation, run_name=run_name)

    declared = set(zone_ratios.keys())
    for a, b in zone_neighbors:
        if a not in declared or b not in declared:
            raise SplitPolygonValidationError(
                "zone_neighbors",
                f"zone {a!r} or {b!r} not present in zone_ratios keys",
                run_name=run_name,
            )
    for a, b in zone_forbidden:
        if a not in declared or b not in declared:
            raise SplitPolygonValidationError(
                "zone_forbidden",
                f"zone {a!r} or {b!r} not present in zone_ratios keys",
                run_name=run_name,
            )
    for z in zone_fixed_point.keys():
        if z not in declared:
            raise SplitPolygonValidationError(
                "zone_fixed_point",
                f"zone {z!r} not present in zone_ratios keys",
                run_name=run_name,
            )


def _allocate_sites_ratio(
    zone_ratios: dict["Zone", float],
    total_sites: int,
    min_per_zone: int = 2,
    *,
    run_name: str | None = None,
) -> dict["Zone", int]:
    """
    Allocate total_sites across zones proportional to sqrt(ratio),
    with each zone having at least min_per_zone.
    Returns dict {zone: count}.
    """
    zones = list(zone_ratios.keys())
    Z = len(zones)

    if Z == 0:
        raise SplitPolygonValidationError("zone_ratios", "must be non-empty", run_name=run_name)
    if total_sites < min_per_zone * Z:
        raise SplitPolygonValidationError(
            "sites_allocation",
            f"total_sites={total_sites} is too small for min_per_zone={min_per_zone} and Z={Z} (need at least {min_per_zone * Z})",
            run_name=run_name,
        )

    ratios = np.array([float(zone_ratios[z]) for z in zones], dtype=np.float64)

    w = ratios / ratios.sum()

    counts = np.full(Z, min_per_zone, dtype=np.int64)
    remaining = total_sites - min_per_zone * Z
    if remaining == 0:
        return {z: int(c) for z, c in zip(zones, counts)}

    target = w * remaining
    add = np.floor(target).astype(np.int64)
    counts += add
    leftover = remaining - int(add.sum())

    if leftover > 0:
        remainders = target - add
        order = np.argsort(-remainders)
        for k in range(leftover):
            counts[order[k]] += 1

    return {z: int(c) for z, c in zip(zones, counts)}


def _sample_points_from_global_pool(
    total_sites: int,
    seed: int,
) -> np.ndarray:
    """
    Deterministically choose total_sites points from GLOBAL_POINT_POOL_U01,
    allowing repeats if total_sites > pool size.
    Returns array shape (total_sites, 2).
    """
    pool = GLOBAL_POINT_POOL_U01
    pool_n = pool.shape[0]

    rng = np.random.default_rng(seed)

    if total_sites <= pool_n:
        idx = rng.permutation(pool_n)[:total_sites]
        return pool[idx].copy()

    idx = rng.integers(0, pool_n, size=total_sites, endpoint=False)
    return pool[idx].copy()


def _validate_polygon(polygon_to_split, *, run_name: str | None = None) -> tuple[Polygon, list[LineString]]:
    if not isinstance(polygon_to_split, Polygon):
        raise SplitPolygonValidationError(
            "polygon_to_split",
            f"expected shapely.geometry.Polygon, got {type(polygon_to_split).__name__}",
            run_name=run_name,
        )
    if polygon_to_split.is_empty:
        raise SplitPolygonValidationError("polygon_to_split", "polygon is empty", run_name=run_name)
    if not polygon_to_split.is_valid:
        raise SplitPolygonValidationError(
            "polygon_to_split",
            "polygon is not valid (self-intersection or similar)",
            run_name=run_name,
        )

    return patch_holes(polygon_to_split)


def patch_holes(polygon: Polygon) -> tuple[Polygon, list[LineString]]:
    """Join each hole to the outline by a narrow corridor and return the lines of these corridors."""
    corridor = roads_width_def.get("local road") / 2
    new_roads = []
    inner_geoms = [Polygon(ring) for ring in polygon.interiors]
    while len(inner_geoms) > 0:
        lines = []
        for i in range(len(inner_geoms)):
            all_but_cur = inner_geoms.copy()
            poly = all_but_cur.pop(i)
            fix_road = LineString(nearest_points(poly, GeometryCollection(all_but_cur + [polygon.exterior])))
            new_roads.append(fix_road)
            lines.append(fix_road.buffer(corridor, quad_segs=2).exterior)
        polygons = list(polygonize(unary_union([geom2multilinestring(polygon)] + lines)))
        # a corridor may cover the representative point; the largest face inside the polygon is then the rest of it
        faces = [face for face in polygons if polygon.contains(face.representative_point())]
        repr_point = polygon.representative_point()
        polygon = max(faces, key=lambda face: (face.contains(repr_point), face.area))
        inner_geoms = [Polygon(ring) for ring in polygon.interiors]
    return polygon, new_roads


def _normalized_heights(terrain, bounds, pivot, angle) -> tuple[list[float], int]:
    """Heights of the ground on a grid over the unit square of the optimizer, in its units, and the grid's columns."""
    west, south, east, north = bounds
    scale = max(east - west, north - south)
    columns = int(np.clip(scale / terrain.step, 8, 48)) + 1
    side = (np.linspace(0, 1, columns) - 0.5) * scale
    x, y = np.meshgrid(side + (west + east) / 2, side + (south + north) / 2)
    xy = np.column_stack([x.ravel(), y.ravel()])
    if angle is not None:
        cos, sin = math.cos(angle), math.sin(angle)
        origin = np.array([pivot.x, pivot.y])
        xy = (xy - origin) @ np.array([[cos, sin], [-sin, cos]]) + origin
    heights = terrain.heights_at(xy)
    return ((heights - heights.mean()) / scale).tolist(), columns


def split_polygon(
    polygon_to_split: Polygon,
    zone_ratios: dict[Zone, float],
    zone_neighbors: list[tuple[Zone, Zone]],
    zone_forbidden: list[tuple[Zone, Zone]],
    zone_fixed_point: dict[Zone, Point],
    local_crs: CRS,
    run_name: str,
    geom_simplify_tol: float,
    normalize_rotation: bool = True,
    allow_multipolygon=False,
    write_logs=False,
    seed=None,
    sites_multiplier=5,
    max_iterations=2000,
    deadline=None,
    terrain=None,
    max_grade=0.08,
) -> (gpd.GeoDataFrame, gpd.GeoDataFrame):

    _validate_split_polygon_args(
        zone_ratios=zone_ratios,
        zone_neighbors=zone_neighbors,
        zone_forbidden=zone_forbidden,
        zone_fixed_point=zone_fixed_point,
        run_name=run_name,
        allow_multipolygon=allow_multipolygon,
        write_logs=write_logs,
        normalize_rotation=normalize_rotation,
    )
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise SplitPolygonValidationError("max_iterations", "must be a positive integer", run_name=run_name)

    polygon_to_split, roads_lines = _validate_polygon(polygon_to_split, run_name=run_name)

    areas_init = pd.DataFrame(list(zone_ratios.items()), columns=["zone", "ratio"])
    fallback_zone_name = areas_init.loc[areas_init["ratio"].idxmax(), "zone"]

    zones_ordered = list(areas_init["zone"])
    zone2idx = {z: i for i, z in enumerate(zones_ordered)}
    idx2zone = {i: z for i, z in enumerate(zones_ordered)}

    zone_neighbors_idx: list[tuple[int, int]] = [(zone2idx[a], zone2idx[b]) for (a, b) in zone_neighbors]
    zone_forbidden_idx: list[tuple[int, int]] = [(zone2idx[a], zone2idx[b]) for (a, b) in zone_forbidden]

    pivot_point = None
    angle_rad2rotate = None

    normalized_polygon = polygon_to_split
    if normalize_rotation:
        pivot_point = normalized_polygon.centroid
        angle_rad2rotate = polygon_angle(normalized_polygon)
        normalized_polygon = Polygon(rotate_coords(normalized_polygon.exterior.coords, pivot_point, -angle_rad2rotate))

    bounds = normalized_polygon.bounds

    normalized_polygon = Polygon(normalize_coords(normalized_polygon.exterior.coords, bounds))
    simplified = normalized_polygon.simplify(geom_simplify_tol).buffer(0)
    if isinstance(simplified, Polygon) and not simplified.is_empty:  # simplification can break a narrow neck
        normalized_polygon = simplified

    normalized_border = [round(v, 8) for xy in normalized_polygon.exterior.normalize().coords[::-1] for v in xy]

    fixed_points = []
    for zone, point in zone_fixed_point.items():
        room_idx = zone2idx[zone]
        if normalize_rotation:
            point = Point(rotate_coords(point.coords, pivot_point, -angle_rad2rotate))
        xy = normalize_coords(point.coords, bounds)
        fixed_points.append((xy[0][0], xy[0][1], room_idx))

    full_area = normalized_polygon.area
    areas = areas_init.copy()
    areas["ratio"] = areas["ratio"] / (areas["ratio"].sum())
    areas["area"] = areas["ratio"] * full_area
    target_areas = areas.set_index(areas.index)["area"]
    native_target_areas = areas["area"].sort_index().round(8).tolist()

    Z = len(zone_ratios)
    total_sites = sites_multiplier * Z

    zone2count = _allocate_sites_ratio(
        zone_ratios=zone_ratios, total_sites=total_sites, min_per_zone=2, run_name=run_name
    )
    counts_by_idx = np.zeros(Z, dtype=np.int64)
    for z, cnt in zone2count.items():
        counts_by_idx[zone2idx[z]] = cnt
    base_point2zone = np.repeat(np.arange(Z, dtype=np.int64), counts_by_idx)

    if seed is not None:
        if not isinstance(seed, int):
            raise SplitPolygonValidationError("seed", "seed must be int or None", run_name=run_name)
        run_seed = seed & 0xFFFFFFFF
    else:
        run_seed = np.random.SeedSequence().entropy
        run_seed = int(run_seed) & 0xFFFFFFFF

    relief = {}
    if terrain is not None:
        heights, columns = _normalized_heights(terrain, bounds, pivot_point, angle_rad2rotate)
        relief = {"heights": heights, "height_columns": columns, "max_grade": max_grade}

    attempts = 5
    best_generation = (gpd.GeoDataFrame(), gpd.GeoDataFrame())
    best_multipolygon_count = float("inf")
    best_error = float("inf")

    def roads_from_coords(roads_coords):
        roads_arr = np.asarray(roads_coords, dtype=np.float64).reshape(-1, 4)
        p0 = roads_arr[:, 0:2]
        p1 = roads_arr[:, 2:4]
        p0 = denormalize_coords(p0, bounds)
        p1 = denormalize_coords(p1, bounds)
        if normalize_rotation:
            p0 = rotate_coords(p0, pivot_point, +angle_rad2rotate)
            p1 = rotate_coords(p1, pivot_point, +angle_rad2rotate)
        line_coords = np.stack([p0, p1], axis=1).reshape(-1, 2, 2)  # also without any road
        road_geoms = linestrings(line_coords).tolist()
        return gpd.GeoDataFrame(geometry=road_geoms + roads_lines, crs=local_crs)

    for i in range(attempts):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"GenPlanner generation time limit exceeded in {run_name}")
        try:
            attempt_seed = run_seed + i
            gen_points = _sample_points_from_global_pool(total_sites=total_sites, seed=attempt_seed)

            rng = np.random.default_rng(attempt_seed)
            point2zone = base_point2zone.copy()
            rng.shuffle(point2zone)

            generator_points_xy = gen_points.flatten().round(8).tolist()

            point_fixed_mask = [0.0 for _ in range(total_sites * 2)]
            point2zone_list = point2zone.tolist()

            for x, y, zone_idx in fixed_points:
                generator_points_xy.extend([round(x, 8), round(y, 8)])
                point_fixed_mask.extend([1.0, 1.0])
                point2zone_list.append(int(zone_idx))
            attempt_run_name = f"{run_name}_attempt_{i}"

            if write_logs:
                log_path = f"{attempt_run_name}.jsonl"
                meta = {
                    "type": "meta",
                    "seed": int(run_seed),
                    "crs": str(local_crs),
                    "normalize_rotation": bool(normalize_rotation),
                    "allow_multipolygon": bool(allow_multipolygon),
                    "polygon_coords": normalized_border,
                    "zone_id_to_name": {i: str(z.name) for i, z in idx2zone.items()},
                }
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(meta, ensure_ascii=False) + "\n")

            voronoi_coords, roads_coords = optimize_territory_zoning(
                boundary_xy=normalized_border,
                generator_points_xy=generator_points_xy,
                point2zone=point2zone_list,
                point_fixed_mask=point_fixed_mask,
                zone_target_area=native_target_areas,
                zone_neighbors=zone_neighbors_idx,
                zone_forbidden=zone_forbidden_idx,
                write_logs=write_logs,
                run_name=attempt_run_name,
                max_iterations=max_iterations,
                **relief,
            )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"GenPlanner generation time limit exceeded in {run_name}")

            voronoi_coords = np.asarray(voronoi_coords, dtype=np.float64).reshape(-1, 2)
            voronoi_coords = denormalize_coords(voronoi_coords, bounds)  # shape (n, 2)

            if normalize_rotation:
                voronoi_coords = rotate_coords(voronoi_coords, pivot_point, +angle_rad2rotate)

            voronoi_points = points(voronoi_coords)
            # without extend_to the diagram ends near the sites and distant corners of the polygon are lost
            voronoi_polys = list(voronoi_polygons(MultiPoint(voronoi_points), extend_to=polygon_to_split).geoms)

            zones_gdf = _zones_from_voronoi(voronoi_polys, voronoi_points, point2zone_list, local_crs)

            zones_gdf = _clip_zones(zones_gdf, polygon_to_split)
            zones_gdf["zone"] = zones_gdf["zone_id"].map(idx2zone)

            valid_geometry = (
                zones_gdf.geometry.notna()
                & ~zones_gdf.geometry.is_empty
                & zones_gdf.geometry.is_valid
                & zones_gdf.geom_type.isin(["Polygon", "MultiPolygon"])
            )
            if not valid_geometry.all() or set(zones_gdf["zone_id"]) != set(idx2zone):
                raise RuntimeError("Voronoi clipping produced missing or empty zones")

            multipolygon_count = sum(isinstance(geom, MultiPolygon) for geom in zones_gdf.geometry)

            if multipolygon_count > 0:
                if allow_multipolygon:
                    return zones_gdf[["zone", "geometry"]], roads_from_coords(roads_coords)

                actual_areas = zones_gdf.set_index("zone_id").geometry.area
                aligned = actual_areas.reindex(target_areas.index)
                if aligned.isna().any():
                    area_error = float("inf")
                else:
                    area_error = float(np.mean(np.abs(aligned.values - target_areas.values)))

                if (multipolygon_count < best_multipolygon_count) or (
                    multipolygon_count == best_multipolygon_count and area_error < best_error
                ):
                    best_generation = (zones_gdf.explode(ignore_index=True), roads_from_coords(roads_coords).copy())
                    best_multipolygon_count = multipolygon_count
                    best_error = area_error

                raise MultiPolygonSplitError(
                    f"MultiPolygon returned (count={multipolygon_count}, area_error={area_error:.6f}). Recalculating."
                )

            return zones_gdf[["zone", "geometry"]], roads_from_coords(roads_coords)

        except MultiPolygonSplitError:
            continue
        except TimeoutError:
            raise
        except RuntimeError as e:
            logger.debug(f"[{attempt_run_name} seed={attempt_seed}] split attempt failed: {e}")
            continue
        except Exception as e:
            raise RuntimeError(f"[{attempt_run_name}] {e}") from e

    best_zones, best_roads = best_generation
    if len(best_zones) > 0:
        return best_zones[["zone", "geometry"]], best_roads

    logger.debug(f"[{run_name}] all split attempts failed; the polygon stays whole as {fallback_zone_name}")
    fallback = gpd.GeoDataFrame(geometry=[polygon_to_split], crs=local_crs)
    fallback["zone"] = fallback_zone_name
    empty_roads = gpd.GeoDataFrame()
    return fallback, empty_roads
