import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy import ndarray
from shapely import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.coords import CoordinateSequence
from shapely.ops import polygonize, unary_union


def rotate_coords(coords: CoordinateSequence | ndarray, pivot: Point, angle_rad: float) -> list[tuple[float, float]]:
    px, py = pivot.x, pivot.y
    cos_angle = math.cos(angle_rad)
    sin_angle = math.sin(angle_rad)
    rotated_coords = []
    for x, y in coords:
        translated_x = x - px
        translated_y = y - py

        rotated_x = translated_x * cos_angle - translated_y * sin_angle
        rotated_y = translated_x * sin_angle + translated_y * cos_angle

        final_x = rotated_x + px
        final_y = rotated_y + py
        rotated_coords.append((final_x, final_y))
    return rotated_coords


def polygon_angle(rect: Polygon) -> float:
    rect = rect.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return 0
    coords = list(rect.exterior.coords)[:-1]
    sides = [(coords[0], coords[1]), (coords[1], coords[2])]

    lengths = [math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) for (x1, y1), (x2, y2) in sides]
    long_side_idx = lengths.index(max(lengths))
    long_side = sides[long_side_idx]

    (x1, y1), (x2, y2) = long_side
    angle_rad = math.atan2(y2 - y1, x2 - x1)
    return angle_rad


def normalize_coords(coords: CoordinateSequence | ndarray, bounds: tuple):
    minx, miny, maxx, maxy = bounds
    width = maxx - minx
    height = maxy - miny
    scale = max(width, height)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    normalized_coords = [((x - cx) / scale + 0.5, (y - cy) / scale + 0.5) for x, y in coords]
    return normalized_coords


def denormalize_coords(normalized_coords: CoordinateSequence | ndarray, bounds: tuple):
    minx, miny, maxx, maxy = bounds
    width = maxx - minx
    height = maxy - miny
    scale = max(width, height)
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    denormalized_coords = [((x - 0.5) * scale + cx, (y - 0.5) * scale + cy) for x, y in normalized_coords]

    return denormalized_coords


def geom2multilinestring(geom):
    def convert_polygon(polygon: Polygon):
        lines = []
        exterior = LineString(polygon.exterior.coords)
        lines.append(exterior)
        interior = [LineString(p.coords) for p in polygon.interiors]
        lines = lines + interior
        return lines

    def convert_multipolygon(polygon: MultiPolygon):
        return MultiLineString(sum([convert_polygon(p) for p in polygon.geoms], []))

    if geom.geom_type == "Polygon":
        return MultiLineString(convert_polygon(geom))
    if geom.geom_type == "MultiPolygon":
        return convert_multipolygon(geom)
    if geom.geom_type in ["MultiLineString", "LineString"]:
        return geom
    return LineString()


def explode_linestring(geometry: LineString) -> list[LineString]:
    """A function to return all segments of a linestring as a list of linestrings"""
    coords_ext = geometry.coords  # Create a list of all line node coordinates
    result = [LineString(part) for part in zip(coords_ext, coords_ext[1:])]
    return result


def _inner_points(polygons: gpd.GeoSeries) -> gpd.GeoSeries:
    """A point inside each polygon; a representative point can lie on the border, where rounding puts it outside."""
    points = polygons.representative_point()
    on_border = (points.distance(polygons.boundary) < 1e-3) & (polygons.area >= 1)
    if on_border.any():
        circles = shapely.maximum_inscribed_circle(polygons[on_border].values, tolerance=0.1)
        points[on_border] = shapely.get_point(circles, 0)
    return points


def territory_splitter(
    gdf_to_split: gpd.GeoDataFrame,
    splitters: gpd.GeoDataFrame | list[gpd.GeoDataFrame],
    return_splitters=False,
    reproject_attr=False,
    select_by_point=False,
    working_crs=None,
) -> gpd.GeoDataFrame:

    original_crs = gdf_to_split.crs
    local_crs = working_crs if working_crs is not None else gdf_to_split.estimate_utm_crs()
    gdf_to_split = gdf_to_split.to_crs(local_crs)
    if isinstance(splitters, list):
        splitters = pd.concat(splitters, ignore_index=True)
    splitters = splitters.to_crs(local_crs)
    lines_orig = gdf_to_split.geometry.apply(geom2multilinestring).to_list()
    lines_splitters = splitters.geometry.apply(geom2multilinestring).to_list()
    polygons = gpd.GeoDataFrame(geometry=list(polygonize(unary_union(lines_orig + lines_splitters))), crs=local_crs)
    if select_by_point:
        # The polygonized linework contains every territory boundary, so each
        # face lies entirely inside or outside the input territory. A spatial
        # lookup of one interior point avoids intersecting every face with the
        # union of all zones, which is prohibitively slow for large plans.
        face_points = gpd.GeoDataFrame(geometry=_inner_points(polygons.geometry), crs=local_crs)
        inside = face_points.sjoin(gdf_to_split[["geometry"]], how="inner", predicate="within")
        polygons = polygons.loc[inside.index.unique()].copy()
    else:
        polygons = polygons.clip(gdf_to_split, keep_geom_type=True).explode()

    polygons_points = polygons.copy()
    polygons_points.geometry = _inner_points(polygons.geometry)
    joined_ind = polygons_points.sjoin(splitters, how="inner", predicate="within").index.tolist()
    polygons["is_splitter"] = polygons.index.isin(joined_ind)

    # polygons.geometry = polygons.apply(
    #     lambda x: Polygon(x.geometry.exterior) if not x["is_splitter"] else x.geometry, axis=1
    # )
    # non_splitters = polygons[~polygons["is_splitter"]]
    # contains = non_splitters.sjoin(non_splitters, predicate="contains")
    # to_kick = contains[~(contains.index == contains["index_right"])]["index_right"].to_list()
    # polygons.drop(index=to_kick, inplace=True)

    polygons = polygons[polygons.area >= 1]

    if reproject_attr:
        attrs_joined = polygons_points.loc[polygons.index].sjoin(gdf_to_split, how="left", predicate="within")
        cols_left = set(polygons_points.columns)
        cols_to_add = [c for c in attrs_joined.columns if c not in cols_left and c != "index_right"]
        if cols_to_add:
            polygons = polygons.join(attrs_joined[cols_to_add])

    if not return_splitters:
        return polygons[~polygons["is_splitter"]].to_crs(original_crs).drop(columns=["is_splitter"])

    return polygons.to_crs(original_crs)


def extend_linestring(line: LineString, distance: float = 1.0) -> LineString:
    if len(line.coords) < 2:
        raise ValueError("LineString must have at least two points.")

    x0, y0 = line.coords[0]
    x1, y1 = line.coords[1]
    dx_start = x0 - x1
    dy_start = y0 - y1
    length_start = math.hypot(dx_start, dy_start)
    unit_dx_start = dx_start / length_start
    unit_dy_start = dy_start / length_start
    new_start = (x0 + unit_dx_start * distance, y0 + unit_dy_start * distance)

    xN_1, yN_1 = line.coords[-2]
    xN, yN = line.coords[-1]
    dx_end = xN - xN_1
    dy_end = yN - yN_1
    length_end = math.hypot(dx_end, dy_end)
    unit_dx_end = dx_end / length_end
    unit_dy_end = dy_end / length_end
    new_end = (xN + unit_dx_end * distance, yN + unit_dy_end * distance)

    new_coords = [new_start] + list(line.coords[1:-1]) + [new_end]
    return LineString(new_coords)


def join_shapes(shapes):
    """Union without the hairline gaps between the shapes."""
    # a mitred buffer of the union needs the grid: noise in the vertices can make it empty or invalid
    return shapely.union_all(shapes, grid_size=0.01).buffer(0.5, join_style="mitre").buffer(-0.5, join_style="mitre")
