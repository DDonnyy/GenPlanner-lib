"""Heights and slopes of the ground on a regular grid."""

import os
from collections.abc import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString

from genplanner._config import config
from genplanner.errors import GenPlannerInitError

logger = config.logger

MARGIN = 200  # m around the site
FINEST_STEP = 10  # m between grid points
MOST_POINTS = 1500  # grid points along one side
SMOOTHING = 15  # m; shorter bumps are levelled when a site is graded
GRADE_BASE = 50  # m; a grade is measured over this length
CONTOUR_STEP = 20  # m between points taken from a contour line
RASTER_HINT = (
    "Reading heights from a raster file needs the optional dependency rasterio. "
    "Install it with: pip install 'genplanner[elevation]'"
)


def _raster_heights(path, xy: np.ndarray, crs, step: float) -> tuple[np.ndarray, float]:
    """Heights at the points from the part of the raster around them, and the size of a raster cell in metres."""
    try:
        import rasterio  # pylint: disable=import-outside-toplevel
        from rasterio.enums import Resampling  # pylint: disable=import-outside-toplevel
        from rasterio.windows import Window  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as error:
        if error.name != "rasterio":
            raise
        raise ImportError(RASTER_HINT) from error

    with rasterio.open(path) as source:
        if source.crs is None:
            raise GenPlannerInitError(f"elevation raster {path} has no CRS")
        x, y = Transformer.from_crs(crs, source.crs, always_xy=True).transform(xy[:, 0], xy[:, 1])
        inverse = ~source.transform
        columns = inverse.a * x + inverse.b * y + inverse.c
        rows = inverse.d * x + inverse.e * y + inverse.f
        left, top = max(int(columns.min()) - 2, 0), max(int(rows.min()) - 2, 0)
        right, bottom = min(int(columns.max()) + 3, source.width), min(int(rows.max()) + 3, source.height)
        if right <= left or bottom <= top:
            raise GenPlannerInitError(f"elevation raster {path} does not cover the territory")
        # a diagonal of the points is as long in metres as in the grid
        cells = max(np.hypot(np.ptp(columns), np.ptp(rows)), 1)
        size = float(np.hypot(*np.ptp(xy, axis=0)) / cells)
        # a detailed raster is averaged to about the step of the grid
        factor = max(step / size, 1)
        shape = max(int((bottom - top) / factor), 1), max(int((right - left) / factor), 1)
        data = source.read(
            1,
            window=Window(left, top, right - left, bottom - top),
            out_shape=shape,
            resampling=Resampling.average if factor > 1 else Resampling.nearest,
            masked=True,
        )
    data = data.astype(float).filled(np.nan)
    # the values belong to the centres of the cells
    rows = (rows - top) * shape[0] / (bottom - top) - 0.5
    columns = (columns - left) * shape[1] / (right - left) - 0.5
    heights = map_coordinates(data, [rows, columns], order=1, mode="nearest")
    outside = (rows < -1) | (columns < -1) | (rows > shape[0]) | (columns > shape[1])
    heights[outside] = np.nan
    return heights, size


def _table_heights(table: gpd.GeoDataFrame, column: str, xy: np.ndarray, crs) -> np.ndarray:
    """Heights between points or contour lines."""
    if table.crs is None:
        raise GenPlannerInitError("elevation must have a CRS")
    table = table[table.geometry.notna() & ~table.geometry.is_empty].to_crs(crs)
    near = table[table.intersects(shapely.box(*xy.min(axis=0), *xy.max(axis=0)).buffer(5 * MARGIN))]
    table = near if len(near) > 0 else table
    shapes = table.geometry.values
    if not np.isin(shapely.get_type_id(shapes), [0, 1, 2, 4, 5]).all():
        raise GenPlannerInitError("elevation must hold points or lines; pass polygons of slopes as `slopes`")
    if column in table.columns:
        coordinates, owner = shapely.get_coordinates(shapely.segmentize(shapes, CONTOUR_STEP), return_index=True)
        heights = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float)[owner]
    elif shapely.has_z(shapes).any():
        coordinates = shapely.get_coordinates(shapely.segmentize(shapes, CONTOUR_STEP), include_z=True)
        coordinates, heights = coordinates[:, :2], coordinates[:, 2]
    else:
        raise GenPlannerInitError(f"elevation has neither the column {column!r} nor Z coordinates")
    known = np.isfinite(heights)
    coordinates, first = np.unique(coordinates[known], axis=0, return_index=True)
    heights = heights[known][first]
    if len(heights) == 0:
        raise GenPlannerInitError("elevation holds no heights")
    if len(heights) == 1:
        return np.full(len(xy), heights[0])
    nearest = NearestNDInterpolator(coordinates, heights)
    spread = coordinates - coordinates.mean(axis=0)
    if len(heights) < 3 or np.linalg.matrix_rank(spread, tol=1e-6 * np.abs(spread).max()) < 2:
        return nearest(xy)  # points on one line have no triangles
    found = LinearNDInterpolator(coordinates, heights)(xy)
    outside = np.isnan(found)
    found[outside] = nearest(xy[outside])
    return found


def _fill_gaps(heights: np.ndarray) -> np.ndarray:
    missing = np.isnan(heights)
    if missing.all():
        raise GenPlannerInitError("elevation has no heights for the territory")
    if missing.any():
        index = distance_transform_edt(missing, return_distances=False, return_indices=True)
        heights = heights[tuple(index)]
    return heights


class Terrain:
    """
    Slopes and, when they are known, heights around a site.

    Slopes and grades are ratios: 0.08 is a rise of 8 m on 100 m. Without heights the direction of a slope is unknown,
    and a street takes the whole slope of the ground as its grade.
    """

    def __init__(self, west: float, south: float, step: float, heights: np.ndarray | None, slopes: np.ndarray):
        self.west, self.south, self.step = west, south, step
        self.heights, self.slopes = heights, slopes

    @classmethod
    def read(
        cls,
        site,
        crs,
        elevation=None,
        slopes: gpd.GeoDataFrame | None = None,
        column: str = "elevation",
        function_crs=None,
    ) -> "Terrain":
        """
        Args:
            site: Shape of the territory in ``crs``.
            crs: Projected CRS of the grid.
            elevation: Path of a raster, points or lines with heights, or a function of coordinates in ``function_crs``.
            slopes: Polygons with the column ``slope_deg``.
            column: Column with the heights of points and lines.
        """
        west, south, east, north = shapely.bounds(shapely.buffer(site, MARGIN))
        step = max(FINEST_STEP, max(east - west, north - south) / MOST_POINTS)
        x, y = np.meshgrid(np.arange(west, east + step, step), np.arange(south, north + step, step))
        xy = np.column_stack([x.ravel(), y.ravel()])
        heights, steepness = None, np.zeros(x.shape)
        if elevation is not None:
            size = 0.0
            if isinstance(elevation, (str, os.PathLike)):
                found, size = _raster_heights(elevation, xy, crs, step)
            elif isinstance(elevation, gpd.GeoDataFrame):
                found = _table_heights(elevation, column, xy, crs)
            elif callable(elevation):
                to_input = Transformer.from_crs(crs, function_crs or crs, always_xy=True)
                found = np.asarray(elevation(*to_input.transform(xy[:, 0], xy[:, 1])), dtype=float)
                found = np.broadcast_to(found, len(xy))
            else:
                raise GenPlannerInitError(
                    "elevation must be a raster path, a GeoDataFrame of points or lines, or a function of x and y, "
                    f"got {type(elevation).__name__}"
                )
            found = np.where(np.isfinite(found), found, np.nan).reshape(x.shape)
            inside = shapely.contains_xy(site, x, y)
            unknown = float(np.isnan(found[inside]).mean()) if inside.any() else 0.0
            if unknown > 0:
                logger.warning(f"Heights are missing on {unknown:.0%} of the territory; the nearest ones are used")
            heights = gaussian_filter(_fill_gaps(found), max(SMOOTHING, 0.75 * size) / step, mode="nearest")
            steepness = np.hypot(*np.gradient(heights, step))
        if slopes is not None and len(slopes) > 0:
            steepness = np.maximum(steepness, cls._polygon_slopes(slopes, xy, crs).reshape(x.shape))
        return cls(west, south, step, heights, steepness)

    @staticmethod
    def _polygon_slopes(slopes: gpd.GeoDataFrame, xy: np.ndarray, crs) -> np.ndarray:
        if "slope_deg" not in slopes.columns:
            raise GenPlannerInitError("`slope_deg` column not found in slopes")
        if slopes.crs is None:
            raise GenPlannerInitError("slopes must have a CRS")
        slopes = slopes[slopes.geometry.notna() & ~slopes.geometry.is_empty].to_crs(crs)
        if not slopes.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            raise GenPlannerInitError("slopes must hold only polygons")
        degrees = pd.to_numeric(slopes["slope_deg"], errors="coerce").to_numpy(dtype=float)
        if not ((degrees >= 0) & (degrees < 90)).all():
            raise GenPlannerInitError("`slope_deg` must hold angles from 0 to 90 degrees")
        parts, polygon = shapely.get_parts(shapely.make_valid(slopes.geometry.values), return_index=True)
        # vectorized rasters give shapes with thousands of corners: prepared parts are much faster than a tree query
        shapely.prepare(parts)
        part, point = shapely.STRtree(shapely.points(xy)).query(parts)
        inside = shapely.intersects_xy(parts[part], xy[point])
        found = np.zeros(len(xy))
        np.maximum.at(found, point[inside], np.tan(np.radians(degrees))[polygon[part[inside]]])
        return found

    def _sample(self, grid: np.ndarray, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        rows, columns = (xy[:, 1] - self.south) / self.step, (xy[:, 0] - self.west) / self.step
        return map_coordinates(grid, [rows, columns], order=1, mode="nearest")

    def heights_at(self, xy: np.ndarray) -> np.ndarray:
        return self._sample(self.heights, xy)

    def slopes_at(self, xy: np.ndarray) -> np.ndarray:
        return self._sample(self.slopes, xy)

    def steepest(self, shape) -> float:
        """Largest slope in the bounding box of the shape."""
        west, south, east, north = shape.bounds
        columns = slice(max(int((west - self.west) / self.step), 0), int((east - self.west) / self.step) + 2)
        rows = slice(max(int((south - self.south) / self.step), 0), int((north - self.south) / self.step) + 2)
        found = self.slopes[rows, columns]
        return float(found.max()) if found.size else 0.0

    def _climb(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Grade between pairs of points."""
        if self.heights is None:
            return self.slopes_at((start + end) / 2)
        length = np.hypot(*(end - start).T)
        return np.abs(self.heights_at(end) - self.heights_at(start)) / np.maximum(length, 1e-6)

    def _grades_along(self, lines) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Grades of overlapping stretches of ``GRADE_BASE``, their lines and the length each one stands for."""
        lines = np.asarray(lines, dtype=object)
        length = shapely.length(lines)
        base = np.minimum(length, GRADE_BASE)
        count = np.ceil((length - base) / FINEST_STEP).astype(int) + 1
        owner = np.repeat(np.arange(len(lines)), count)
        number = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
        start = number * ((length - base) / np.maximum(count - 1, 1))[owner]
        ends = [
            shapely.get_coordinates(shapely.line_interpolate_point(lines[owner], at))
            for at in (start, start + base[owner])
        ]
        if self.heights is None:
            grade = self._climb(*ends)
        else:  # the length along the street counts, not the distance between the ends
            rise = np.abs(self.heights_at(ends[1]) - self.heights_at(ends[0]))
            grade = rise / np.maximum(base[owner], 1e-6)
        return grade, owner, (length / count)[owner]

    def grades(self, lines) -> np.ndarray:
        """Steepest grade of each line."""
        found = np.zeros(len(lines))
        if len(lines) > 0:
            grade, owner, _ = self._grades_along(lines)
            np.maximum.at(found, owner, grade)
        return found

    def steep_length(self, lines, max_grade: float) -> float:
        """Total length of the stretches steeper than ``max_grade``."""
        if len(lines) == 0:
            return 0.0
        grade, _, weight = self._grades_along(lines)
        return float(weight[grade > max_grade].sum())

    def average(self, shapes, value: Callable[[np.ndarray], np.ndarray] = np.asarray) -> np.ndarray:
        """Mean over each polygon of ``value`` of the slope; ``value`` may return several columns."""
        shapes = np.asarray(shapes, dtype=object)
        every = max(1, int(np.sqrt(np.median(shapely.area(shapes))) / 8 / self.step))
        rows, columns = (np.arange(0, size, every) for size in self.slopes.shape)
        x, y = np.meshgrid(self.west + columns * self.step, self.south + rows * self.step)
        points = shapely.points(x.ravel(), y.ravel())
        shape, point = shapely.STRtree(points).query(shapes, predicate="contains")
        # a shape between the points of the grid takes the slope at its centre
        empty = np.setdiff1d(np.arange(len(shapes)), shape)
        centres = shapely.get_coordinates(shapely.point_on_surface(shapes[empty])).reshape(-1, 2)
        slopes = np.concatenate([self.slopes[np.ix_(rows, columns)].ravel()[point], self.slopes_at(centres)])
        shape = np.concatenate([shape, empty])
        values = np.asarray(value(slopes), dtype=float)
        total = np.zeros((len(shapes), *values.shape[1:]))
        np.add.at(total, shape, values)
        return total / np.bincount(shape, minlength=len(shapes)).reshape(-1, *[1] * (total.ndim - 1))

    def steeper_than(self, slope: float, smallest: float = 1000) -> list:
        """Polygons of the ground steeper than ``slope`` without spots smaller than ``smallest``."""
        rows, columns = np.nonzero(self.slopes > slope)
        half = self.step / 2 + 0.01
        x, y = self.west + columns * self.step, self.south + rows * self.step
        ground = shapely.union_all(shapely.box(x - half, y - half, x + half, y + half))
        return [part for part in shapely.get_parts(ground.simplify(self.step)) if part.area >= smallest]

    def route(self, start, end, region, max_grade: float) -> LineString | None:
        """Way between two points inside the region that climbs at most ``max_grade`` where it can."""
        west, south, east, north = region.bounds
        step = float(np.clip(max(east - west, north - south) / 120, 15, 60))
        x, y = np.meshgrid(np.arange(west, east + step, step), np.arange(south, north + step, step))
        shape = x.shape
        xy = np.vstack([np.column_stack([x.ravel(), y.ravel()]), start, end])
        inside = shapely.contains_xy(region, xy[:, 0], xy[:, 1])
        first, last = len(xy) - 2, len(xy) - 1
        number = np.arange(shape[0] * shape[1]).reshape(shape)
        pairs = []
        for down, right in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):
            a = number[: shape[0] - down, max(-right, 0) : shape[1] - max(right, 0)]
            b = number[down:, max(right, 0) : shape[1] - max(-right, 0)]
            pairs.append(np.column_stack([a.ravel(), b.ravel()]))
        for place in (first, last):
            close = np.flatnonzero(np.hypot(*(xy[:first] - xy[place]).T) < 1.6 * step)
            pairs.append(np.column_stack([np.full(len(close), place), close]))
        inside[[first, last]] = True
        a, b = np.vstack(pairs).T
        keep = inside[a] & inside[b]
        a, b = a[keep], b[keep]
        length = np.hypot(*(xy[a] - xy[b]).T)
        share = self._climb(xy[a], xy[b]) / max_grade
        edge = shapely.distance(shapely.points((xy[a] + xy[b]) / 2), region.boundary) < 60
        cost = length * (1 + 0.3 * share + 25 * np.maximum(share - 0.9, 0) + edge)
        network = coo_matrix((cost, (a, b)), shape=(len(xy), len(xy))).tocsr()
        _, before = dijkstra(network, directed=False, indices=first, return_predecessors=True)
        way = [last]
        while way[-1] != first:
            if before[way[-1]] < 0:
                return None
            way.append(before[way[-1]])
        line = shapely.get_coordinates(LineString(xy[way[::-1]]).simplify(0.6 * step))
        for _ in range(2):  # Chaikin's corner cutting
            corners = np.empty((2 * len(line) - 2, 2))
            corners[::2], corners[1::2] = 0.75 * line[:-1] + 0.25 * line[1:], 0.25 * line[:-1] + 0.75 * line[1:]
            line = np.vstack([line[:1], corners[1:-1], line[-1:]])
        return LineString(line)
