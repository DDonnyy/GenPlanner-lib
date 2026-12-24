"""Heights and slopes as an input: how they are read and how a plan follows them."""

import sys

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from genplanner import GenPlanner, GenPlannerInitError, PlanningNorms
from genplanner.tasks.steep_streets import drop_steep_streets
from genplanner.tasks.terrain import Terrain
from genplanner.zones import TerritoryZoneKind

CRS = 32636
WEST, SOUTH = 350_000, 6_630_000
SITE = box(WEST, SOUTH, WEST + 2000, SOUTH + 2000)
LIMITS = {"regulated highway, arterial": 0.06, "regulated highway, district": 0.07}


def territory():
    return gpd.GeoDataFrame(geometry=[SITE], crs=CRS)


def ridge(x, y):
    """A ridge 60 m high from south to north, with slopes up to about 24 %, between flat sides."""
    return 60 * np.exp(-(((x - WEST - 1000) / 150) ** 2))


def incline(x, y):
    return 0.1 * (np.asarray(x) - WEST)


def line(*places):
    return LineString([(WEST + x, SOUTH + y) for x, y in places])


def read(**kwargs):
    return Terrain.read(SITE, CRS, **kwargs)


def grid(step=100, margin=400):
    side = np.arange(-margin, 2000 + margin + step, step)
    x, y = np.meshgrid(WEST + side, SOUTH + side)
    return x.ravel(), y.ravel()


def steep_share(roads, terrain):
    limits = roads["road_lvl"].map(lambda level: LIMITS.get(level, 0.08))
    steep = sum(terrain.steep_length([road], limit) for road, limit in zip(roads.geometry, limits))
    return steep / roads.length.sum()


@pytest.fixture(scope="module")
def flat_and_hilly():
    return [
        GenPlanner(territory(), seed=3, elevation=elevation).features2terr_zones2blocks() for elevation in (None, ridge)
    ]


def test_points_contours_z_and_functions_give_the_same_slope():
    x, y = grid()
    height = incline(x, y)
    contours = [line((d, -500), (d, 2500)) for d in range(-400, 2401, 50)]
    sources = [
        incline,
        gpd.GeoDataFrame({"elevation": height}, geometry=gpd.points_from_xy(x, y), crs=CRS).to_crs(4326),
        gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y, height), crs=CRS),
        gpd.GeoDataFrame({"elevation": [0.1 * d for d in range(-400, 2401, 50)]}, geometry=contours, crs=CRS),
    ]

    for source in sources:
        terrain = read(elevation=source)
        assert terrain.slopes_at([(WEST + 700, SOUTH + 900)])[0] == pytest.approx(0.1, abs=0.003)
        up, across = terrain.grades([line((200, 1000), (1500, 1000)), line((900, 100), (900, 1900))])
        assert up == pytest.approx(0.1, abs=0.003)
        assert across == pytest.approx(0, abs=0.003)


def test_column_with_heights_can_have_another_name():
    x, y = grid()
    table = gpd.GeoDataFrame({"z": incline(x, y)}, geometry=gpd.points_from_xy(x, y), crs=CRS)

    terrain = read(elevation=table, column="z")

    assert terrain.slopes_at([SITE.centroid.coords[0]])[0] == pytest.approx(0.1, abs=0.003)
    with pytest.raises(GenPlannerInitError, match="elevation"):
        read(elevation=table)


@pytest.mark.parametrize("cell", [5, 30])
def test_raster_in_another_crs_with_gaps_gives_the_slope(tmp_path, cell):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    west, south, east, north = gpd.GeoSeries([SITE.buffer(400)], crs=CRS).to_crs(4326).total_bounds
    size = cell / 111_000
    columns, rows = int((east - west) / size / 0.5), int((north - south) / size)
    lon, lat = np.meshgrid(west + (np.arange(columns) + 0.5) * size * 0.5, north - (np.arange(rows) + 0.5) * size)
    places = gpd.GeoSeries(gpd.points_from_xy(lon.ravel(), lat.ravel()), crs=4326).to_crs(CRS)
    heights = incline(places.x, places.y).reshape(rows, columns).astype("float32")
    heights[: rows // 50, :] = -9999
    path = tmp_path / "heights.tif"
    profile = {"driver": "GTiff", "height": rows, "width": columns, "count": 1, "dtype": "float32"}
    transform = from_origin(west, north, size * 0.5, size)
    with rasterio.open(path, "w", crs="EPSG:4326", transform=transform, nodata=-9999, **profile) as target:
        target.write(heights, 1)

    terrain = read(elevation=path)

    places = [(WEST + x, SOUTH + y) for x in (300, 1000, 1700) for y in (300, 1000)]
    assert terrain.slopes_at(places) == pytest.approx(0.1, abs=0.01)
    assert terrain.heights_at(places) == pytest.approx([incline(x, 0) for x, _ in places], abs=2)


def test_raster_without_rasterio_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "rasterio", None)

    with pytest.raises(ImportError, match=r"genplanner\[elevation\]"):
        read(elevation="heights.tif")


def test_slope_polygons_work_alone_and_with_heights():
    steep = gpd.GeoDataFrame(
        {"slope_deg": [10.0, 4.0]},
        geometry=[box(WEST, SOUTH, WEST + 500, SOUTH + 2000), box(WEST, SOUTH, WEST + 900, SOUTH + 2000)],
        crs=CRS,
    ).to_crs(4326)
    places = [(WEST + 200, SOUTH + 1000), (WEST + 700, SOUTH + 1000), (WEST + 1500, SOUTH + 1000)]

    alone, both = read(slopes=steep), read(slopes=steep, elevation=incline)

    assert alone.heights is None
    assert alone.slopes_at(places) == pytest.approx([np.tan(np.radians(10)), np.tan(np.radians(4)), 0], abs=1e-6)
    assert both.slopes_at(places) == pytest.approx([np.tan(np.radians(10)), 0.1, 0.1], abs=0.003)
    # the direction of the slope is unknown, so a street takes all of it
    assert alone.grades([line((200, 500), (200, 1500))])[0] == pytest.approx(np.tan(np.radians(10)), abs=1e-6)


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"elevation": 5}, "raster path"),
        ({"elevation": territory()}, "points or lines"),
        ({"elevation": gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=CRS)}, "Z coordinates"),
        ({"elevation": lambda x, y: np.full(len(x), np.nan)}, "no heights"),
        ({"slopes": territory()}, "slope_deg"),
        ({"slopes": territory().assign(slope_deg=95)}, "0 to 90"),
    ],
)
def test_wrong_terrain_is_an_error(inputs, message):
    with pytest.raises(GenPlannerInitError, match=message):
        GenPlanner(territory(), **inputs)


def test_flat_ground_does_not_change_the_plan(flat_and_hilly):
    zones, roads = flat_and_hilly[0]

    same_zones, same_roads = GenPlanner(
        territory(), seed=3, elevation=lambda x, y: np.full(len(x), 12.0)
    ).features2terr_zones2blocks()

    assert "slope" not in zones.columns and "grade_max" not in roads.columns
    assert (same_zones["slope"] == 0).all() and (same_roads["grade_max"] == 0).all()
    assert shapely.equals_exact(zones.geometry.values, same_zones.geometry.values, 1e-6).all()
    assert shapely.equals_exact(roads.geometry.values, same_roads.geometry.values, 1e-6).all()


def test_streets_avoid_steep_grades(flat_and_hilly):
    terrain = read(elevation=ridge)
    (_, usual), (_, roads) = flat_and_hilly

    assert steep_share(usual, terrain) > 0.05
    assert steep_share(roads, terrain) < 0.25 * steep_share(usual, terrain)
    assert roads["grade_max"].to_numpy() == pytest.approx(terrain.grades(roads.geometry.values), abs=1e-3)


def test_zones_that_need_flat_ground_leave_the_slopes(flat_and_hilly):
    terrain = read(elevation=ridge)

    def slope(zones, kind):
        chosen = zones[[zone.kind == kind for zone in zones["territory_zone"]]]
        return np.average(terrain.average(chosen.geometry.values), weights=chosen.area)

    zones = flat_and_hilly[1][0]
    parks = slope(zones, TerritoryZoneKind.RECREATION)

    assert slope(zones, TerritoryZoneKind.INDUSTRIAL) < 0.025
    assert parks > 2 * slope(zones, TerritoryZoneKind.INDUSTRIAL)
    assert parks > slope(zones, TerritoryZoneKind.RESIDENTIAL)


def test_zones_and_streets_still_cover_a_hilly_site(flat_and_hilly):
    zones, roads = flat_and_hilly[1]

    # a removed street leaves a gap of its own width at most
    uncovered = SITE.difference(shapely.union_all([zones.union_all(), roads.union_all().buffer(15)]))

    assert uncovered.area < 0.02 * SITE.area
    assert zones.area.sum() - zones.union_all().area < 10


def test_unbuildable_ground_is_left_out():
    norms = PlanningNorms(unbuildable_slope=0.15)
    terrain = read(elevation=ridge)

    zones, roads = GenPlanner(territory(), seed=1, elevation=ridge, norms=norms).features2terr_zones2blocks()

    steep = shapely.union_all(terrain.steeper_than(0.15))
    assert steep.area > 100_000
    assert zones.intersection(steep).area.sum() < 10
    assert roads.intersection(steep.buffer(-1)).length.sum() < 1


def test_number_of_threads_does_not_change_a_hilly_plan(flat_and_hilly):
    zones, _ = flat_and_hilly[1]

    alone, _ = GenPlanner(territory(), seed=3, elevation=ridge, parallel=False).features2terr_zones2blocks()

    assert shapely.equals_exact(zones.geometry.values, alone.geometry.values, 1e-6).all()


def test_steep_street_stays_only_when_nothing_else_joins_the_network():
    terrain = read(elevation=ridge)
    west, east = line((500, 200), (500, 1800)), line((1500, 200), (1500, 1800))
    first, second = line((500, 600), (1500, 600)), line((500, 1400), (1500, 1400))
    parcels = [Polygon(box(WEST + 505, SOUTH + 605, WEST + 1495, SOUTH + 1395))]
    streets = [(way, 0.08) for way in (west, east, first, second)]

    stay = drop_steep_streets(streets, parcels, terrain, [])

    assert stay[0] == [west] and stay[1] == [east]
    assert sorted(len(parts) for parts in stay[2:]) == [0, 1]


def test_outside_road_goes_round_a_hill():
    def hill(x, y):
        return 60 * np.exp(-(((x - WEST - 1000) ** 2 + (y - SOUTH - 1000) ** 2) / 250**2))

    around = gpd.GeoDataFrame(
        {"highway": ["primary"] * 2},
        geometry=[line((-500, 1000), (0, 1000)), line((2000, 1000), (2500, 1000))],
        crs=CRS,
    )

    _, roads = GenPlanner(territory(), seed=1, elevation=hill, surrounding_roads=around).features2terr_zones2blocks()

    main = roads[roads["road_lvl"] == "regulated highway, arterial"]
    assert main["grade_max"].max() <= 0.065
    assert main.distance(Point(WEST, SOUTH + 1000)).min() < 1
    assert main.distance(Point(WEST + 2000, SOUTH + 1000)).min() < 1


@pytest.mark.parametrize(
    "values, message",
    [
        ({"max_grades": (0.06, 0.07)}, "max_grades"),
        ({"max_grades": (0.06, 0.07, 0)}, "max_grades"),
        ({"slope_limits": {TerritoryZoneKind.INDUSTRIAL: -1}}, "slope_limits"),
        ({"unbuildable_slope": 0}, "unbuildable_slope"),
    ],
)
def test_norms_reject_impossible_slopes(values, message):
    with pytest.raises(ValueError, match=message):
        PlanningNorms(**values)
