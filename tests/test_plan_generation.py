"""Properties of a generated plan: coverage, shares, parcel sizes, fixed points, relations, norms and surroundings."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from genplanner import (
    FORBIDDEN_NEIGHBORHOOD,
    FixPointsOutsideTerritoryError,
    FunctionalZone,
    GenPlanner,
    GenPlannerInitError,
    PlanningNorms,
    TerritoryZone,
    basic_func_zone,
    config,
)
from genplanner.tasks.outside_roads import continue_roads, cut_by_lines, find_entries, road_ranks
from genplanner.tasks.plan import fitting_ratios
from genplanner.utils import join_shapes
from genplanner.zones import TerritoryZoneKind

CRS = 32636
WEST, SOUTH = 350_000, 6_630_000
ZONES = {zone.name: zone for zone in basic_func_zone.zones_ratio}


def site(width=2500, height=2000):
    # a cut corner makes the outline irregular
    outline = [(0, 0), (width, 0), (width, height * 0.7), (width * 0.8, height), (0, height)]
    return gpd.GeoDataFrame(geometry=[Polygon([(WEST + x, SOUTH + y) for x, y in outline])], crs=CRS)


def points(*places):
    return gpd.GeoDataFrame(
        {"fixed_zone": [ZONES[name] for name, _, _ in places]},
        geometry=[Point(WEST + x, SOUTH + y) for _, x, y in places],
        crs=CRS,
    )


def share(zones):
    return zones.area.groupby(zones["territory_zone"].map(lambda zone: zone.name)).sum() / zones.area.sum()


def of_kind(zones, kind):
    return zones[[zone.kind == kind for zone in zones["territory_zone"]]]


def share_near(zones, kind, shape, distance):
    chosen = of_kind(zones, kind)
    return chosen.intersection(shape.buffer(distance)).area.sum() / chosen.area.sum()


@pytest.fixture(scope="module")
def plan():
    return GenPlanner(site(), seed=1).features2terr_zones2blocks()


def test_zones_and_roads_cover_the_site_without_overlaps(plan):
    zones, roads = plan
    road_area = shapely.union_all(shapely.buffer(roads.geometry.values, roads["roads_width"].values / 2 + 0.05))

    uncovered = site().union_all().difference(shapely.union_all([zones.union_all(), road_area]))

    assert uncovered.area < 10
    assert zones.area.sum() - zones.union_all().area < 10
    assert zones.is_valid.all()
    assert {"territory_zone", "func_zone", "geometry"} <= set(zones.columns)
    assert {"road_lvl", "roads_width", "geometry"} <= set(roads.columns)


def test_shares_follow_the_functional_zone(plan):
    zones, _ = plan
    target = {zone.name: ratio for zone, ratio in fitting_ratios(basic_func_zone.zones_ratio, 5e6).items()}

    assert (share(zones) - pd.Series(target)).abs().max() < 0.03


def test_parcels_have_the_size_of_their_zone(plan):
    zones, _ = plan
    smallest = zones["territory_zone"].map(lambda zone: zone.min_block_area)

    # roads take a strip along the parcels, so a small tolerance is needed
    assert zones.area[zones.area < 0.85 * smallest].sum() < 0.02 * zones.area.sum()
    assert of_kind(zones, "residential").area.median() < 0.4 * of_kind(zones, "industrial").area.median()


def test_streets_have_no_loose_ends(plan):
    _, roads = plan
    lines = roads.geometry.values
    ends = shapely.points([end for line in lines for end in (line.coords[0], line.coords[-1])])
    owner = np.repeat(np.arange(len(lines)), 2)
    end, line = shapely.STRtree(lines).query(ends, predicate="dwithin", distance=0.5)
    joined = np.zeros(len(ends), dtype=bool)
    joined[end[owner[end] != line]] = True

    on_border = shapely.distance(ends, site().union_all().boundary) < 0.5

    assert (joined | on_border).all()


def test_industry_keeps_the_sanitary_gap_to_housing(plan):
    zones, _ = plan

    assert share_near(zones, "residential", of_kind(zones, "industrial").union_all(), 290) < 0.05


def test_forbidden_zones_rarely_touch(plan):
    zones, _ = plan
    shapes = {kind: of_kind(zones, kind).union_all().buffer(12) for kind in TerritoryZoneKind}
    contact = {
        (a, b): shapes[a].intersection(shapes[b]).area for a in TerritoryZoneKind for b in TerritoryZoneKind if a < b
    }
    forbidden = sum(area for (a, b), area in contact.items() if (a, b) in FORBIDDEN_NEIGHBORHOOD)

    assert forbidden < 0.06 * sum(contact.values())


@pytest.mark.parametrize("seed", [1, 2, 97])
def test_every_fixed_point_holds_its_zone(seed):
    fixed = points(
        ("business", 400, 400),
        ("business", 1300, 1000),
        ("business", 2100, 500),
        ("industrial", 300, 1700),
        ("recreation", 1500, 300),
        ("residential", 1900, 1200),
    )

    zones, _ = GenPlanner(site(), seed=seed).features2terr_zones2blocks(terr_zones_fix_points=fixed)

    for zone, point in zip(fixed["fixed_zone"], fixed.geometry):
        assert zones[zones.contains(point)]["territory_zone"].tolist() == [zone]


def test_close_points_of_different_zones_both_hold():
    fixed = points(("industrial", 700, 700), ("recreation", 760, 700))

    zones, _ = GenPlanner(site(), seed=3).features2terr_zones2blocks(terr_zones_fix_points=fixed)

    for zone, point in zip(fixed["fixed_zone"], fixed.geometry):
        assert zones[zones["territory_zone"] == zone].distance(point).min() < 15


def test_point_outside_the_site_is_an_error():
    with pytest.raises(FixPointsOutsideTerritoryError):
        GenPlanner(site()).features2terr_zones2blocks(terr_zones_fix_points=points(("business", -500, 0)))


def test_number_of_threads_does_not_change_the_plan():
    plans = [GenPlanner(site(), seed=5, **kw).features2terr_zones2blocks() for kw in ({}, {"parallel": False})]

    assert plans[0][0].geometry.to_wkb().tolist() == plans[1][0].geometry.to_wkb().tolist()
    assert plans[0][0]["territory_zone"].tolist() == plans[1][0]["territory_zone"].tolist()


def test_outside_roads_continue_inside_by_their_rank():
    y = SOUTH + 900
    around = gpd.GeoDataFrame(
        {"highway": ["primary", "primary", "tertiary", "residential"]},
        geometry=[
            LineString([(WEST - 600, y), (WEST, y)]),
            LineString([(WEST + 2500, y + 150), (WEST + 3100, y + 150)]),
            LineString([(WEST + 1200, SOUTH - 600), (WEST + 1200, SOUTH)]),
            LineString([(WEST + 700, SOUTH - 600), (WEST + 700, SOUTH)]),
        ],
        crs=CRS,
    )

    _, roads = GenPlanner(site(), seed=1, surrounding_roads=around).features2terr_zones2blocks()
    levels = {
        level: roads[roads["road_lvl"] == f"regulated highway, {level}"].union_all()
        for level in ("arterial", "district")
    }

    assert levels["arterial"].distance(Point(WEST, y)) < 1
    assert levels["arterial"].distance(Point(WEST + 2500, y + 150)) < 1
    assert levels["district"].distance(Point(WEST + 1200, SOUTH)) < 1
    assert roads[roads["road_lvl"] == "regulated highway, arterial"]["roads_width"].eq(20).all()


def test_existing_road_inside_the_site_is_not_continued_twice():
    area = site().union_all()
    road = LineString([(WEST - 600, SOUTH + 900), (WEST, SOUTH + 900)])

    assert len(find_entries([(road, 0)], area)) == 1
    assert not find_entries([(road, 0)], area, LineString([(WEST, SOUTH + 905), (WEST + 2500, SOUTH + 905)]))


def test_continued_roads_end_at_the_first_road_inside_the_site():
    area = box(0, 0, 2000, 1000)
    west = LineString([(-500, 480), (0, 480)])
    east = LineString([(2000, 520), (2500, 520)])
    entries = find_entries([(west, 0), (east, 0)], area)
    streets = [LineString([(x, 0), (x, 1000)]) for x in (400, 1000, 1600)]

    (through,) = continue_roads(entries, area, [], built=streets[1])
    ends = continue_roads(entries, area, [], built=shapely.union_all(streets))

    assert through.length > 1990  # one road on the way is a usual crossing
    assert sorted(round(line.coords[-1][0]) for line in ends) == [400, 1600]


def test_arterial_road_does_not_cut_through_the_existing_streets():
    streets = [LineString([(WEST + x, SOUTH), (WEST + x, SOUTH + 2000)]) for x in (600, 1200, 1900)]
    streets += [LineString([(WEST, SOUTH + y), (WEST + 2500, SOUTH + y)]) for y in (500, 1500)]
    around = gpd.GeoDataFrame(
        {"highway": ["primary", "primary"]},
        geometry=[
            LineString([(WEST - 600, SOUTH + 900), (WEST, SOUTH + 900)]),
            LineString([(WEST + 2500, SOUTH + 1000), (WEST + 3100, SOUTH + 1000)]),
        ],
        crs=CRS,
    )

    planner = GenPlanner(
        site(), roads_gdf=gpd.GeoDataFrame(geometry=streets, crs=CRS), seed=1, surrounding_roads=around
    )
    _, roads = planner.features2terr_zones2blocks()
    arterial = roads[roads["road_lvl"] == "regulated highway, arterial"]

    assert arterial.distance(Point(WEST, SOUTH + 900)).min() < 1
    assert arterial.distance(Point(WEST + 2500, SOUTH + 1000)).min() < 1
    inner = arterial.intersection(box(WEST + 610, SOUTH, WEST + 1890, SOUTH + 2000))
    assert inner.length.sum() == 0


def test_road_rank_comes_from_class_then_level_then_width():
    lines = [LineString([(0, 0), (1, 0)])] * 6
    roads = gpd.GeoDataFrame(
        {
            "highway": ["secondary", ["tertiary", "residential"], "residential", None, None, None],
            "road_lvl": [None, None, None, "high speed highway", None, None],
            "roads_width": [5, 5, 30, 5, 12, 5],
        },
        geometry=lines,
        crs=CRS,
    )

    ranks = road_ranks(roads, config.roads_width_def)

    assert ranks.fillna(-1).tolist() == [0, 1, -1, 0, 1, -1]


def test_new_housing_keeps_the_gap_to_surrounding_industry():
    plant = box(WEST - 800, SOUTH, WEST, SOUTH + 2000)
    around = gpd.GeoDataFrame({"territory_zone": [ZONES["industrial"]]}, geometry=[plant], crs=CRS)

    zones, _ = GenPlanner(site(), seed=2, surrounding_zones=around).features2terr_zones2blocks()

    assert share_near(zones, "residential", plant, 290) < 0.02
    assert zones.union_all().intersection(plant).area < 1


def test_surrounding_zones_need_territory_zone_objects():
    around = gpd.GeoDataFrame({"territory_zone": ["industrial"]}, geometry=[box(0, 0, 1, 1)], crs=CRS)
    with pytest.raises(GenPlannerInitError, match="TerritoryZone"):
        GenPlanner(site(), surrounding_zones=around)
    with pytest.raises(GenPlannerInitError, match="territory_zone"):
        GenPlanner(site(), surrounding_zones=around.drop(columns="territory_zone"))


def test_existing_zone_reduces_the_share_of_new_ones():
    plant = box(WEST, SOUTH, WEST + 800, SOUTH + 1000)
    existing = gpd.GeoDataFrame({"territory_zone": [ZONES["industrial"]]}, geometry=[plant], crs=CRS)

    zones, _ = GenPlanner(site(), seed=1, existing_terr_zones=existing).features2terr_zones2blocks()

    assert abs(share(zones)["industrial"] - 0.17) < 0.03
    assert of_kind(zones, "industrial").intersection(plant).area.sum() > 0.98 * plant.area


@pytest.mark.parametrize(
    "geometry, zones_count",
    [(box(0, 0, 60, 50), 1), (Polygon([(0, 0), (1000, 1000), (1000, 0), (0, 1000)]), 2)],
    ids=["smaller than a parcel", "self-intersecting outline"],
)
def test_small_and_invalid_sites_give_a_plan(geometry, zones_count):
    territory = gpd.GeoDataFrame(geometry=[shapely.affinity.translate(geometry, WEST, SOUTH)], crs=CRS)

    zones, roads = GenPlanner(territory, seed=1).features2terr_zones2blocks()

    assert len(zones) >= zones_count
    assert roads.crs == territory.crs


def test_zones_that_cannot_fill_a_parcel_are_left_out():
    house = TerritoryZone(kind="residential", name="house", min_block_area=20_000)
    plant = TerritoryZone(kind="industrial", name="plant", min_block_area=200_000)

    assert fitting_ratios({house: 0.8, plant: 0.2}, 300_000) == {house: 1.0}
    assert fitting_ratios({house: 0.8, plant: 0.2}, 300_000, held=[plant]) == {house: 0.8, plant: 0.2}
    assert fitting_ratios({house: 0.8, plant: 0.2}, 5_000) == {house: 1.0}


def test_joining_cells_gives_one_valid_shape():
    # a mitred buffer of these cells of a real plan was invalid
    first = [(464.938, 48.66), (464.351, 49.561), (463.877, 151.773), (464.818, 153.199), (464.755, 238.589)]
    first += [(487.585, 238.463), (488.539, 239.221), (500.829, 239.276), (656.65, 240), (632.545, 119.187)]
    first += [(633.458, 118.111), (632.62, 0.277), (467.738, -0.034), (465.473, -0.038)]
    second = [(633.458, 118.111), (632.545, 119.187), (656.65, 240), (800.16, 240.608), (801.65, 24.5)]
    second += [(634.896, 0.281), (632.62, 0.277)]
    cells = [Polygon([(351_083 + x, 6_630_480 + y) for x, y in cell]) for cell in (first, second)]

    joined = join_shapes(cells)

    assert joined.geom_type == "Polygon" and joined.is_valid
    assert joined.area == pytest.approx(sum(cell.area for cell in cells), rel=1e-4)


def test_lines_that_almost_coincide_leave_no_scraps():
    lines = [LineString([(-1, 50), (101, 50)]), LineString([(-1, 50.001), (101, 50.001)])]

    parts = cut_by_lines(box(0, 0, 100, 100), lines, 1000)

    assert len(parts) == 2
    assert sum(part.area for part in parts) == pytest.approx(10_000, abs=2)


def test_fixed_points_of_a_filled_zone_are_ignored_with_a_warning():
    messages = []
    sink = config.logger.add(messages.append, level="WARNING", format="{message}")
    existing = gpd.GeoDataFrame(
        {"territory_zone": [ZONES["special"]]}, geometry=[box(WEST, SOUTH, WEST + 800, SOUTH + 800)], crs=CRS
    )
    try:
        GenPlanner(site(), existing_terr_zones=existing, seed=1).features2terr_zones(
            terr_zones_fix_points=points(("special", 1900, 1200))
        )
    finally:
        config.logger.remove(sink)

    assert [message.strip() for message in messages] == [
        "Fixed points of special are ignored: existing zones already fill its share"
    ]


def test_one_zone_divides_the_whole_site():
    only_housing = FunctionalZone({ZONES["residential"]: 1}, "housing")

    zones, _ = GenPlanner(site(1000, 800), seed=1).features2terr_zones2blocks(funczone=only_housing)

    assert len(zones) > 10
    assert set(zones["territory_zone"]) == {ZONES["residential"]}


@pytest.mark.parametrize(
    "values, message",
    [
        ({"park_access": 0}, "park_access"),
        ({"district_area": 1}, "district_area"),
        ({"junction_spacing": (1, 2)}, "junction_spacing"),
        ({"curve_radii": (1, -2, 3)}, "curve_radii"),
        ({"sanitary_gaps": {"industrial": -1}}, "sanitary_gaps"),
    ],
)
def test_norms_reject_impossible_values(values, message):
    with pytest.raises(ValueError, match=message):
        PlanningNorms(**values)


def test_norms_change_the_plan():
    wide = PlanningNorms(sanitary_gaps={TerritoryZoneKind.INDUSTRIAL: 500})

    zones, _ = GenPlanner(site(), seed=1, norms=wide).features2terr_zones2blocks()

    assert share_near(zones, "residential", of_kind(zones, "industrial").union_all(), 480) < 0.08


def test_optimizer_logs_are_written_for_every_division_without_changing_the_plan(tmp_path):
    territory = site(1200, 1000)
    quiet = GenPlanner(territory, seed=3).features2terr_zones2blocks()[0]
    logged = GenPlanner(
        territory, seed=3, rust_write_logs=True, run_name=str(tmp_path / "run"), parallel_max_workers=4
    ).features2terr_zones2blocks()[0]

    logs = [path for path in (tmp_path / "run").rglob("*") if path.is_file()]
    assert len(logs) > 1 and all(path.stat().st_size > 0 for path in logs)
    assert quiet.geometry.to_wkb().tolist() == logged.geometry.to_wkb().tolist()


def test_planner_rejects_wrong_norms_and_a_territory_without_polygons():
    with pytest.raises(ValueError, match="PlanningNorms"):
        GenPlanner(site(), norms={"park_access": 300})
    with pytest.raises(GenPlannerInitError, match="No valid geometries"):
        GenPlanner(gpd.GeoDataFrame(geometry=[Point(WEST, SOUTH)], crs=CRS))
