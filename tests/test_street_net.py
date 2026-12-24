"""Streets of one level after they are straightened, joined and rounded."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from genplanner import GenPlanner
from genplanner.tasks.street_net import smooth_streets
from genplanner.tasks.terrain import Terrain

LOWER, UPPER = box(0, 0, 400, 200), box(0, 200, 400, 400)


def split(parent, line):
    return sorted(
        (part for part in shapely.get_parts(shapely.polygonize([shapely.node(parent.exterior.union(line))]))),
        key=lambda part: part.centroid.x,
    )


def smooth(parents, streets, spacing=60, **kwargs):
    """Streets are given by the parent that they divide."""
    pieces = [split(parent, street) for parent, street in zip(parents, streets)]
    return smooth_streets(
        parents,
        [part for parts in pieces for part in parts],
        [i for i, parts in enumerate(pieces) for _ in parts],
        [(street, i) for i, street in enumerate(streets)],
        spacing,
        40,
        **kwargs,
    )


def turns(line):
    way = np.diff(shapely.get_coordinates(line), axis=0)
    angle = np.degrees(np.unwrap(np.arctan2(way[:, 1], way[:, 0])))
    return np.abs(np.diff(angle))


def test_close_junctions_become_one_crossing():
    streets = [LineString([(180, 0), (180, 200)]), LineString([(220, 200), (220, 400)])]

    pieces, owner, lines = smooth([LOWER, UPPER], streets)

    first, second = (line for line, _ in lines)
    crossing = first.intersection(second)
    assert crossing.geom_type == "Point"
    assert 180 < crossing.x < 220 and crossing.y == pytest.approx(200)
    assert owner == [0, 0, 1, 1]
    assert sum(part.area for part in pieces) == pytest.approx(160_000)
    assert shapely.union_all(pieces).area == pytest.approx(160_000)


def test_distant_junctions_stay_apart():
    streets = [LineString([(80, 0), (80, 200)]), LineString([(320, 200), (320, 400)])]

    _, _, lines = smooth([LOWER, UPPER], streets)

    assert lines[0][0].distance(lines[1][0]) > 200


def test_a_broken_border_between_large_parts_becomes_straight():
    street = LineString([(0, 230), (130, 170), (270, 230), (400, 170)])

    _, _, [(line, _)] = smooth([box(0, 0, 400, 400)], [street], square=True)

    assert line.length < 1.01 * Point(line.coords[0]).distance(Point(line.coords[-1]))


def test_a_corner_becomes_a_right_angle_with_an_arc():
    street = LineString([(0, 230), (190, 210), (230, 0)])

    _, _, [(line, _)] = smooth([box(0, 0, 400, 400)], [street], square=True)

    way = np.diff(shapely.get_coordinates(line), axis=0)
    assert abs(way[0] @ way[-1]) / np.hypot(*way[0]) / np.hypot(*way[-1]) < 0.12
    assert turns(line).max() < 20


def test_streets_keep_off_fixed_points_and_leave_them_in_their_parts():
    street = LineString([(0, 230), (130, 170), (270, 230), (400, 170)])
    points = shapely.multipoints([[130, 190], [270, 205]])
    parent = box(0, 0, 400, 400)
    before = split(parent, street)

    after, _, lines = smooth([parent], [street], fixed_points=points, clearance=8, square=True)

    assert lines[0][0].distance(points) >= 8
    for point in points.geoms:
        assert [part.contains(point) for part in after] == [part.contains(point) for part in before]


def test_parts_do_not_fall_below_the_smallest_area():
    street = LineString([(100, 0), (160, 200), (100, 400)])
    parent = box(0, 0, 400, 400)
    areas = [part.area for part in split(parent, street)]

    pieces, _, _ = smooth([parent], [street], smallest=areas)

    assert all(part.area >= 0.97 * area for part, area in zip(pieces, areas))


def test_large_parts_keep_their_areas_when_a_street_becomes_straight():
    # otherwise the shares of the zones move away from the requested ones
    street = LineString([(0, 200), (100, 290), (300, 290), (400, 200)])
    parent = box(0, 0, 400, 400)
    areas = [part.area for part in split(parent, street)]

    pieces, _, [(line, _)] = smooth([parent], [street], smallest=[1000, 1000], square=True)

    assert line.length < 1.01 * Point(line.coords[0]).distance(Point(line.coords[-1]))
    assert [part.area for part in pieces] == pytest.approx(areas, rel=0.1)


def test_streets_do_not_get_steeper():
    # a street round a hill would cross it if it were straightened
    street = LineString([(0, 200), (100, 290), (300, 290), (400, 200)])
    parent = box(0, 0, 400, 400)

    def hill(x, y):
        return 40 * np.exp(-((np.asarray(x) - 200) ** 2 + (np.asarray(y) - 180) ** 2) / 60**2)

    terrain = Terrain.read(parent, 32636, elevation=hill)
    _, _, lines = smooth([parent], [street], terrain=terrain, max_grade=0.08)

    assert terrain.steep_length([line for line, _ in lines], 0.08) <= terrain.steep_length([street], 0.08) + 15


def test_a_parent_with_a_hole_keeps_its_streets():
    parent = Polygon(box(0, 0, 400, 400).exterior, [box(50, 50, 100, 100).exterior])
    parts = [parent.intersection(box(0, 0, 200, 400)), parent.intersection(box(200, 0, 400, 400))]
    street = LineString([(200, 0), (200, 400)])

    assert smooth_streets([parent], parts, [0, 0], [(street, 0)], 60, 40) == (parts, [0, 0], [(street, 0)])


def test_nothing_to_smooth():
    assert smooth_streets([LOWER], [LOWER], [0], [], 60, 40) == ([LOWER], [0], [])


def test_streets_of_a_plan_have_no_sharp_bends():
    territory = gpd.GeoDataFrame(geometry=[box(350_000, 6_630_000, 352_000, 6_632_000)], crs=32636)
    _, roads = GenPlanner(territory, seed=1).features2terr_zones2blocks()

    bends = sum((turns(line.simplify(0.5)) > 45).sum() for line in roads.geometry if line.length > 30)

    assert bends / (roads.length.sum() / 1000) < 0.2
