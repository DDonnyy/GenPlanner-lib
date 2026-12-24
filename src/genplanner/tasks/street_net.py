"""Streets of one level made straight, continuous and smooth before the next level is built between them."""

from collections import defaultdict

import numpy as np
import shapely
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from genplanner.tasks.terrain import Terrain

ON_BORDER = 0.6  # m between the end of a street and the border that it reaches
CORNER = 20  # degrees; a border that turns more has a corner
SHARP_TURN = 35  # degrees; a sharper turn becomes an arc between straight streets
CURVE_STEP = 12  # m between points of a curve
CLIMB_STEP = 40  # m between heights along a street
STRAIGHT = 2.0  # weight of a street that goes straight on; a right angle inside a parent has 0.3 to 0.8
ACROSS = 1.2  # weight of a right angle to the border
# how much the streets of a parent may change: STEADY keeps the areas more strictly and every junction
FULL, STEADY, CAREFUL, UNCHANGED = 3, 2, 1, 0


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.hypot(*vectors.T), 1e-6)[:, None]


def _along(ring, distance) -> np.ndarray:
    return shapely.get_coordinates(shapely.line_interpolate_point(ring, np.asarray(distance) % ring.length))


def _corners(ring) -> tuple[np.ndarray, np.ndarray]:
    """Corners of a ring and their distances along it; points of a smooth curve are not corners."""
    xy = shapely.get_coordinates(ring)[:-1]
    at = shapely.line_locate_point(ring, shapely.points(xy))
    before, after = xy - _along(ring, at - 6), _along(ring, at + 6) - xy
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    turn = np.degrees(np.abs(np.arctan2(cross, (before * after).sum(axis=1))))
    return xy[turn > CORNER], at[turn > CORNER]


def _turns_both_ways(xy: np.ndarray) -> bool:
    """Whether a line turns left and right at least twice, like a flight of steps."""
    way = np.diff(xy, axis=0)
    turns = way[:-1, 0] * way[1:, 1] - way[:-1, 1] * way[1:, 0]
    return bool((turns[1:] * turns[:-1] < 0).sum() > 1)


def _cut_at_ends(lines: list[LineString]) -> list[LineString]:
    """Lines cut where other lines end on them."""
    ends = shapely.points(np.array([end for line in lines for end in (line.coords[0], line.coords[-1])]))
    result = []
    for line in lines:
        at = shapely.line_locate_point(line, ends[shapely.distance(ends, line) < ON_BORDER])
        at = np.unique(at[(at > 1) & (at < line.length - 1)].round(1))
        at = at[np.diff(at, prepend=-9) > 1]
        places = [0, *at, line.length]
        result += [substring(line, a, b) for a, b in zip(places, places[1:])] if len(at) else [line]
    return result


def _ring_with(ring, nodes: list[tuple[float, tuple]]) -> LineString:
    """The ring with the nodes, given by the distance along it and the coordinates, among its vertices."""
    xy = shapely.get_coordinates(ring)[:-1]
    at = shapely.line_locate_point(ring, shapely.points(xy))
    at[0] = 0
    every = sorted([(s, tuple(p)) for s, p in zip(at, xy)] + nodes)
    points = [every[0][1]]
    for _, point in every[1:]:
        if point != points[-1]:
            points.append(point)
    return LineString([*points, points[0]] if points[-1] != points[0] else points)


def _faces(ring: LineString, lines: list[LineString]) -> list[Polygon]:
    every = shapely.multilinestrings([ring, *lines])
    try:
        network = shapely.node(every)
    except shapely.GEOSException:  # lines that almost coincide; the grid always works but moves the points a little
        network = shapely.union_all(every, grid_size=1e-3)
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(network)))
    return [face for face in faces if face.area > 1]


def _match(faces: list[Polygon], parts: list[Polygon]) -> list[Polygon] | None:
    """Faces in the order of the parts that they come from, or None if they do not correspond."""
    if len(faces) != len(parts):
        return None
    old = np.array(parts, dtype=object)
    inside = shapely.intersects(old[None], shapely.point_on_surface(np.array(faces, dtype=object))[:, None])
    if (inside.sum(axis=0) == 1).all() and (inside.sum(axis=1) == 1).all():
        return [faces[k] for k in inside.argmax(axis=0)]
    common = np.array([shapely.area(shapely.intersection(old, face)) for face in faces])
    best = common.argmax(axis=1)
    if len(set(best.tolist())) != len(faces):
        return None
    return [faces[k] for k in np.argsort(best)]


class _Net:
    """Junctions and streets between them. A junction on the border of a parent can only slide along it."""

    def __init__(self, rings, corners, pieces, lines, side, spacing, freedom, square):
        self.rings, self.corners, self.pieces = rings, corners, pieces
        self.side, self.spacing, self.freedom, self.square = side, spacing, freedom, square
        self.xy, self.parent, self.on_border, self.at = [], [], [], []
        self.size = []  # side of the smallest part next to each junction, m
        edges = []
        for i, group in lines.items():
            edges += self._add_streets(i, group)
        self.xy = np.array(self.xy, dtype=float).reshape(-1, 2)
        self.parent, self.on_border = np.array(self.parent, dtype=int), np.array(self.on_border, dtype=bool)
        self.at = np.array(self.at, dtype=float)
        self.size = np.array(self.size, dtype=float)
        self.edges = self._join_close(edges)
        self.used = np.unique(np.array(self.edges, dtype=int).ravel())
        self.border_nodes = defaultdict(list)
        for k in self.used.tolist():
            if self.on_border[k]:
                self.border_nodes[self.parent[k]].append(k)
        self.fixed = np.zeros(len(self.xy), dtype=bool)
        self.low, self.high = np.zeros(len(self.xy)), np.zeros(len(self.xy))
        self.twin: dict[int, int] = {}
        self._meet_across_borders()
        self.leader = {b: a for a, b in self.twin.items() if (self.fixed[a], -a) > (self.fixed[b], -b)}
        self._place_twins()
        self.arms = defaultdict(list)
        for a, b in self.edges:
            self.arms[a].append(b)
            self.arms[b].append(a)
        self.through: dict[int, list[tuple[int, int]]] = {}

    def _node(self, xy, i, size, on_border=False, at=0.0) -> int:
        self.xy.append(xy)
        self.size.append(size)
        self.parent.append(i)
        self.on_border.append(on_border)
        self.at.append(at)
        return len(self.xy) - 1

    def _add_streets(self, i, lines) -> list[tuple[int, int]]:
        """Nodes and edges of the streets inside one parent; a street keeps only its real corners."""
        lines = _cut_at_ends(lines)
        ring = self.rings[i]
        parts = np.array(self.pieces[i], dtype=object)
        middles = shapely.line_interpolate_point(np.array(lines, dtype=object), 0.5, normalized=True)
        beside = shapely.distance(middles[:, None], parts[None]) < 0.5
        sizes = np.sqrt(np.where(beside, shapely.area(parts), np.inf).min(axis=1))
        sizes[~np.isfinite(sizes)] = self.side
        ends = np.array([end for line in lines for end in (line.coords[0], line.coords[-1])])
        close = cKDTree(ends).query_ball_point(ends, 1.0)
        number = np.full(len(ends), -1)
        edges = []
        for k, group in enumerate(close):
            if number[k] >= 0:
                continue
            group = [j for j in group if number[j] < 0]
            xy = ends[group].mean(axis=0)
            on_border = ring.distance(Point(xy)) < ON_BORDER
            at = ring.project(Point(xy)) if on_border else 0.0
            number[group] = self._node(
                _along(ring, [at])[0] if on_border else xy, i, min(sizes[j // 2] for j in group), on_border, at
            )
        for k, line in enumerate(lines):
            a, b = int(number[2 * k]), int(number[2 * k + 1])
            tolerance = 0.06 if self.freedom[i] == CAREFUL else 0.2
            inner = shapely.get_coordinates(shapely.simplify(line, tolerance * sizes[k]))[1:-1]
            if tolerance == 0.2 and (
                self._crosses(a, b) or _turns_both_ways(np.vstack([ends[2 * k], inner, ends[2 * k + 1]]))
            ):
                inner = shapely.get_coordinates(shapely.simplify(line, 0.4 * sizes[k]))[1:-1]
            if a == b and len(inner) < 2:
                xy = shapely.get_coordinates(line)
                inner = xy[[len(xy) // 3, 2 * len(xy) // 3]]
            chain = [a, *(self._node(xy, i, sizes[k]) for xy in inner), b]
            edges += list(zip(chain, chain[1:]))
        return edges

    def _crosses(self, a, b) -> bool:
        """Whether a street joins opposite borders of its parent, so that it can be one straight line."""
        if not (self.on_border[a] and self.on_border[b]) or a == b:
            return False
        way = _unit((self.xy[b] - self.xy[a])[None])[0]
        for k in (a, b):
            ends = _along(self.rings[self.parent[k]], [self.at[k] - 15, self.at[k] + 15])
            if abs(_unit(ends[1:] - ends[:1])[0] @ way) > 0.6:
                return False
        return True

    def _join_close(self, edges) -> list[tuple[int, int]]:
        """Junctions inside a parent that a short street joins become one crossing."""
        root = list(range(len(self.xy)))

        def find(k):
            while root[k] != k:
                k = root[k]
            return k

        degree = np.bincount(np.array(edges, dtype=int).ravel(), minlength=len(self.xy))
        closest = min(self.spacing, 0.3 * self.side)
        for a, b in sorted(edges, key=lambda edge: (np.hypot(*(self.xy[edge[0]] - self.xy[edge[1]])), edge)):
            if self.freedom[self.parent[a]] != FULL or degree[a] < 3 or degree[b] < 3:
                continue
            a, b = find(a), find(b)
            if a == b or self.on_border[a] or self.on_border[b]:
                continue
            if np.hypot(*(self.xy[a] - self.xy[b])) < closest:
                self.xy[a] = (self.xy[a] + self.xy[b]) / 2
                root[b] = a
        return sorted({(min(p), max(p)) for p in ((find(a), find(b)) for a, b in edges) if p[0] != p[1]})

    def _meet_across_borders(self):
        """Streets that reach a border from its two sides close to each other get a common crossing."""
        reaches = np.minimum(np.maximum(self.spacing, 0.3 * self.size), 0.45 * self.size)
        nodes = [k for k in self.used.tolist() if self.on_border[k]]
        corners = np.vstack([xy for xy, _ in self.corners])
        corner_parent = np.repeat(np.arange(len(self.rings)), [len(xy) for xy, _ in self.corners])
        tree = cKDTree(corners) if len(corners) else None
        for k in nodes:
            i = self.parent[k]
            if self.freedom[i] == UNCHANGED:
                self.fixed[k] = True
                continue
            ring, (own, own_at) = self.rings[i], self.corners[i]
            reach, gap = reaches[k], min(0.35 * self.size[k], 60)
            self.low[k], self.high[k] = -reach, reach
            away = (own_at - self.at[k] + ring.length / 2) % ring.length - ring.length / 2
            if (away <= 0).any():
                self.low[k] = max(self.low[k], min(away[away <= 0].max() + gap, 0))
            if (away >= 0).any():
                self.high[k] = min(self.high[k], max(away[away >= 0].min() - gap, 0))
            if tree is None:
                continue
            # a junction of upper streets on the other side of the border
            near = tree.query_ball_point(self.xy[k], reach)
            for c in sorted(near, key=lambda c, k=k: (np.hypot(*(corners[c] - self.xy[k])), c)):
                point = Point(corners[c])
                if corner_parent[c] == i or ring.distance(point) > 0.3:
                    continue
                if len(own) and np.hypot(*(own - corners[c]).T).min() < 1:
                    continue
                at = ring.project(point)
                moved = (at - self.at[k] + ring.length / 2) % ring.length - ring.length / 2
                if self.low[k] - 1 <= moved <= self.high[k] + 1:
                    self.at[k], self.fixed[k] = at, True
                    self.xy[k] = _along(ring, [at])[0]
                    break
        if len(nodes) < 2:
            return
        nodes = np.array(nodes)
        pairs = nodes[cKDTree(self.xy[nodes]).query_pairs(reaches[nodes].max(), output_type="ndarray")].tolist()
        for a, b in sorted(pairs, key=lambda pair: (np.hypot(*(self.xy[pair[0]] - self.xy[pair[1]])), pair)):
            if self.parent[a] == self.parent[b] or a in self.twin or b in self.twin or self.fixed[a] and self.fixed[b]:
                continue
            if np.hypot(*(self.xy[a] - self.xy[b])) > min(reaches[a], reaches[b]):
                continue
            ring_a, ring_b = self.rings[self.parent[a]], self.rings[self.parent[b]]
            if ring_b.distance(Point(self.xy[a])) > 0.3 or ring_a.distance(Point(self.xy[b])) > 0.3:
                continue
            if ring_a.distance(Point((self.xy[a] + self.xy[b]) / 2)) > 2:
                continue
            self.twin[a], self.twin[b] = b, a

    def _place_twins(self):
        for b, a in self.leader.items():
            if not self.fixed[a]:
                ring = self.rings[self.parent[a]]
                self.at[a] = ring.project(Point((self.xy[a] + self.xy[b]) / 2))
                self.xy[a] = _along(ring, [self.at[a]])[0]
            self.xy[b] = self.xy[a]

    # ---------------------------------------------------------------- best places of the junctions

    def _tangents(self) -> np.ndarray:
        """Direction of the border at each junction on it."""
        result = np.zeros((len(self.xy), 2))
        for k in self.used:
            if self.on_border[k] and k not in self.leader:
                ends = _along(self.rings[self.parent[k]], [self.at[k] - 15, self.at[k] + 15])
                result[k] = _unit(ends[1:] - ends[:1])[0]
        for b, a in self.leader.items():
            result[b] = result[a]
        return result

    def _rules(self):
        """Streets that go on through a junction, and streets that meet at a right angle, with weights."""
        straight, right, across = [], [], []
        for k in self.used.tolist():
            if k in self.leader:
                continue
            arms = list(self.arms[k])
            if self.on_border[k]:
                arms += self.arms[self.twin[k]] if k in self.twin else []
                across += [(k, b, ACROSS) for b in arms]
                if k in self.twin and len(arms) == 2:
                    straight.append((k, *arms, STRAIGHT))
                    self.through[k] = [tuple(arms)]
                continue
            ways = _unit(self.xy[arms] - self.xy[k])
            if len(arms) == 2:
                # a real corner becomes a right angle, a slight turn vanishes
                if self.square and ways[0] @ ways[1] > -0.7:
                    right.append((k, *arms, 0.8))
                else:
                    straight.append((k, *arms, 0.5))
                self.through[k] = [tuple(arms)]
            elif len(arms) == 3:
                i, j = min(((0, 1), (0, 2), (1, 2)), key=lambda pair, ways=ways: ways[pair[0]] @ ways[pair[1]])
                a, b, c = arms[i], arms[j], arms[3 - i - j]
                straight.append((k, a, b, STRAIGHT))
                right += [(k, c, a, 0.4), (k, c, b, 0.4)]
                self.through[k] = [(a, b)]
            elif len(arms) == 4:
                a, b, c, d = (arms[i] for i in np.argsort(np.arctan2(ways[:, 1], ways[:, 0])))
                straight += [(k, a, c, STRAIGHT), (k, b, d, STRAIGHT)]
                right.append((k, a, b, 0.3))
                self.through[k] = [(a, c), (b, d)]
        return straight, right, across

    def _cells(self, least: dict[int, list[float]]):
        """Outlines of the parts as numbers of points, points that never move, areas to keep and their weights."""
        number = {tuple(self.xy[k]): k for k in self.used.tolist() if k not in self.leader}
        still, outline, following, cell, area, weight = [], [], [], [], [], []
        by_parent = defaultdict(list)
        for a, b in self.edges:
            by_parent[self.parent[a]].append(LineString([self.xy[a], self.xy[b]]))
        for i, streets in by_parent.items():
            if self.freedom[i] == UNCHANGED:
                continue
            ring = _ring_with(self.rings[i], self._border_nodes(i))
            faces = _match(_faces(ring, streets), self.pieces[i])
            if faces is None:
                continue
            for face, part, smallest in zip(faces, self.pieces[i], least[i]):
                for hole in shapely.get_rings(shapely.orient_polygons(face)):
                    points = []
                    for xy in map(tuple, shapely.get_coordinates(hole)[:-1]):
                        if xy not in number:
                            number[xy] = len(self.xy) + len(still)
                            still.append(xy)
                        points.append(number[xy])
                    outline += points
                    following += points[1:] + points[:1]
                    cell += [len(area)] * len(points)
                area.append(part.area)
                # a large part can give way to a straight street, a part near its smallest area cannot
                keep = 1.0 if smallest == 0 else 3.0 if part.area < 1.6 * smallest else 0.5
                weight.append(keep if self.freedom[i] == FULL else 4 * keep)
        outline = np.array([outline, following, cell], dtype=int)
        return np.array(still).reshape(-1, 2), outline, np.array(area), np.array(weight)

    def _border_nodes(self, i) -> list[tuple[float, tuple]]:
        ring = self.rings[i]
        return [(ring.project(Point(self.xy[k])), tuple(self.xy[k])) for k in self.border_nodes[i]]

    def settle(self, points, clearance, terrain, max_grade, least):
        """Move the junctions so that streets go straight on, meet at right angles and keep the areas of the parts."""
        straight, right, across = self._rules()
        variable = np.full((len(self.xy), 2), -1)
        count = 0
        for k in self.used.tolist():
            if k in self.leader or self.fixed[k] or self.freedom[self.parent[k]] == UNCHANGED:
                continue
            width = 1 if self.on_border[k] else 2
            variable[k, :width] = np.arange(count, count + width)
            count += width
        tangent = self._tangents()
        if count == 0:
            return
        for b, a in self.leader.items():
            variable[b] = variable[a]
        side, start = self.side, self.xy.copy()  # the variables are moves in units of the side
        inner = self.used[variable[self.used, 1] >= 0]
        sliding = self.used[(variable[self.used, 0] >= 0) & (variable[self.used, 1] < 0)]
        edges = np.array(self.edges)
        still, outline, area, area_weight = self._cells(least)

        def table(rules, width):
            return np.array([rule[:width] for rule in rules], dtype=int).reshape(-1, width), np.array(
                [rule[width] for rule in rules], dtype=float
            )

        (on, on_w), (turn, turn_w), (cross, cross_w) = table(straight, 3), table(right, 3), table(across, 2)
        beside, held, held_side = self._points_beside(points, clearance)
        around = shapely.multipoints(self.xy[self.used])
        climbs = terrain is not None and terrain.heights is not None and terrain.steepest(around) > max_grade
        steps = max(2, int(np.ceil(side / CLIMB_STEP))) if climbs else 0

        limit = np.ones(count)  # moves that cost as much as a right angle missed
        for k in np.concatenate([inner, sliding]):
            limit[variable[k][variable[k] >= 0]] = 0.6 * self.size[k] / side

        def place(x):
            xy = start.copy()
            xy[inner] += side * x[variable[inner]]
            xy[sliding] += side * x[variable[sliding, 0]][:, None] * tangent[sliding]
            return xy

        def residuals(x):
            xy = place(x)

            def way(rows, column):
                return _unit(xy[rows[:, column]] - xy[rows[:, 0]])

            along = xy[edges[:, 1]] - xy[edges[:, 0]]
            length = np.hypot(*along.T)
            result = [
                ((way(on, 1) + way(on, 2)) * on_w[:, None]).ravel(),
                (way(turn, 1) * way(turn, 2)).sum(axis=1) * turn_w,
                (way(cross, 1) * tangent[cross[:, 0]]).sum(axis=1) * cross_w,
                1.5 * np.maximum(0, 1 - length / (0.4 * side)),
            ]
            if len(area):
                every = np.vstack([xy, still])
                a, b = every[outline[0]], every[outline[1]]
                found = (
                    np.bincount(
                        outline[2],
                        (a[:, 0] - xy[0, 0]) * (b[:, 1] - xy[0, 1]) - (b[:, 0] - xy[0, 0]) * (a[:, 1] - xy[0, 1]),
                        len(area),
                    )
                    / 2
                )
                result.append(area_weight * (np.abs(found) / area - 1))
            if len(beside):
                a, b = xy[edges[beside, 0]], xy[edges[beside, 1]]
                u, v = b - a, held - a
                reach = (u * v).sum(axis=1) / np.maximum((u * u).sum(axis=1), 1e-6)
                away = held_side * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.maximum(length[beside], 1e-6)
                result.append(np.where((reach > -0.1) & (reach < 1.1), np.maximum(0, clearance + 5 - away) / 8, 0))
            if climbs:
                t = np.linspace(0, 1, steps + 1)
                on_street = xy[edges[:, 0]][:, None] + along[:, None] * t[None, :, None]
                heights = terrain.heights_at(on_street.reshape(-1, 2)).reshape(-1, steps + 1)
                missing = np.maximum(0, np.abs(np.diff(heights, axis=1)) / max_grade - length[:, None] / steps)
                result.append(missing.sum(axis=1) / (0.15 * side))
            result.append(x / limit)
            return np.concatenate(result)

        groups = [np.repeat(on, 2, axis=0), turn, cross, edges]
        rows, columns, row = [], [], 0
        for group in groups:
            rows.append(np.repeat(np.arange(len(group)) + row, group.shape[1]))
            columns.append(group.ravel())
            row += len(group)
        if len(area):
            rows.append(outline[2] + row)
            columns.append(outline[0])
            row += len(area)
        for group in ([edges[beside]] if len(beside) else []) + ([edges] if climbs else []):
            rows.append(np.repeat(np.arange(len(group)) + row, 2))
            columns.append(group.ravel())
            row += len(group)
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        moving = columns < len(self.xy)
        rows, columns = np.repeat(rows[moving], 2), variable[columns[moving]].ravel()
        rows, columns = rows[columns >= 0], columns[columns >= 0]
        rows, columns = np.append(rows, np.arange(count) + row), np.append(columns, np.arange(count))
        pattern = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(row + count, count)).tocsr()

        high = np.zeros(count)
        for k in inner:
            high[variable[k]] = (0.1 if self.freedom[self.parent[k]] == CAREFUL else 0.35) * self.size[k] / side
        low = -high
        for k in sliding:
            if k in self.leader:
                continue
            low[variable[k, 0]], high[variable[k, 0]] = (self.low[k] - 1e-3) / side, (self.high[k] + 1e-3) / side
        solution = least_squares(
            residuals,
            np.zeros(count),
            jac_sparsity=pattern if count > 3 else None,
            bounds=(low, high),
            max_nfev=25,
            loss="soft_l1",
            f_scale=0.3,
        )
        self.xy = place(solution.x)
        for k in sliding:
            if k not in self.leader:
                ring = self.rings[self.parent[k]]
                self.xy[k] = _along(ring, [ring.project(Point(self.xy[k]))])[0]
        for b, a in self.leader.items():
            self.xy[b] = self.xy[a]

    def _points_beside(self, points, clearance):
        """Streets near the fixed points, with the point and its side of the street."""
        nothing = np.zeros(0, dtype=int), np.zeros((0, 2)), np.zeros(0)
        if points is None or not self.edges:
            return nothing
        streets = np.array([LineString([self.xy[a], self.xy[b]]) for a, b in self.edges], dtype=object)
        points = shapely.get_parts(points)
        point, street = shapely.STRtree(streets).query(
            points, predicate="dwithin", distance=clearance + 0.4 * self.side
        )
        if len(point) == 0:
            return nothing
        held = shapely.get_coordinates(points[point])
        a, b = (self.xy[np.array(self.edges)[street, end]] for end in (0, 1))
        cross = (b - a)[:, 0] * (held - a)[:, 1] - (b - a)[:, 1] * (held - a)[:, 0]
        return street, held, np.where(cross >= 0, 1.0, -1.0)

    # ---------------------------------------------------------------- curves

    def curves(self, radius: float) -> dict[int, list[LineString]]:
        """Streets as smooth lines: both arms of a street that goes on through a junction share its direction there."""
        heading, arcs = {}, {}
        for k, pairs in self.through.items():
            for a, b in pairs:
                to_a, to_b = self.xy[a] - self.xy[k], self.xy[b] - self.xy[k]
                length_a, length_b = np.hypot(*to_a), np.hypot(*to_b)
                if min(length_a, length_b) < 1e-6:
                    continue
                to_a, to_b = to_a / length_a, to_b / length_b
                turn = np.pi - np.arccos(np.clip(to_a @ to_b, -1, 1))
                if turn > np.radians(SHARP_TURN) and len(self.arms[k]) == 2 and not self.on_border[k]:
                    reach = min(radius * np.tan(turn / 2), 0.45 * length_a, 0.45 * length_b)
                    arc = self._arc(self.xy[k], to_a, to_b, reach)
                    arcs[k, a], arcs[k, b] = arc[: len(arc) // 2 + 1], arc[: len(arc) // 2 - 1 : -1]
                elif turn < np.radians(60):
                    way = _unit((to_b - to_a)[None])[0]
                    for node in (k, self.twin.get(k)):
                        heading[node, b], heading[node, a] = way, -way
        result = defaultdict(list)
        for a, b in self.edges:
            result[self.parent[a]].append(self._curve(a, b, heading, arcs))
        # one line from junction to junction
        return {i: list(shapely.get_parts(shapely.line_merge(shapely.multilinestrings(g)))) for i, g in result.items()}

    @staticmethod
    def _arc(corner, to_a, to_b, reach) -> np.ndarray:
        """Points of a circular arc between two straight streets, from the first to the second."""
        middle = _unit((to_a + to_b)[None])[0]
        half = np.arccos(np.clip(to_a @ middle, -1, 1))
        centre = corner + middle * reach / np.cos(half)
        start, end = corner + to_a * reach - centre, corner + to_b * reach - centre
        angle = np.arctan2(start[0] * end[1] - start[1] * end[0], start @ end)
        t = np.linspace(0, angle, 2 * max(3, int(np.degrees(abs(angle)) / 14)) + 1)
        return centre + np.outer(np.cos(t), start) + np.outer(np.sin(t), [-start[1], start[0]])

    def _curve(self, a, b, heading, arcs) -> LineString:
        start, end = self.xy[a], self.xy[b]
        length = np.hypot(*(end - start))
        way = (end - start) / max(length, 1e-9)
        first, last = heading.get((a, b), way), -heading.get((b, a), -way)
        xy = np.array([start, end])
        if min(first @ way, last @ way) < np.cos(np.radians(1)):
            t = np.linspace(0, 1, max(4, int(length / CURVE_STEP)) + 1)[:, None]
            xy = (
                (2 * t**3 - 3 * t**2 + 1) * start
                + (t**3 - 2 * t**2 + t) * length * first
                + (3 * t**2 - 2 * t**3) * end
                + (t**3 - t**2) * length * last
            )
            xy[0], xy[-1] = start, end
        if (a, b) in arcs or (b, a) in arcs:
            inner = xy[1:-1]
            for node, other in ((a, b), (b, a)):
                if (node, other) in arcs:
                    reach = np.hypot(*(arcs[node, other][0] - self.xy[node]))
                    inner = inner[np.hypot(*(inner - self.xy[node]).T) > 1.1 * reach]
            xy = np.vstack(
                [
                    arcs[a, b][::-1] if (a, b) in arcs else xy[:1],
                    inner,
                    arcs[b, a] if (b, a) in arcs else xy[-1:],
                ]
            )
        return LineString(xy)

    def neighbours(self, i) -> set[int]:
        """Parents whose streets meet the streets of this one on their common border."""
        return {int(self.parent[self.twin[k]]) for k in self.border_nodes[i] if k in self.twin}

    def parts(self, i, curves) -> list[Polygon]:
        return _faces(_ring_with(self.rings[i], self._border_nodes(i)), curves)


def smooth_streets(
    parents: list[Polygon],
    pieces: list[Polygon],
    owner: list[int],
    lines: list[tuple[LineString, int]],
    spacing: float,
    radius: float,
    fixed_points=None,
    clearance: float = 0,
    terrain: Terrain | None = None,
    max_grade: float = 0.08,
    smallest: list[float] | None = None,
    square: bool = False,
) -> tuple[list[Polygon], list[int], list[tuple[LineString, int]]]:
    """
    Straighten the streets between the pieces, make them go on through junctions and round their turns.

    Streets that reach a border of a parent from its two sides closer than ``spacing`` meet there in one crossing. A
    parent whose pieces would change too much, lose a fixed point or get steeper streets is done again more carefully
    and, if that does not help, keeps its streets.

    Args:
        parents: Polygons whose outlines stay as they are.
        pieces: Parts of the parents.
        owner: Number of the parent of each piece.
        lines: Streets between the pieces with the number of the parent.
        spacing: Shortest distance between junctions.
        radius: Smallest radius of a turn where the streets are long enough for it.
        fixed_points: MultiPoint; every point stays in its piece, and streets keep ``clearance`` from it.
        smallest: Area below which each piece should not fall.
        square: Sharp turns become right angles instead of being straightened.

    Returns:
        The pieces, their owners and the streets with the same owners. Pieces keep their order within a parent.
    """
    by_parent, streets, least = defaultdict(list), defaultdict(list), defaultdict(list)
    for k, (piece, i) in enumerate(zip(pieces, owner)):
        by_parent[int(i)].append(piece)
        least[int(i)].append(smallest[k] if smallest is not None else 0)
    for line, i in lines:
        streets[int(i)].append(line)
    done, new_streets = dict(by_parent), dict(streets)
    if streets:
        divided = np.array([piece for i in streets for piece in by_parent[i]], dtype=object)
        side = float(np.sqrt(np.median(shapely.area(divided))))
        freedom = {i: UNCHANGED if parents[i].interiors else FULL for i in streets}
        rings = [polygon.exterior for polygon in parents]
        corners = [_corners(ring) for ring in rings]
        tree = shapely.STRtree(parents)
        active = {i for i in streets if freedom[i] != UNCHANGED}
        while active:
            # the streets around the active parents stay in place, and the active ones meet them
            near = tree.query([parents[i] for i in sorted(active)], predicate="dwithin", distance=1)[1]
            group = [i for i in streets if i in active or i in near]
            net = _Net(
                rings,
                corners,
                {i: by_parent[i] if i in active else done[i] for i in group},
                {i: streets[i] if i in active else new_streets[i] for i in group},
                side,
                spacing,
                {i: freedom[i] if i in active else UNCHANGED for i in group},
                square,
            )
            net.settle(fixed_points, clearance, terrain, max_grade, least)
            curves = net.curves(radius)
            again = set()
            for i in sorted(active):
                parts = _match(net.parts(i, curves[i]), by_parent[i]) if i in curves else None
                if parts is not None and _acceptable(
                    parts, by_parent[i], least[i], curves[i], streets[i], fixed_points, clearance, terrain, max_grade
                ):
                    done[i], new_streets[i] = parts, curves[i]
                    continue
                freedom[i] -= 1
                done[i], new_streets[i] = by_parent[i], streets[i]
                # the neighbours moved their streets to meet the ones that now stay where they were
                again |= {i} if freedom[i] != UNCHANGED else net.neighbours(i)
            active = {i for i in again if freedom[i] != UNCHANGED}
    result = [(piece, i) for i, parts in done.items() for piece in parts]
    return (
        [piece for piece, _ in result],
        [i for _, i in result],
        [(line, i) for i, group in new_streets.items() for line in group],
    )


def _acceptable(parts, before, least, curves, streets, fixed_points, clearance, terrain, max_grade) -> bool:
    """Whether the new parts and streets of one parent are not worse than the old ones."""
    new, old = shapely.area(np.array(parts, dtype=object)), shapely.area(np.array(before, dtype=object))
    ratio = new / old
    if (ratio < 0.6).any() or (ratio > 1.6).any() or (new < np.minimum(0.97 * old, least)).any():
        return False
    if abs(new.sum() - old.sum()) > 5 + 1e-4 * old.sum() or not shapely.is_valid(np.array(parts, dtype=object)).all():
        return False
    if fixed_points is not None:
        points = shapely.get_parts(fixed_points)
        was, now = shapely.distance(points, shapely.union_all(streets)), shapely.distance(
            points, shapely.union_all(curves)
        )
        if ((now < clearance) & (was >= clearance)).any():
            return False
        for old_part, part in zip(before, parts):
            if (shapely.intersects(old_part, points) & ~shapely.intersects(part.buffer(0.01), points)).any():
                return False
    if terrain is not None and terrain.steep_length(curves, max_grade) > terrain.steep_length(streets, max_grade) + 15:
        return False
    return True
