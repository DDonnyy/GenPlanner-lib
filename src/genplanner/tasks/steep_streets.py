"""Removal of the streets that the ground is too steep for."""

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import substring

from genplanner.tasks.terrain import Terrain

TOUCH = 0.5  # m between a street and the end of another one that joins it


def _cut_at_junctions(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pieces of the lines between junctions, in order along each line, and the line of each piece."""
    tree = shapely.STRtree(lines)
    ends = np.concatenate([shapely.get_point(lines, 0), shapely.get_point(lines, -1)])
    end, line = tree.query(ends, predicate="dwithin", distance=TOUCH)
    a, b = tree.query(lines, predicate="crosses")
    crossings, pair = shapely.get_parts(shapely.intersection(lines[a], lines[b]), return_index=True)
    points = shapely.get_type_id(crossings) == 0
    line = np.concatenate([line, a[pair[points]]])
    junctions = np.concatenate([ends[end], crossings[points]])
    at = shapely.line_locate_point(lines[line], junctions)
    pieces, owner = [], []
    for i, whole in enumerate(lines):
        cuts = np.sort(at[line == i])
        cuts = cuts[(cuts > 1) & (cuts < whole.length - 1)]
        cuts = cuts[np.diff(cuts, prepend=-1) > 1]
        places = [0, *cuts, whole.length]
        pieces += [substring(whole, *stretch) for stretch in zip(places, places[1:])] if len(cuts) else [whole]
        owner += [i] * (len(places) - 1)
    return np.array(pieces, dtype=object), np.array(owner)


def _nodes(pieces: np.ndarray) -> np.ndarray:
    """Numbers of the junctions at both ends of each piece."""
    ends = shapely.get_coordinates(np.stack([shapely.get_point(pieces, 0), shapely.get_point(pieces, -1)], axis=1))
    near = cKDTree(ends).query_pairs(2 * TOUCH + 1, output_type="ndarray").reshape(-1, 2)
    network = coo_matrix((np.ones(len(near)), near.T), shape=(len(ends), len(ends)))
    return connected_components(network, directed=False)[1].reshape(-1, 2)


def _beside(pieces: np.ndarray, parcels: list) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of a piece and a parcel along it."""
    if len(parcels) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    shapes = np.array(parcels, dtype=object)
    piece, parcel = shapely.STRtree(shapes).query(pieces, predicate="dwithin", distance=TOUCH)
    along = shapely.length(shapely.intersection(pieces[piece], shapely.buffer(shapes[parcel], 2 * TOUCH)))
    beside = along > np.minimum(10, 0.5 * shapely.length(pieces[piece]))
    return piece[beside], parcel[beside]


def drop_steep_streets(
    streets: list[tuple[LineString, float]], parcels: list, terrain: Terrain, others: list[LineString]
) -> list[list[LineString]]:
    """
    Parts of each street that stay.

    A stretch between two junctions that is steeper than its street allows stays only when it is the least steep way
    to join two parts of the network or to reach a parcel. Dead ends that this leaves and that reach no parcel go too.

    Args:
        streets: Lines with their largest grades; an infinite grade keeps a line.
        parcels: Polygons that need a street; parks do not.
        others: Existing roads, which belong to the network and always stay.
    """
    lines = np.array([line for line, _ in streets] + list(others), dtype=object)
    allowed = np.array([grade for _, grade in streets] + [np.inf] * len(others))
    if not (terrain.grades(lines) > allowed).any():
        return [[line] for line, _ in streets]
    pieces, owner = _cut_at_junctions(lines)
    grades = terrain.grades(pieces)
    nodes = _nodes(pieces)
    steep = grades > allowed[owner]
    kept = ~steep

    # the least steep stretches that join parts of the network, as in Kruskal's algorithm
    count = int(nodes.max()) + 1
    part = connected_components(coo_matrix((np.ones(kept.sum()), nodes[kept].T), shape=(count, count)))[1]
    for k in sorted(np.flatnonzero(steep), key=lambda k: (grades[k] - allowed[owner[k]], k)):
        a, b = part[nodes[k]]
        if a != b:
            part[part == b] = a
            kept[k] = True
    piece, parcel = _beside(pieces, parcels)
    useful = np.zeros(len(pieces), dtype=bool)
    useful[piece] = True
    useful[owner >= len(streets)] = True
    joined = np.bincount(nodes.ravel(), minlength=count) > 1
    while True:
        dead_end = np.bincount(nodes[kept].ravel(), minlength=count) < 2
        dead = kept & (steep & dead_end[nodes].any(axis=1) | ~useful & (dead_end & joined)[nodes].any(axis=1))
        if not dead.any():
            break
        kept[dead] = False

    reached = np.zeros(count, dtype=bool)
    reached[nodes[kept]] = True
    served = np.zeros(len(parcels), dtype=bool)
    served[parcel[kept[piece]]] = True
    for cut_off in np.setdiff1d(parcel, np.flatnonzero(served)):
        ways = [k for k in piece[parcel == cut_off] if reached[nodes[k]].any()]
        if ways and not kept[ways].any():
            k = min(ways, key=lambda k: grades[k])
            kept[k] = reached[nodes[k]] = True

    result = []
    for i in range(len(streets)):
        of_line = np.flatnonzero(owner == i)
        if kept[of_line].all():
            result.append([lines[i]])
            continue
        stay, start, at = [], None, 0.0
        for k in of_line:
            if kept[k] and start is None:
                start = at
            if not kept[k] and start is not None:
                stay.append(substring(lines[i], start, at))
                start = None
            at += pieces[k].length
        if start is not None:
            stay.append(substring(lines[i], start, lines[i].length))
        result.append(stay)
    return result
