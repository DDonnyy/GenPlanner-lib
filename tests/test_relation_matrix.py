"""Checks for the adjacency rules passed to the Voronoi optimizer."""

import pandas as pd
import pytest

from genplanner import Relation, ZoneRelationMatrix
from genplanner.zones import BasicZone, TerritoryZone, TerritoryZoneKind


def test_dataframe_relations_round_trip_and_keep_zone_order():
    zones = [BasicZone("business"), BasicZone("residential"), BasicZone("park")]
    values = [["", "F", "N"], ["f", "", 0], [1, None, ""]]
    frame = pd.DataFrame(values, index=zones, columns=zones)

    matrix = ZoneRelationMatrix.from_dataframe(frame)

    assert matrix.zones == tuple(zones)
    assert matrix.get(zones[0], zones[1]) is Relation.FORBIDDEN
    assert matrix.get(zones[0], zones[2]) is Relation.NEIGHBOR
    assert matrix.get(zones[1], zones[2]) is Relation.NEUTRAL
    assert matrix.zone_forbidden() == [(zones[0], zones[1])]
    assert matrix.zone_neighbors() == [(zones[0], zones[2])]
    assert matrix.as_dataframe().loc[zones[1], zones[0]] is Relation.FORBIDDEN


def test_dataframe_rejects_asymmetric_relations():
    a, b = BasicZone("a"), BasicZone("b")
    frame = pd.DataFrame([["", "F"], ["N", ""]], index=[a, b], columns=[a, b])

    with pytest.raises(ValueError, match="not symmetric"):
        ZoneRelationMatrix.from_dataframe(frame)


def test_kind_forbidden_and_subset_preserve_constraints():
    residential = TerritoryZone(kind=TerritoryZoneKind.RESIDENTIAL, name="residential")
    industrial = TerritoryZone(kind=TerritoryZoneKind.INDUSTRIAL, name="industrial")
    business = TerritoryZone(kind=TerritoryZoneKind.BUSINESS, name="business")
    matrix = ZoneRelationMatrix.from_kind_forbidden(
        [residential, industrial, business],
        {(TerritoryZoneKind.RESIDENTIAL, TerritoryZoneKind.INDUSTRIAL)},
    )

    assert matrix.get(residential, industrial) is Relation.FORBIDDEN
    assert matrix.get(industrial, residential) is Relation.FORBIDDEN
    assert matrix.get(residential, business) is Relation.NEUTRAL
    assert matrix.subset([business, industrial]).zones == (industrial, business)
    assert matrix.subset([residential, industrial]).zone_forbidden() == [(industrial, residential)]
    with pytest.raises(KeyError, match="not found"):
        matrix.subset([BasicZone("missing")], strict=True)


def test_pretty_string_marks_relations_and_keeps_short_labels_unique():
    zones = [BasicZone("residential north"), BasicZone("residential south"), BasicZone("park")]
    matrix = ZoneRelationMatrix.from_pairs(
        zones, neighbors=[(zones[0], zones[2])], forbidden=[(zones[1], zones[2])], default=Relation.NEUTRAL
    )

    header, north, south, park = str(matrix).splitlines()

    assert header.split() == ["resi", "res~2", "park"]
    assert north.split() == ["resi", "·", "·", "✓"]
    assert south.split() == ["res~2", "·", "·", "✗"]
    assert park.split() == ["park", "✓", "✗", "·"]
    assert repr(matrix).startswith("ZoneRelationMatrix(n=3)")
    with pytest.raises(ValueError, match="name_width"):
        matrix.to_pretty_string(name_width=2)


def test_pretty_string_shows_the_diagonal_on_request():
    a, b = BasicZone("a"), BasicZone("b")
    matrix = ZoneRelationMatrix.empty([a, b], default=Relation.FORBIDDEN)

    assert matrix.to_pretty_string().splitlines()[1].split() == ["a", "·", "✗"]
    assert matrix.to_pretty_string(show_diagonal=True).splitlines()[1].split() == ["a", "✗", "✗"]


@pytest.mark.parametrize(
    ("index", "columns", "values", "error", "message"),
    [
        ("ab", "a", [[""], [""]], ValueError, "square"),
        ("", "", [], ValueError, "cannot be empty"),
        ("ab", "ac", [["", ""], ["", ""]], ValueError, "same Zone set"),
        ("ab", "ab", [["", "?"], ["?", ""]], ValueError, "Unmapped"),
        ("aa", "aa", [["", ""], ["", ""]], ValueError, "unique"),
    ],
)
def test_dataframe_rejects_wrong_shape_labels_and_values(index, columns, values, error, message):
    frame = pd.DataFrame(values, index=[BasicZone(n) for n in index], columns=[BasicZone(n) for n in columns])

    with pytest.raises(error, match=message):
        ZoneRelationMatrix.from_dataframe(frame)


def test_dataframe_rejects_names_in_place_of_zones():
    a = BasicZone("a")

    with pytest.raises(TypeError, match="df.index must contain Zone"):
        ZoneRelationMatrix.from_dataframe(pd.DataFrame([[""]], index=["a"], columns=[a]))
    with pytest.raises(TypeError, match="df.columns must contain Zone"):
        ZoneRelationMatrix.from_dataframe(pd.DataFrame([[""]], index=[a], columns=["a"]))


def test_dataframe_without_symmetry_check_uses_the_last_value_of_a_pair():
    a, b = BasicZone("a"), BasicZone("b")
    frame = pd.DataFrame([["", "F"], ["N", ""]], index=[a, b], columns=[a, b])

    matrix = ZoneRelationMatrix.from_dataframe(frame, require_symmetric=False)

    assert matrix.is_neighbor(a, b) and matrix.is_neighbor(b, a)
    assert not matrix.is_forbidden(a, b)


def test_matrix_rejects_unknown_zones_and_empty_sets():
    a, b = BasicZone("a"), BasicZone("b")
    matrix = ZoneRelationMatrix.empty([a])

    with pytest.raises(KeyError, match="Unknown zone"):
        matrix.with_pairs([(a, b)], Relation.FORBIDDEN)
    with pytest.raises(ValueError, match="cannot be empty"):
        matrix.subset([])
    with pytest.raises(ValueError, match="empty zone list"):
        matrix.subset([b])
    with pytest.raises(ValueError, match="cannot be empty"):
        ZoneRelationMatrix.empty([])
    with pytest.raises(TypeError, match="Zone instances"):
        ZoneRelationMatrix.empty(["a"])
