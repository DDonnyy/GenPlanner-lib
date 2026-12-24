"""Checks for zone definitions and their target shares."""

import pytest

from genplanner import FunctionalZone, TerritoryZone, TerritoryZoneKind
from genplanner.zones import BasicZone


def test_territory_zone_accepts_the_name_of_a_kind():
    zone = TerritoryZone(kind="residential", name="homes", min_block_area=10_000)

    assert zone.kind is TerritoryZoneKind.RESIDENTIAL
    assert zone.min_area == 10_000
    assert str(zone) == 'Territory zone "homes" (residential)'


@pytest.mark.parametrize(
    ("changes", "message"),
    [({"kind": "castle"}, "Invalid TerritoryZone kind"), ({"name": " "}, "name"), ({"min_block_area": 0}, "> 0")],
)
def test_territory_zone_rejects_wrong_fields(changes, message):
    fields = {"kind": TerritoryZoneKind.BUSINESS, "name": "offices", "min_block_area": 10_000} | changes

    with pytest.raises(ValueError, match=message):
        TerritoryZone(**fields)


def test_functional_zone_normalizes_ratios_and_weighs_the_smallest_area():
    homes = TerritoryZone(kind=TerritoryZoneKind.RESIDENTIAL, name="homes", min_block_area=10_000)
    offices = TerritoryZone(kind=TerritoryZoneKind.BUSINESS, name="offices", min_block_area=50_000)

    zone = FunctionalZone({homes: 3, offices: 1}, "district")

    assert zone.zones_ratio == {homes: 0.75, offices: 0.25}
    assert zone.min_area == pytest.approx(20_000)
    assert str(zone) == 'Functional zone "district"'


def test_functional_zone_rejects_wrong_names_and_ratios():
    homes = TerritoryZone(kind=TerritoryZoneKind.RESIDENTIAL, name="homes")

    with pytest.raises(ValueError, match="name"):
        FunctionalZone({homes: 1}, "")
    with pytest.raises(ValueError, match="cannot be empty"):
        FunctionalZone({}, "district")
    with pytest.raises(TypeError, match="must be TerritoryZone"):
        FunctionalZone({BasicZone("homes"): 1}, "district")
    with pytest.raises(TypeError, match="finite"):
        FunctionalZone({homes: float("nan")}, "district")
    with pytest.raises(ValueError, match="> 0"):
        FunctionalZone({homes: 0}, "district")


def test_zones_sort_by_name_and_compare_only_with_zones():
    park, homes = BasicZone("park"), BasicZone("homes")

    assert sorted([park, homes]) == [homes, park]
    assert park != "park"
    assert str(park) == 'Zone "park"'
    with pytest.raises(TypeError):
        park < "park"  # pylint: disable=pointless-statement
    with pytest.raises(ValueError, match="non-empty"):
        BasicZone("")
