"""Distances and areas of planning norms that the generation follows."""

import math
from dataclasses import dataclass, field

from genplanner.zones.territory_zones import TerritoryZoneKind


@dataclass(frozen=True)
class PlanningNorms:
    """
    Planning norms used by :class:`~genplanner.GenPlanner`.

    The defaults follow SP 42.13330 and SanPiN 2.2.1/2.1.1.1200-03. Pass other values for regional or local norms;
    the minimum area of a parcel belongs to each :class:`~genplanner.TerritoryZone`.

    Attributes:
        district_area: Target area of a district between arterial roads, m² (SP 42, 6.1.11: at most 250 ha).
        microdistrict_area: Target area of a microdistrict between district roads, m² (SP 42, 6.1.11: at most 60 ha).
        sanitary_gaps: Width of the sanitary protection zone by the kind of the zone that needs it, m. SanPiN sets
            1000, 500, 300, 100 and 50 m for the hazard classes I to V.
        protected_kinds: Zones that must stay outside the sanitary protection zones (SanPiN, 5.1).
        park_access: Distance from housing to the nearest recreation zone, m (SP 42, garden within 400 m).
        business_access: Distance from housing to the nearest business zone, m.
        junction_spacing: Shortest distances between junctions on arterial, district and local streets, m
            (SP 42, 8.59). Closer T-junctions from the two sides of a street become one crossing.
    """

    district_area: float = 2_000_000
    microdistrict_area: float = 450_000
    sanitary_gaps: dict[TerritoryZoneKind, float] = field(default_factory=lambda: {TerritoryZoneKind.INDUSTRIAL: 300.0})
    protected_kinds: tuple[TerritoryZoneKind, ...] = (TerritoryZoneKind.RESIDENTIAL, TerritoryZoneKind.RECREATION)
    park_access: float = 400
    business_access: float = 450
    junction_spacing: tuple[float, float, float] = (400, 200, 60)

    def __post_init__(self):
        positive = {
            "district_area": self.district_area,
            "microdistrict_area": self.microdistrict_area,
            "park_access": self.park_access,
            "business_access": self.business_access,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number")
        if self.district_area < self.microdistrict_area:
            raise ValueError("district_area must not be smaller than microdistrict_area")
        if len(self.junction_spacing) != 3 or any(not math.isfinite(d) or d < 0 for d in self.junction_spacing):
            raise ValueError("junction_spacing must contain three non-negative distances")
        gaps = {TerritoryZoneKind(kind): float(gap) for kind, gap in self.sanitary_gaps.items()}
        if any(not math.isfinite(gap) or gap < 0 for gap in gaps.values()):
            raise ValueError("sanitary_gaps must be non-negative distances")
        object.__setattr__(self, "sanitary_gaps", gaps)
        object.__setattr__(self, "protected_kinds", tuple(TerritoryZoneKind(kind) for kind in self.protected_kinds))
