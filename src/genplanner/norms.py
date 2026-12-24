"""Distances and areas of planning norms that the generation follows."""

import math
from dataclasses import dataclass, field

from genplanner.zones.territory_zones import TerritoryZoneKind


@dataclass(frozen=True)
class PlanningNorms:
    """
    Planning norms used by :class:`~genplanner.GenPlanner`.

    The defaults follow SP 42.13330.2026 and SanPiN 2.2.1/2.1.1.1200-03. Pass other values for regional or local norms;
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
            (SP 42, 8.59). Streets that reach another one from its two sides closer than that meet in one crossing.
        curve_radii: Smallest radii of turns on arterial, district and local streets, m (SP 42, table 8.5: 310 m at
            80 km/h, 170 m at 60 km/h and 40 m at 30 km/h). Turns between short streets are tighter.
        max_grades: Largest grades of arterial, district and local streets, as a ratio of rise to length (SP 42,
            table 8.5: 60 ‰ at 80 km/h, 70 ‰ at 60 km/h and 80 ‰). Used when the terrain is known.
        slope_limits: Slope of the ground, as a ratio, that is too steep for a kind of zone. Ground steeper than half
            of it already counts as worse. Kinds without a limit can take any slope. SP 18.13330.2019, 5.50, allows
            at most 5 % on the graded ground of industry; the other values are planning practice.
        unbuildable_slope: Ground steeper than this ratio is left out of the plan like ``exclude_gdf``. The default
            None leaves nothing out.
    """

    district_area: float = 2_000_000
    microdistrict_area: float = 450_000
    sanitary_gaps: dict[TerritoryZoneKind, float] = field(default_factory=lambda: {TerritoryZoneKind.INDUSTRIAL: 300.0})
    protected_kinds: tuple[TerritoryZoneKind, ...] = (TerritoryZoneKind.RESIDENTIAL, TerritoryZoneKind.RECREATION)
    park_access: float = 400
    business_access: float = 450
    junction_spacing: tuple[float, float, float] = (400, 200, 60)
    curve_radii: tuple[float, float, float] = (310, 170, 40)
    max_grades: tuple[float, float, float] = (0.06, 0.07, 0.08)
    slope_limits: dict[TerritoryZoneKind, float] = field(
        default_factory=lambda: {
            TerritoryZoneKind.RESIDENTIAL: 0.2,
            TerritoryZoneKind.BUSINESS: 0.2,
            TerritoryZoneKind.INDUSTRIAL: 0.05,
            TerritoryZoneKind.TRANSPORT: 0.05,
            TerritoryZoneKind.SPECIAL: 0.1,
            TerritoryZoneKind.AGRICULTURE: 0.1,
        }
    )
    unbuildable_slope: float | None = None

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
        if len(self.curve_radii) != 3 or any(not math.isfinite(radius) or radius < 0 for radius in self.curve_radii):
            raise ValueError("curve_radii must contain three non-negative distances")
        gaps = {TerritoryZoneKind(kind): float(gap) for kind, gap in self.sanitary_gaps.items()}
        if any(not math.isfinite(gap) or gap < 0 for gap in gaps.values()):
            raise ValueError("sanitary_gaps must be non-negative distances")
        if len(self.max_grades) != 3 or any(not math.isfinite(grade) or grade <= 0 for grade in self.max_grades):
            raise ValueError("max_grades must contain three positive ratios")
        limits = {TerritoryZoneKind(kind): float(slope) for kind, slope in self.slope_limits.items()}
        if any(not math.isfinite(slope) or slope <= 0 for slope in limits.values()):
            raise ValueError("slope_limits must be positive ratios")
        if self.unbuildable_slope is not None and (
            not math.isfinite(self.unbuildable_slope) or self.unbuildable_slope <= 0
        ):
            raise ValueError("unbuildable_slope must be a positive ratio or None")
        object.__setattr__(self, "slope_limits", limits)
        object.__setattr__(self, "sanitary_gaps", gaps)
        object.__setattr__(self, "protected_kinds", tuple(TerritoryZoneKind(kind) for kind in self.protected_kinds))
