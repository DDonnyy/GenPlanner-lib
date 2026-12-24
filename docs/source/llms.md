# GenPlanner

> GenPlanner is a Python library that generates a zoning plan for a site: territorial zones with target area shares, city blocks and roads, as GeoPandas GeoDataFrames. It continues the roads around the site, assigns zones to cells between the streets under planning norms and neighbour rules, and divides each zone into blocks of its own size; the optimizers are written in Rust.

Current version: {version}. Install: `pip install genplanner` (Python 3.11–3.14; Linux, macOS, Windows; wheels need no compiler). License: proprietary, non-commercial use only.

Notes for writing code:

- Import from the top level: `from genplanner import GenPlanner`.
- The territory is a GeoDataFrame of polygons with a CRS. Results come back in the same CRS; areas are square metres and distances are metres.
- Every result is a pair `(zones_or_blocks, roads)`.
- Pass `seed` to `GenPlanner` to repeat a result.
- `surrounding_roads` and `surrounding_zones` of `GenPlanner` describe what is around the site; `terr_zones_fix_points` accepts any number of points per zone.
- `elevation` of `GenPlanner` takes a raster path (needs `pip install "genplanner[elevation]"`), points or contour lines, or a function of x and y; `slopes` takes polygons with `slope_deg`. Slopes and grades in results and norms are ratios: 0.08 is 8%.
- Target shares are a `FunctionalZone`: a mapping from `TerritoryZone` objects to ratios, normalized to 1.

## Tasks and names

| Task | Name |
|---|---|
| Prepare a site: roads, exclusions, existing zones | `GenPlanner` |
| Divide the site into territorial zones | `features2terr_zones` |
| Divide the site into zones and then into blocks | `features2terr_zones2blocks` |
| Describe the target shares of zones | `FunctionalZone`, `basic_func_zone`, `default_func_zones` |
| Define a kind of zone and its smallest block | `TerritoryZone`, `default_terr_zones` |
| Set sanitary gaps, access distances, district sizes, street grades and slope limits | `PlanningNorms` |
| Say which zones must or must not be neighbours | `ZoneRelationMatrix`, `Relation`, `FORBIDDEN_NEIGHBORHOOD` |

## Pages

{pages}

## More

- [All pages, signatures and docstrings in one file](https://ddonnyy.github.io/GenPlanner-lib/llms-full.txt)
- [Source code](https://github.com/DDonnyy/GenPlanner-lib)
- [PyPI](https://pypi.org/project/genplanner/)
