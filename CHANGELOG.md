# CHANGELOG

<!-- version list -->

## v2.2.1 (2026-12-24)

### Bug Fixes

- End continued roads at the first existing street inside the site
  ([`35e6680`](https://github.com/DDonnyy/GenPlanner-lib/commit/35e668042ef734d7183a128d5d0da65564c6e053))

Roads from outside were continued through the whole site across the streets that are already there.
  Now a continued road ends at the first existing street, and two opposite roads are joined across
  one existing street at most.

Plans without existing roads inside the site do not change.


## v2.2.0 (2026-12-24)

### Features

- Make streets straight, continuous and smooth at every level
  ([`3ea5d9b`](https://github.com/DDonnyy/GenPlanner-lib/commit/3ea5d9bcb1e6eb47f6e336c81c5b3360e647ecc9))

The streets of each level are put in order as one network before the next level is built between
  them. Close junctions become one crossing, streets go straight on through junctions and meet at
  right angles, and turns are rounded.

Areas of parcels, shares of zones, fixed points and allowed grades limit the changes; where they
  would suffer, the change is made smaller or left out.

`PlanningNorms` has the new value `curve_radii`, with the radii of SP 42.13330.2026, table 8.5.

A parcel is no longer lost in rare cases when the roads are cut out of the zones.

Plans differ from earlier versions for the same input and `seed`.


## v2.1.0 (2026-12-24)

### Features

- Plan streets and zones by the heights and slopes of the ground
  ([`4a71f36`](https://github.com/DDonnyy/GenPlanner-lib/commit/4a71f36c5462e04abbc33cb4871908529c5f1b9e))

`GenPlanner` accepts the terrain. `elevation` takes heights as a raster path, points or contour
  lines, or a function of x and y; rasters need the extra `genplanner[elevation]`. `slopes` takes
  polygons with the column `slope_deg` and works alone or together with heights.

Outside roads look for a gentler way round steep ground, borders turn along the slope, and industry
  keeps to flat ground. Streets that are still too steep are removed unless they join two parts of
  the network or reach a parcel; a warning gives the length of those that stay.

`PlanningNorms` has the new values `max_grades`, `slope_limits` and `unbuildable_slope`.

With a terrain, zones have the column `slope`; with heights, roads have the column `grade_max`.

Plans without `elevation` and `slopes` do not change.

### Refactoring

- Remove the earlier generation pipeline and PuLP
  ([`572b948`](https://github.com/DDonnyy/GenPlanner-lib/commit/572b9484184c8870bb6447748df80e3df4f4891c))

Both public methods have used the new generation since 2.0.0, so the modules `feat2terr`,
  `feat2blocks`, `feat2func` and `feat2parts`, their queue and their helpers are removed. Public
  methods and their results do not change.

PuLP is no longer a dependency.

`GenplannerInfeasibleMultiFeatureError` is never raised now; the class stays, so existing imports
  keep working.


## v2.0.0 (2026-12-24)

### Features

- Plan sites from surrounding roads, planning norms and parcel sizes
  ([`4cc758f`](https://github.com/DDonnyy/GenPlanner-lib/commit/4cc758fb1db3ec28a4c2ed03b8e6810f865e5d91))

Main streets now continue the arterial and district roads around the site and divide it into
  districts and microdistricts. Zones are assigned to small cells between the streets, so they mix
  within the site instead of forming one large area each.

Parcels follow the `min_block_area` of their own zone. Any number of fixed points per zone is
  supported, and relation matrices apply as before.

`GenPlanner` accepts `surrounding_roads`, `surrounding_zones` and `norms`. The new class
  `PlanningNorms` holds the sizes of districts, sanitary gaps, access distances and distances
  between junctions; its defaults come from Russian norms.

Python 3.13 and 3.14 and pandas 3 are supported. One wheel per platform covers every Python version,
  with new wheels for Linux ARM and Intel Mac.

Importing GenPlanner no longer removes the Loguru sinks of the application.

Results no longer depend on the number of threads.

The documentation describes the method and its limitations.

BREAKING CHANGE: `features2terr_zones` and `features2terr_zones2blocks` return different plans from
  version 1 for the same input and `seed`. The methods and their arguments stay the same.

BREAKING CHANGE: Generated main roads have the `road_lvl` values `regulated highway, arterial` and
  `regulated highway, district` instead of `regulated highway`. Local roads have only levels 1
  (between zones) and 2 (between blocks).

### Breaking Changes

- `features2terr_zones` and `features2terr_zones2blocks` return different plans from version 1 for
  the same input and `seed`. The methods and their arguments stay the same.

- Generated main roads have the `road_lvl` values `regulated highway, arterial` and `regulated
  highway, district` instead of `regulated highway`. Local roads have only levels 1 (between zones)
  and 2 (between blocks).


## v1.0.6 (2026-10-08)

### Performance Improvements

- Speed up Voronoi generation and expand regression tests
  ([`d09c432`](https://github.com/DDonnyy/GenPlanner-lib/commit/d09c4327eb03b0b0a55eb570a1acbc8ba81de02d))

Reuse native buffers and reduce Python geometry overhead while preserving seeded output. Add
  regression coverage and profiling scripts.


## v1.0.5 (2026-10-02)

### Bug Fixes

- **release**: Include declared licenses in source distributions
  ([`f475e17`](https://github.com/DDonnyy/GenPlanner-lib/commit/f475e173e7e87ca3f2da1f97812909e343572ff5))

Include the Russian license explicitly in maturin source archives.

Validate declared license files before tagging and publishing a release.

Build and inspect the source archive in CI before triggering release.


## v1.0.4 (2026-10-02)

### Bug Fixes

- Stabilize Voronoi splitting and large territory generation
  ([`b89c98f`](https://github.com/DDonnyy/GenPlanner-lib/commit/b89c98f6c5150ad42ab36f3928e1b7372b5739e5))

Maintain the Voronoi core locally and return recoverable errors for degenerate sites and
  intersections instead of propagating native panics.

Preserve split block geometry when clip indices have gaps, deduplicate roads and exclusions, and
  validate generated zones before returning them.

Bound optimization attempts and generation time, use process workers for parallel tasks, and avoid
  the expensive global clip during final road splitting.

Add offline regressions for Voronoi failures, geometry preservation, time limits, parallel
  generation, and public API behavior.

- **release**: Run Semantic Release with current Rust toolchain
  ([`b9172e1`](https://github.com/DDonnyy/GenPlanner-lib/commit/b9172e1852e05d77ef410e01f18a721e95863077))

Execute Python Semantic Release on the Ubuntu runner so the source distribution build uses Cargo
  with 2024 edition support.

Preserve release detection and artifact outputs while keeping the build before the version commit
  and tag.

- **release**: Stamp TOML package versions and locate Rust manifest
  ([`6e2c362`](https://github.com/DDonnyy/GenPlanner-lib/commit/6e2c3622ff1c2398b5834c0ed7977c20489bad51))

Use structured TOML version updates so Semantic Release changes the project and crate versions
  without rewriting the pyo3 dependency.

Point the source distribution build at rust/Cargo.toml from the repository root.

### Code Style

- Format generation regression tests with Black
  ([`a861695`](https://github.com/DDonnyy/GenPlanner-lib/commit/a8616951105d535f7a5639adbaf9c106628140fa))

Apply Black 25.12.0 formatting so the CI format check passes.

### Continuous Integration

- Modernize quality, release, and Pages workflows
  ([`4cecbc4`](https://github.com/DDonnyy/GenPlanner-lib/commit/4cecbc4dacb8b6e57f45e5545097ae384fc19a83))

Run lint, Python compatibility, and coverage checks with locked uv dependency groups.

Release after successful main-branch tests, publish distributions through PyPI Trusted Publishing,
  and deploy documentation with GitHub Pages Actions.

Add Semantic Release configuration, changelog and citation metadata, contributor guidance, and Git
  hygiene for generated artifacts.

### Documentation

- Refresh guides and add repository agent instructions
  ([`9b7c2f2`](https://github.com/DDonnyy/GenPlanner-lib/commit/9b7c2f27cc267fa747c31466b67f4d662a2ab275))

Update the API pages, examples, Python support notes, configuration reference, and citation
  guidance.

Add autosummary templates and repository-specific commands, architecture, testing, and release
  guidance in AGENTS.md.

Correct documentation references and formatting in the public zone and relation modules.


## v1.0.3 (2026-04-09)

Release published before automated changelog generation was enabled.
