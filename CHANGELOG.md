# Changelog

## Unreleased

### Fixed

- `tract_math` operations `tract_generate_mask`, `tract_generate_probability_map` and `tract_generate_population_probability_map` now round points to the nearest voxel instead of truncating, as queries do. Existing masks and maps can shift by one voxel.
