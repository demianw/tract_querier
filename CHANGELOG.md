# Changelog

## Unreleased

### Changed

- `tract_math`'s `tract_generate_mask`, `tract_generate_probability_map` and `tract_generate_population_probability_map` now round points to the nearest voxel instead of truncating, matching how queries assign labels. Existing masks and maps can shift by one voxel (about half the points move).
