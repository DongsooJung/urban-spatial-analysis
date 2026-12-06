# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-06

### Added
- `uspatial.diagnostics`: `gearys_c`, `local_moran` (LISA with HH/LL/HL/LH labels and
  cluster counts), `residual_moran`, `spatial_chow_test` — previously `NotImplementedError`
  stubs. `MoranResult.interpret()` / `GearyResult.interpret()` give one-line readings.
- `uspatial.models`: working OLS / SLM / SEM / SDM estimators on `spreg`, GWR on `mgwr`,
  `SpatialResults.summary()` and `.to_frame()`, `compare_models()` with ΔAIC, and
  `impacts_decomposition()` (LeSage & Pace direct/indirect/total effects with optional
  simulation-based standard errors).
- `select_model()` — OLS → LM/Robust LM diagnostics → recommended model → `fit()`.
- `uspatial.reporting`: `coefficient_table`, `markdown_table`, `latex_table`
  (booktabs, escaped identifiers), `model_comparison_table`.
- `python -m uspatial` CLI with `examples`, `diagnose`, `estimate`, `compare`.
- `pyproject.toml` packaging (`pip install -e .`), optional `gwr` extra, ruff and pytest
  configuration, `[project.scripts] uspatial`.
- `CHANGELOG.md`, `legacy/README.md`.

### Changed
- `SpatialModel` always names its intercept `CONSTANT` and rejects NaN y/X, constant y,
  weight/data id mismatches; reorders W to the data frame index without mutating the input.
- `spreg`'s stdout banner is suppressed so CLI output stays clean.
- Package version 0.1.0 → 0.2.0.

### Fixed
- `lm_diagnostics` had an undefined `Any` annotation and an unimplemented body; now
  returns the full LM/Robust LM table and the Anselin–Florax decision rule with an
  `include_sdm` option driven by LM-WX.
- `local_moran` handles `permutations=0` (esda omits `p_sim`).
- `variance_inflation_factor` rejected nothing and returned `NotImplementedError`; now
  validates input and returns a Series of VIFs.

### Removed / moved
- Broken duplicate modules `src/models.py`, `src/diagnostics.py`, `src/spatial_weights.py`
  (invalid indentation, unreachable) moved to `legacy/` with a note; the package provides
  replacements. Content is preserved in git history.
