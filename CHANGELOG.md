# Changelog

All notable changes to `wind.bebou.app` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `solidCeilingY` top solid-mask parameter (`FluidSolver::set_solid_ceiling_y`, WASM bridge, `PresetScene`/`SerializedScene`, enabled at `0.19` on `air-curtain-9x16`) to keep outdoor wind streamlines and particles cleanly out of the top `9:16` title/HUD band.
- Native `9:16` side-view presets with illustrated Plush Comic backdrops: `freezer-duel-9x16`, `ceiling-fan-9x16`, and `air-curtain-9x16`.
- `?gizmos=0` URL parameter in `WindStudio` to hide editor fixtures, decor, pills, and labels during studio captures.
- Rust fluid physics regression tests covering bounded cold pools (`freezer-duel-9x16`), winter ceiling-fan destratification (`ceiling-fan-9x16`), and uncooled vertical air-curtain barriers (`air-curtain-9x16`) (`23/23` Rust tests passing).

### Fixed
- Cool evaporator plate support (`FixtureKind::FloorHeat` + `AcMode::Cool`) and lowered WASM `target_temp` clamp from `8.0°C` to `-24.0°C`.
- Horizontal-span hydrostatic Boussinesq subtraction for bounded dense cold pools (`!open_edge && mean_t < t_ref - 1.5`) in `engine/src/fluid.rs`, fixing collocated-grid downward cold leakage in open-top chest freezers without regressing warm/open-portal rooms.
