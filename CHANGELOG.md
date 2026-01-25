# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2025-01-25

### Added
- **Quality presets**: `PlumeSplatSettings::high_quality()`, `medium_quality()`, `low_quality()`
- **Performance flags**: `FLAG_DISABLE_MULTISCALE` and `FLAG_DISABLE_STOCHASTIC` for fine-grained control
- **Automatic texture format conversion**: 16-bit PNG textures are now automatically converted to 8-bit
- **Performance documentation**: README now includes texture sample counts and hardware recommendations

### Fixed
- **Normal mapping black dots**: Fixed issue where 16-bit normal map textures caused rendering artifacts
- **Triplanar normal mapping**: Improved normal perturbation algorithm for all three projection planes

### Changed
- Replaced `.unwrap()` calls with `.expect()` for better panic messages
- Updated example to remove debug objects (red cube, gray plane)
- Fixed Cargo.toml edition from invalid "2024" to "2021"

## [0.1.1] - 2025-01-16

### Fixed
- Shader definition name for optional PBR texture detection
- PBR lighting integration and shadow receiving

## [0.1.0] - 2025-01-15

### Added
- Initial release
- 256 material support via texture arrays
- Triplanar mapping with stochastic tiling
- Multi-scale blending to reduce repetition
- Normal map and PBR texture support
- Height-based material blending
- Builder API for ergonomic material creation
- Full Bevy 0.18 PBR pipeline integration
