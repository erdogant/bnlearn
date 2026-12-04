# Changelog

All notable changes to this project will be documented in this file.

## [1.2.0] - 2026-12-04

### Added
- Support to write learned continuous parameter coefficients back into `adjmat` during parameter learning.
- Weighted house-property reference adjacency helper for example workflows.

### Changed
- Parameter learning behavior for continuous and mixed workflows now keeps adjacency and edge metadata aligned with learned parameters.
- Example loading logic was modularized into `load_examples.py` while keeping wrapper entry points in `bnlearn.py`.
- Plotting defaults and examples were updated to better reflect edge-strength behavior after independence tests.

### Fixed
- Fixed import-path compatibility around `fetch`/example wrappers to preserve the public API.
- Improved robustness for environments with broken `pyarrow` builds missing `__version__`.
- Improved compatibility for Windows + Python 3.12+ joblib/loky behavior.
- Fixed issues in CPD display/logging and datazets input handling.

### Internal
- Naming and ordering cleanups in code paths touched by plotting and example loading.
