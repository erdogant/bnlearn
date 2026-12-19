# Changelog

All notable changes to this project will be documented in this file.

## [1.3.3] - 19-12-2026

### Added
- Added documentation for `plot_stability` in `docs/source/Plot.rst`, including interpretation and usage across methods, sample sizes, and metrics.
- Added a dedicated structure-stability example to `docs/source/Examples.rst`.
- Added functionality for structure stability: `bn.plot_stability(model_learned, model_learned)`

## [1.3.2] - 19-12-2026

### Fixed
- Fix for random seed

## [1.3.1] - 18-12-2026

### Added
- refactoring and adding appproximation for variable elimination for CG models


### Added
- refactoring and adding appproximation for variable elimination for CG models

## [1.2.0] - 12-04-2026

### Added
- Support to write learned continuous parameter coefficients back into `adjmat` during parameter learning.
- Added new synthethic data set: `house_property`.
    * `import bnlearn as bn`
    * `DAG = bn.fetch(name='house_property')`
    * `df = bn.fetch(name='house_property', as_dataframe=True, n=1000, seed=42, noise='uniform')`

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
