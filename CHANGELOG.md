# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Changed
- PC (`methodtype='pc'`) uses the Pearson correlation test by default when all variables are continuous. It used chi-square before. Set `params_pc={'ci_test': 'chi_square'}` for the previous behavior.
- `structure_scores` raises a `ValueError` for an unknown `scoring_method`.

### Fixed
- `structure_scores` returns only the scores requested with `scoring_method`. It always returned the four discrete scores before.
- `parameter_learning.fit` stores the Gaussian structure scores for continuous data. It stored the discrete scores before.
- The package description no longer lists MMHC, which is not implemented.

## [1.3.4] - 21-12-2026

### Added
- Added support for `methodtype='mle'` in parameter learning.
- Added `params_mermaid={'direction': ...}` support to control Mermaid flow direction (`TB`, `LR`, `RL`, `BT`).

### Changed
- Hill-climb candidate operations are now deterministically ordered, improving reproducibility across different `PYTHONHASHSEED` values.
- Updated package version to `1.3.4`.

### Fixed
- Fixed noisy output handling so `verbose=0` is consistently quiet for inference and sampling paths.
- Fixed linear-Gaussian inference behavior for queries without evidence by returning the expected mean.
- Fixed mixed-type prediction robustness for datasets containing both numeric and string-valued evidence columns.
- Fixed CG parameter-learning behavior for `discrete_method='ml'`.
- Fixed parameter-learning mutability behavior so models are not modified in place unless `inplace=True` is explicitly set.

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
