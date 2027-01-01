# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- `boot_strength` and `averaged_network`: bootstrap the strength and direction of the edges, and create a network with the stable edges.
- `arc_strength`: strength of every edge given the other parents, with a conditional independence test or a score.
- PC on mixed data, with the new conditional independence test `mixed`.
- Structure scores `ebic`, `bdj`, `fnml`, `qnml` (discrete) and `ebic-g` (continuous).
- `tiers2blacklist`: create a black list from the order in time of the variables.
- `bn_cv`: cross-validation of a network or a structure learning method.
- Prior beliefs on edges in structure learning with `prior` (`'cs'`, `'vsp'`, `'marginal'`) and `prior_beta` (#106).
- Hybrid structure learning with `methodtype='mmhc'`, `'h2pc'` and `'rsmax2'`, and `skeleton='mmpc'`, `'hpc'` and `'pc'`.
- Tabu search with `methodtype='tabu'`: hill climbing that continues after a local optimum.
- Documentation page for mixed data.
- `shd`: structural Hamming distance between two networks.
- `cpdag`: equivalence class of a network, with the edges for which the direction can be learned from data.
- `export_model`: write a discrete network to a BIF or NET file.
- `impute.network`: fill missing values with the network, for discrete, continuous and mixed data.
- `structural_em`: learn a network from data with missing values or hidden variables.
- `impute.network` with `method='sample'`: draw the missing values from their distribution, instead of the best single estimate.
- `make_DAG` with a dictionary for `CPD`: set the parameters of continuous and mixed networks by hand.
- `structure_learning.fit` with `restart`: repeat the search after random changes, for `hc`, `tabu` and the hybrid methods.
- Structure scores `bge` (continuous) and `ebic-cg` (mixed).
- `discretize` with `method='quantile'`, `'interval'` and `'hartemink'`, which do not require a network.
- `sid`: structural intervention distance, the number of causal effects that would be wrong with a learned network.
- Structure score `bhd` (Bayesian Hierarchical Dirichlet) with the parameter `group`: learn one network from related data sets, such as hospitals (#95).
- `dedup`: remove columns that are almost identical.
- `check_parameters`: find the parameters that the data can not support. `parameter_learning.fit` gives a warning for these.

### Changed
- PC (`methodtype='pc'`) uses the `mixed` test by default when discrete and continuous variables are combined. It used chi-square before.
- PC (`methodtype='pc'`) uses the Pearson correlation test by default when all variables are continuous. It used chi-square before. Set `params_pc={'ci_test': 'chi_square'}` for the previous behavior.
- `structure_scores` raises a `ValueError` for an unknown `scoring_method`.
- The structure scores and hill climbing use `pgmpy.structure_score` and `pgmpy.causal_discovery`, because the versions in `pgmpy.estimators` are deprecated. The learned networks are the same. `local_score` of a score from `SetScoringType` needs the parents as a tuple instead of a list, and `hc` and `tabu` need at least two rows.

### Fixed
- `adjmat2dict`, `topological_sort`, `to_undirected` and Graphviz plots use the correct targets when adjacency matrix columns are in a different order from the rows.
- `inference.fit` and `query2df` keep grouping columns on pandas 3, and `query2df` also applies `groupby` when `variables` is omitted.
- `compare` and `plot_stability` count edges with a negative coefficient as edges. They were ignored before.
- `predict` returns unconditional predictions when the input has no evidence columns, including when all columns are targets.
- The Conditional Gaussian scores (`bic-cg`, `aic-cg`, `loglik-cg`) were wrong for continuous variables with large values or outliers. They do not depend on the unit of the variables anymore.
- The Conditional Gaussian scores handle categories that are stored as integers or booleans as discrete, in the same way as parameter learning. They were handled as continuous before.
- The Conditional Gaussian scores do not favor parents that split the data into small groups in which a continuous variable is constant.
- The Conditional Gaussian scores score a discrete variable with continuous parents with a logistic regression, as in parameter learning. Before, continuous variables with two or more peaks resulted in many false edges, in particular with `hc` and `tabu`.
- `CITests.pearsonr` includes an intercept and the correct degrees of freedom when conditioning on other variables.
- `structure_scores` returns only the scores requested with `scoring_method`. It always returned the four discrete scores before.
- `parameter_learning.fit` stores the Gaussian structure scores for continuous data. It stored the discrete scores before.
- `parameter_learning.fit` learns the tables of a Dynamic Bayesian Network from the data. The data was ignored before, without an error. The columns of the dataframe must be named (variable, time slice), with at least two time slices; other data raises a `ValueError`.
- `parameter_learning.fit` keeps the edges of a mixed network with a coefficient below 1e-6, for example of a variable with large values such as revenue, and uses `min_abs_weight` for mixed networks. These edges were missing in `model_edges`, `adjmat`, the structure scores and the plot before.
- The `start_dag` of `structure_learning.fit` is not changed by hill climbing anymore.
- `to_bayesiannetwork` and `to_undirected` keep all edges of an adjacency matrix with weights, such as the output of LiNGAM. Edges with a weight below 1 were removed before.
- `import bnlearn` does not show the `FutureWarning` about `pgmpy.estimators.StructureScore` anymore, which pgmpy gives by itself.
- `impute.knn` and `impute.mice` keep the index of the data. The categories were put in the wrong rows before if the index was not 0, 1, 2, ..., for example after sorting or filtering.
- `impute.knn` and `impute.mice` do not change the input data anymore, and also impute text columns that are not in `string_columns` with pandas 2, where the missing values became the text `nan` or `None`. Rows for which the 20 nearest rows have no category either do not raise an `IndexError` anymore.
- `impute.network` leaves a missing discrete value missing, with a warning, if every state has probability zero given the observed values in the row. In some of these rows, a state was filled in before. Rows in which a continuous variable plays a role in the imputation do not change.
- `discretize` with `method='bayesian'` does not change the input data anymore, and returns the discrete columns with their own states. Columns with text or categories were replaced by numbers before, in both the input and the output.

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
