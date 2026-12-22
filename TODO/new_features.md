# What bnlearn can take from pybnlearn

Dec 22, 2026 · @Erdo

About 20 features are worth adding to bnlearn. The code itself cannot be copied: pybnlearn is GPL and bnlearn is MIT. Each feature is therefore either a wrapper around pgmpy, which is MIT and already a dependency, or a new implementation from the published method.

The strongest candidates are bootstrap edge strength with an averaged network, edge strength conditioned on the other parents, cross-validation, and counterfactuals for continuous data.

## License

| Package | License | Can its code go into bnlearn? |
| --- | --- | --- |
| [bnlearn (Python)](https://github.com/erdogant/bnlearn) | MIT | This is the target |
| [pybnlearn](https://github.com/tomtomtom1007/pybnlearn) | GPL-3.0-or-later | No, unless bnlearn is released under the GPL |
| [R bnlearn](https://www.bnlearn.com/) | GPL-2 or GPL-3 | No, for the same reason |
| [pgmpy 1.1.2](https://pypi.org/project/pgmpy/) | MIT | Yes |

pybnlearn is mostly the original R package’s C code with a Python layer on top, so translating its files is also copying. Methods and formulas are free to use: work from the papers, and compare results against R as an outside check. This is a practical reading of the licenses, not legal advice.

## How to read the tables

- **Yes**: pybnlearn supports this data type and has tests against R for it.
- **Untested**: the code appears to accept this data type, but I found no test for it.
- **No**: not supported, or the method does not apply.
- **Effort** is my estimate. Small is a wrapper or a local change, medium is a new module, and large is a new algorithm family.

## Structure learning

| Feature | Discrete | Continuous | Mixed | bnlearn today | How to add it | Effort |
| --- | --- | --- | --- | --- | --- | --- |
| **Bootstrap edge strength and averaged network** (`boot_strength`, `averaged_network`) | Yes | Yes | Untested | `plot_stability` compares runs with a known true network; nothing works without one | New: loop over `structure_learning.fit` | Medium |
| **Edge strength given the other parents** (`arc_strength`) | Yes | Yes | Untested, by score | `independence_test` tests each pair with no conditioning set | Pass the other parents to the existing tests, or wrap pgmpy `DAG.edge_strength` | Small |
| **Cross-validation of a network or a method** (`bn_cv`) | Yes | Yes | Untested | None | New | Medium |
| **Hybrid search** (`mmhc`, `h2pc`, `rsmax2`) | Yes | Yes | Untested | Only `skeleton='hnet'` with hill climbing | MMHC for discrete data: wrap pgmpy `MmhcEstimator`. The rest is new | Small to medium |
| **Markov blanket methods** (`gs`, `iamb`, `inter_iamb`, `iamb_fdr`, `mmpc`, `si_hiton_pc`, `hpc`) | Yes | Yes | Untested | PC only | New. Start with IAMB and one local search for a single target variable | Large |
| **Full tabu search and random restarts** (`tabu`, `hc(restart=…)`) | Yes | Yes | Yes for tabu | Hill climbing keeps a tabu list but stops at the first local optimum | New search loop on the current scores | Medium |
| **PC on mixed data** | No | No | Untested | The default test is chi-square for every data type | Use pgmpy’s `pillai` test, which supports mixed data. The PC class bnlearn imports needs the xgboost package for it | Small |
| **More scores**: `fnml`, `qnml`, `bdj`, `ebic` | Yes | `ebic-g`, `bge` | `ebic-cg` | BIC, AIC, K2, BDeu, BDs, and Gaussian and mixed BIC and AIC | New. Start with eBIC and BGe | Small per score |
| **Prior beliefs on edges** (`vsp`, `marginal`, `cs`) | Yes | BGe only | No | Edges can be forced or forbidden, not made more likely | New, through pgmpy’s structure prior hook | Medium |
| **Blacklist from time order or tiers** (`tiers2blacklist`) | Yes | Yes | Yes | Lists are typed by hand | New helper that returns a `black_list` | Small |
| **ARACNE** | Yes | Yes | No | None | New | Small |

## Parameter learning

| Feature | Discrete | Continuous | Mixed | bnlearn today | How to add it | Effort |
| --- | --- | --- | --- | --- | --- | --- |
| **Fill missing values using the network** (`impute`) | Yes | Yes | Untested, no exact method | KNN and MICE, which ignore the network | New, on top of the current inference | Medium |
| **Learn with hidden variables or gaps** (`structural_em`) | Yes | Yes | Untested | Structure learning stops on missing values | Parameters for discrete data: wrap pgmpy `ExpectationMaximization`. Structure: new | Small, then large |
| **Set continuous or mixed parameters by hand** (`custom_fit`) | Yes | Yes | Yes | `make_DAG` takes tables for discrete nodes | New input path for coefficients and standard deviations | Medium |
| **Warn about parameters the data cannot support** (`identifiable`, `singular`) | Yes | Untested | Untested | No such check | New | Small |

## Inference

| Feature | Discrete | Continuous | Mixed | bnlearn today | How to add it | Effort |
| --- | --- | --- | --- | --- | --- | --- |
| **Uncertainty on continuous queries** (`query`) | No | Yes | No | Continuous networks return the mean only | Wrap pgmpy `predict_probability`, which also returns the covariance | Small |
| **Counterfactuals** (`twin`, `counterfactual`) | Graph only | Yes | Graph only | `do` interventions, but no counterfactuals | New. pgmpy has none | Medium |
| **Probability of an event or range**, such as P(X > 5 given Y) (`cpquery`) | Yes | Yes | Untested | Mixed models already draw weighted samples, but only return means and tables | New, reusing those samples | Small to medium |
| **Predict a continuous variable for every row** (`predict`) | Not needed | Yes | Untested | `bn.predict` expects discrete outcomes | Discrete targets already work. New path for numeric ones | Small |
| **Is X independent of Y given Z in this graph?** (`dsep`) | Yes | Yes | Yes | Not exposed | Wrap pgmpy `is_dconnected` | Small |

## Data preparation, comparison and export

| Feature | Data type | bnlearn today | How to add it | Effort |
| --- | --- | --- | --- | --- |
| Hartemink, quantile and interval discretization | Continuous to discrete | One supervised method that needs the edges first | New. Quantile and interval are a few lines with pandas | Small to medium |
| Remove near-duplicate columns (`dedup`) | Continuous | None | New | Small |
| Network distance: SHD and SID | All | Confusion matrix in `bn.compare` | SHD: wrap pgmpy. SID: new | Small, then medium |
| Equivalence class of a network (CPDAG) | All | Only as a by-product of PC | Wrap pgmpy `to_pdag` | Small |
| Write BIF and NET files | Discrete | Reads BIF only | Wrap pgmpy’s writers | Small |

## Best picks per data type

- **Discrete:** bootstrap edge strength, conditional edge strength, MMHC, and writing BIF files.
- **Continuous:** uncertainty on queries, counterfactuals, row-wise prediction, and the BGe score.
- **Mixed:** PC with the `pillai` test, then bootstrap edge strength. pybnlearn is weakest here: its tests on mixed data cover hill climbing, tabu, fitting and sampling. bnlearn already goes further, with `do` queries and discrete nodes that have continuous parents.

## Not worth taking

- **LiNGAM:** bnlearn already has Direct and ICA LiNGAM. By its own account, pybnlearn’s version keeps extra edges in two of eight test cases.
- **`do` interventions, naive Bayes, TAN, Chow-Liu and exact discrete inference:** bnlearn already has them.
- **`fast_iamb`:** the R package has deprecated it and plans to remove it in 2027.

## Suggested order

1. Edge strength given the other parents, and uncertainty on continuous queries. Both are small and improve existing results.
2. PC on mixed data, MMHC, SHD, d-separation and BIF export, all through pgmpy.
3. Bootstrap edge strength with an averaged network, then cross-validation.
4. Counterfactuals for continuous data.

## Three issues found in bnlearn

- `structure_scores(model, df, scoring_method='bic-g')` ignores the requested score and computes the discrete ones. The last `else` overwrites the argument.
- `default_ci_test` in `utils.py` would choose a Pearson test for continuous data, but nothing calls it. PC therefore uses chi-square on continuous data unless the user changes it.
- The package description lists MMHC, but `structure_learning.fit` does not accept it.

## Basis

This comes from reading the source of bnlearn 1.3.4 (commit d77acb4), pybnlearn 0.1.0a1 (commit ab8d72d) and pgmpy 1.1.2. None of the packages was run. pybnlearn is an alpha release, and its claim of matching R is its own.
