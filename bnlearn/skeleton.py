"""Skeletons (undirected graphs) that are learned with conditional independence tests, to limit the search space of hill climbing."""
# ------------------------------------
# Name        : skeleton.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import itertools
import logging
logger = logging.getLogger("bnlearn")

import pandas as pd

from bnlearn.CITests import run_test

# Largest number of variables to condition on. Tests with more variables have little power.
_MAX_CONDITION = 3


def learn_skeleton(df, method, ci_test, alpha=0.05):
    """Learn which variables can be connected.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    method : str
        'mmpc' : Max-Min Parents and Children [1]
        'hpc' : Hybrid Parents and Children [2]
        'pc' : First part of the PC algorithm
    ci_test : str
        Name of a conditional independence test in bnlearn.CITests.
    alpha : float
        Significance level.

    Returns
    -------
    dict with keys:
        'edges' : list of undirected edges as (source, target) with source before target in the column order.
        'adjmat' : Symmetric boolean adjacency matrix.

    References
    ----------
        * [1] Tsamardinos et al, The max-min hill-climbing Bayesian network structure learning algorithm, Machine Learning, 2006
        * [2] Gasse et al, A hybrid algorithm for Bayesian network structure learning with application to multi-label learning, Expert Systems with Applications, 2014

    """
    cols = list(df.columns)
    if method == 'pc':
        from pgmpy.estimators import PC
        from bnlearn import CITests
        test = CITests.mixed if ci_test == 'mixed' else ci_test
        graph, _ = PC(df).estimate(variant='stable', ci_test=test, significance_level=alpha, return_type='skeleton', show_progress=False)
        neighbors = {t: set(graph.neighbors(t)) for t in cols}
    else:
        tests = _Tests(df, ci_test, alpha)
        neighbors = {t: set({'mmpc': _mmpc, 'hpc': _hpc}[method](t, cols, tests)) for t in cols}

    # Two variables are connected only if they are found in both directions
    edges = [(i, j) for i, j in itertools.combinations(cols, 2) if j in neighbors[i] and i in neighbors[j]]
    adjmat = pd.DataFrame(False, index=pd.Index(cols, name='source'), columns=pd.Index(cols, name='target'))
    for i, j in edges:
        adjmat.loc[i, j] = adjmat.loc[j, i] = True
    logger.info('Skeleton [%s] contains [%d] edges.' % (method, len(edges)))
    return {'edges': edges, 'adjmat': adjmat}


class _Tests:
    """Conditional independence tests that remember their results."""

    def __init__(self, df, ci_test, alpha):
        self.df, self.ci_test, self.alpha, self.cache = df, ci_test, alpha, {}

    def association(self, x, y, z=()):
        """(p-value, -statistic). A smaller value is a stronger association; the statistic orders p-values of zero."""
        key = (frozenset((x, y)), frozenset(z))
        if key not in self.cache:
            x, y = sorted((x, y))
            stat, p_value, _ = run_test(self.ci_test, x, y, sorted(z), self.df)
            self.cache[key] = (p_value, -abs(stat))
        return self.cache[key]

    def independent(self, x, y, z=()):
        return self.association(x, y, z)[0] > self.alpha


def _subsets(items, size=_MAX_CONDITION):
    return itertools.chain.from_iterable(itertools.combinations(items, k) for k in range(min(size, len(items)) + 1))


def _separable(tests, target, x, others):
    """True if target and x are independent given any subset of others."""
    return any(tests.independent(target, x, z) for z in _subsets(others))


# %% MMPC
def _mmpc(target, cols, tests):
    """Candidate parents and children of the target with Max-Min Parents and Children."""
    found = []
    # Weakest association of every candidate with the target, given any subset of the variables found so far.
    weakest = {x: tests.association(target, x) for x in cols if x != target}
    while True:
        weakest = {x: a for x, a in weakest.items() if a[0] <= tests.alpha}
        if not weakest: break
        best = min(weakest, key=lambda x: weakest[x])
        del weakest[best]
        # Only the subsets that contain the new variable are not tested yet.
        for x in weakest:
            for z in _subsets(found, _MAX_CONDITION - 1):
                weakest[x] = max(weakest[x], tests.association(target, x, z + (best,)))
                if weakest[x][0] > tests.alpha: break
        found.append(best)
    # Remove false positives
    for x in list(found):
        if _separable(tests, target, x, [v for v in found if v != x]): found.remove(x)
    return found


# %% HPC
def _hpc(target, cols, tests):
    """Candidate parents and children of the target with Hybrid Parents and Children."""
    others = [x for x in cols if x != target]
    # Superset of the parents and children: keep everything that can not be separated by at most one variable.
    separator = {x: () for x in others if tests.independent(target, x)}
    superset = [x for x in others if x not in separator]
    for x in list(superset):
        for z in [v for v in superset if v != x]:
            if tests.independent(target, x, (z,)):
                separator[x] = (z,)
                superset.remove(x)
                break
    # Superset of the spouses: becomes dependent by adding a common child.
    spouses = set()
    for x in superset:
        candidates = [y for y in separator if x not in separator[y] and not tests.independent(target, y, separator[y] + (x,))]
        for y in list(candidates):
            if any(tests.independent(target, y, (x, z)) for z in candidates if z != y): candidates.remove(y)
        spouses.update(candidates)

    space = [target] + superset + [y for y in others if y in spouses]
    found = _iapc_fdr(target, space, tests)
    # Decrease the number of false negatives: also accept if the target is found from the other side.
    return found + [x for x in superset if x not in found and target in _iapc_fdr(x, space, tests)]


def _iapc_fdr(target, space, tests):
    """Parents and children from the Markov blanket, with the false discovery rate controlled (Benjamini-Hochberg)."""
    candidates = [x for x in space if x != target]
    blanket, seen = frozenset(), set()
    while candidates and blanket not in seen:
        seen.add(blanket)
        association = {x: tests.association(target, x, blanket - {x}) for x in candidates}
        ordered = sorted(candidates, key=lambda x: association[x])
        passed = [i for i, x in enumerate(ordered) if association[x][0] <= tests.alpha * (i + 1) / len(ordered)]
        significant = ordered[:passed[-1] + 1] if passed else []
        remove = [x for x in reversed(ordered) if x in blanket and x not in significant]
        add = [x for x in significant if x not in blanket]
        if remove: blanket = blanket - {remove[0]}
        elif add: blanket = blanket | {add[0]}
        else: break
    # The spouses are in the blanket but are not connected with the target.
    blanket = [x for x in candidates if x in blanket]
    return [x for x in blanket if not _separable(tests, target, x, [v for v in blanket if v != x])]
