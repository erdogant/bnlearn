"""Structure learning. Given a set of data samples, estimate a DAG that captures the dependencies between the variables."""
# ------------------------------------
# Name        : structure_learning.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

# %% Libraries
import logging
logger = logging.getLogger("bnlearn")

import itertools
from collections import deque
from functools import lru_cache
import networkx as nx
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, logsumexp, multigammaln, polygamma, softmax
import matplotlib.pyplot as plt

from pgmpy.estimators import TreeSearch
from pgmpy.structure_score import AIC, BDeu, BDs, BIC, K2, BaseStructureScore, LogLikelihoodCondGauss, AICCondGauss, BICCondGauss
from pgmpy.utils import get_state_counts
from pgmpy.base import DAG
from pgmpy.causal_discovery import ExpertKnowledge, HillClimbSearch as _PgmpyHillClimbSearch
from pgmpy.models import NaiveBayes
# from pgmpy import causal_discovery
from pgmpy.estimators import PC as ConstraintBasedEstimator

import lingam
import bnlearn as bn
from bnlearn.CITests import mixed, _logistic_loglik
from bnlearn.skeleton import learn_skeleton

# Hybrid methods and the skeleton that they use
_HYBRID_METHODS = {'mmhc': 'mmpc', 'h2pc': 'hpc', 'rsmax2': 'pc'}



class HillClimbSearch(_PgmpyHillClimbSearch):
    """pgmpy HillClimbSearch with a fixed order of the candidate operations.

    pgmpy builds the candidate edges as a ``set`` of tuples of strings. The iteration order of such a set changes
    with the hash seed of the Python session (``PYTHONHASHSEED``), and when two operations have exactly the same
    score the first one in that order wins. Two sessions on the same data could therefore return different graphs
    (for example the correct graph in one session and a graph with extra edges in the next). The operations are
    sorted here by the position of the columns in the DataFrame, so that the same data, scoring type and settings
    return the same graph in every session.
    """

    def _legal_operations_dag(self, **kwargs):
        pos = {v: i for i, v in enumerate(self.variables_)}
        kind = {'+': 0, '-': 1, 'flip': 2}
        ops = list(super()._legal_operations_dag(**kwargs))
        ops.sort(key=lambda t: (kind[t[0][0]], pos[t[0][1][0]], pos[t[0][1][1]]))
        return iter(ops)


class TabuSearch(HillClimbSearch):
    """Hill climbing that continues after a local optimum, by moving to the best network that was not visited recently.

    The last ``tabu_length`` networks can not be visited again. The search stops after ``tabu_length`` steps in a row
    without a better network, and returns the best network of the entire search.
    """

    def _fit(self, X):
        # Start with the network of hill climbing. The score can therefore not be lower than that of hill climbing.
        current = nx.DiGraph(super()._fit(X).causal_graph_)
        nodes = self.variables_
        expert_knowledge = self.expert_knowledge or ExpertKnowledge()
        forbidden, required = expert_knowledge.forbidden_edges, expert_knowledge.required_edges
        max_indegree = len(nodes) if self.max_indegree is None else self.max_indegree

        @lru_cache(maxsize=None)
        def local_score(node, parents):
            # Always the same order of the parents, so that rounding does not depend on the order of the steps
            return self.scoring_method.local_score(node, tuple(n for n in nodes if n in parents))

        def gains(node):
            """Gain in score by adding or removing each parent of the node."""
            parents = frozenset(current.predecessors(node))
            return {p: local_score(node, parents ^ {p}) - local_score(node, parents) for p in nodes if p != node}

        gain = {node: gains(node) for node in nodes}
        best_edges, n_no_gain = frozenset(current.edges()), 0
        visited = deque([best_edges], maxlen=self.tabu_length)
        total = best_total = 0.0
        for _ in range(int(self.max_iter)):
            step = self._best_step(current, gain, visited, forbidden, required, max_indegree)
            if step is None: break
            delta, edges, changed = step
            total += delta
            current.clear_edges()
            current.add_edges_from(edges)
            for node in changed: gain[node] = gains(node)
            visited.append(edges)
            if total > best_total + self.epsilon:
                best_total, best_edges, n_no_gain = total, edges, 0
            else:
                n_no_gain += 1
                if n_no_gain >= self.tabu_length: break

        dag = DAG()
        dag.add_nodes_from(nodes)
        # Always the same order of the edges
        dag.add_edges_from([edge for edge in itertools.permutations(nodes, 2) if edge in best_edges])
        self.causal_graph_ = dag
        return self

    def _best_step(self, current, gain, visited, forbidden, required, max_indegree):
        """Best allowed step to a network that is not visited: (gain, edges, changed nodes). None if there is no step."""
        nodes = self.variables_
        reachable = {node: nx.descendants(current, node) for node in nodes}
        n_parents = dict(current.in_degree())
        steps = []
        for i, j in itertools.permutations(nodes, 2):
            if not (current.has_edge(i, j) or i in reachable[j] or (i, j) in forbidden or n_parents[j] >= max_indegree):
                steps.append((gain[j][i], {(i, j)}, set(), (j,)))
        removable = [(i, j) for i in nodes for j in nodes if current.has_edge(i, j) and (i, j) not in required]
        for i, j in removable:
            steps.append((gain[j][i], set(), {(i, j)}, (j,)))
        for i, j in removable:
            # The reversed edge creates a cycle if there is another path from i to j
            if not ((j, i) in forbidden or n_parents[i] >= max_indegree or any(j in reachable[c] for c in current.successors(i))):
                steps.append((gain[j][i] + gain[i][j], {(j, i)}, {(i, j)}, (i, j)))
        # Rounded, so that steps with an equal gain keep the order of the variables
        steps.sort(key=lambda step: -round(step[0], 6))
        edges = frozenset(current.edges())
        for delta, add, remove, changed in steps:
            new = (edges - remove) | add
            if new not in visited: return delta, new, changed
        return None


# %% Gaussian scoring methods
class LogLikelihoodGauss(BaseStructureScore):
    """Multivariate Gaussian log-likelihood score for continuous data.

    Each node is modelled by a linear Gaussian regression on its parents. The
    total DAG score is decomposable into the sum of the local node scores, which
    makes this class compatible with pgmpy's HillClimbSearch.

    Notes
    -----
    Higher scores are better. Missing and infinite values are not supported.
    """

    def __init__(self, data, variance_floor=1e-12, **kwargs):
        if not isinstance(data, pd.DataFrame):
            raise TypeError('[bnlearn] >Gaussian scores require a pandas DataFrame.')
        if data.shape[0] == 0:
            raise ValueError('[bnlearn] >Gaussian scores require at least one sample.')

        non_numeric = [col for col in data.columns if not pd.api.types.is_numeric_dtype(data[col])]
        if len(non_numeric) > 0:
            raise ValueError('[bnlearn] >Gaussian scores require numeric columns. Non-numeric columns: %s' % non_numeric)

        values = data.to_numpy(dtype=float, copy=False)
        if not np.all(np.isfinite(values)):
            raise ValueError('[bnlearn] >Gaussian scores do not support missing or infinite values.')

        if variance_floor <= 0:
            raise ValueError('[bnlearn] >variance_floor must be larger than zero.')

        super().__init__(data, **kwargs)
        self.variance_floor = float(variance_floor)
        self._gaussian_score_cache = {}

    def _local_log_likelihood(self, variable, parents):
        parents = tuple(sorted(parents))
        cache_key = (variable, parents)
        if cache_key in self._gaussian_score_cache:
            return self._gaussian_score_cache[cache_key]

        y = self.data[variable].to_numpy(dtype=float, copy=False)
        n_samples = y.shape[0]

        if len(parents) == 0:
            residuals = y - np.mean(y)
        else:
            X = self.data.loc[:, list(parents)].to_numpy(dtype=float, copy=False)
            design = np.column_stack((np.ones(n_samples, dtype=float), X))
            coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
            residuals = y - np.dot(design, coefficients)

        rss = float(np.dot(residuals, residuals))
        variance = max(rss / n_samples, self.variance_floor)
        score = -0.5 * n_samples * (np.log(2.0 * np.pi) + 1.0 + np.log(variance))
        score = float(score)
        self._gaussian_score_cache[cache_key] = score
        return score

    def local_score(self, variable, parents):
        """Return the local Gaussian log-likelihood for one node family."""
        return self._local_log_likelihood(variable, parents)


class AICGauss(LogLikelihoodGauss):
    """Gaussian AIC score using the higher-is-better convention."""

    def local_score(self, variable, parents):
        parents = tuple(parents)
        n_parameters = len(parents) + 2  # intercept, coefficients, variance
        return self._local_log_likelihood(variable, parents) - n_parameters


class BICGauss(LogLikelihoodGauss):
    """Gaussian BIC score using the higher-is-better convention."""

    def local_score(self, variable, parents):
        parents = tuple(parents)
        n_parameters = len(parents) + 2  # intercept, coefficients, variance
        return self._local_log_likelihood(variable, parents) - 0.5 * n_parameters * np.log(self.data.shape[0])


class EBICGauss(BICGauss):
    """Gaussian extended BIC: the BIC minus gamma * (number of parents) * log(number of variables). gamma=0 is the BIC."""

    def __init__(self, data, gamma=0.5, **kwargs):
        super().__init__(data, **kwargs)
        self.gamma = gamma

    def local_score(self, variable, parents):
        return super().local_score(variable, parents) - self.gamma * len(parents) * np.log(self.data.shape[1])


class BGe(LogLikelihoodGauss):
    """Bayesian Gaussian equivalent score: the log marginal likelihood of a linear Gaussian network.

    The parameters are integrated out with a normal-Wishart prior. The variances of the data are used for the scale of the
    prior, so that the score does not depend on the units of the variables. The score is score equivalent.

    Parameters
    ----------
    iss_mu : float, (default: 1)
        Imaginary sample size of the prior for the mean.
    iss_w : float, (default: number of variables + 2)
        Imaginary sample size of the prior for the covariance matrix. Must be larger than the number of variables + 1.

    References
    ----------
        * Geiger and Heckerman, Parameter priors for directed acyclic graphical models and the characterization of several probability distributions, The Annals of Statistics, 2002
        * Kuipers, Moffa and Heckerman, Addendum on the scoring of Gaussian directed acyclic graphical models, The Annals of Statistics, 2014
    """

    def __init__(self, data, iss_mu=1, iss_w=None, **kwargs):
        super().__init__(data, **kwargs)
        n, p = data.shape
        if iss_w is None: iss_w = p + 2
        if iss_mu <= 0 or iss_w <= p + 1:
            raise ValueError('[bnlearn] >bge requires iss_mu > 0 and iss_w > %d (number of variables + 1).' % (p + 1))
        self.iss_mu, self.iss_w = iss_mu, iss_w
        # Computed on standardized variables. The last term in _marginal converts to the original units.
        X = data.to_numpy(dtype=float)
        std = X.std(axis=0)
        std[std == 0] = 1.0
        X = (X - X.mean(axis=0)) / std
        self._log_std = np.log(std)
        self._log_t = np.log(iss_mu * (iss_w - p - 1) / (iss_mu + 1))
        # The prior mean is the mean of the data
        self._R = np.exp(self._log_t) * np.eye(p) + X.T @ X
        self._position = {col: i for i, col in enumerate(data.columns)}

    def _marginal(self, variables):
        """Log marginal likelihood of a complete network of these variables."""
        idx = sorted(self._position[v] for v in variables)
        k, (n, p) = len(idx), self.data.shape
        if k == 0: return 0.0
        prior, posterior = self.iss_w - p + k, n + self.iss_w - p + k
        out = 0.5 * k * np.log(self.iss_mu / (n + self.iss_mu)) - 0.5 * k * n * np.log(np.pi)
        out += multigammaln(posterior / 2, k) - multigammaln(prior / 2, k)
        out += 0.5 * prior * k * self._log_t - 0.5 * posterior * np.linalg.slogdet(self._R[np.ix_(idx, idx)])[1]
        return float(out - n * self._log_std[idx].sum())

    def local_score(self, variable, parents):
        return self._marginal([variable, *parents]) - self._marginal(parents)


# %% Conditional Gaussian scoring methods
class _CondGaussLikelihood:
    """Log-likelihood for the Conditional Gaussian scores of pgmpy that does not depend on the scale of the variables.

    pgmpy computes densities, and replaces the densities of the continuous parents that are below 1e-8. Densities become
    that small by large values (such as weight in grams) or by outliers, and the score is then wrong. The same
    log-likelihood is computed here with the log of the density, on standardized variables.

    The log-likelihood of a continuous node given its parents is the joint log-likelihood of the node and its parents, minus that of the parents.

    A discrete node with continuous parents is scored with a logistic regression for each configuration of its discrete
    parents, the same model as in parameter learning. pgmpy also uses the joint log-likelihood here. This compares the
    parents with one Gaussian distribution, and when a parent has two peaks, every related discrete node gets a better
    score than a probability can have. That resulted in many false edges.
    """

    def __init__(self, data, **kwargs):
        # pgmpy handles every numeric column as continuous, also categories that are stored as numbers
        discrete = bn.utils.infer_data_type(data)['discrete']
        super().__init__(data.astype({col: 'category' for col in discrete}), **kwargs)
        continuous = [col for col in self.data.columns if self.dtypes[col] == 'N']
        values = self.data[continuous].astype(float)
        std = values.std().replace(0, 1.0).fillna(1.0)
        self._standardized = (values - values.mean()) / std
        self._log_std = np.log(std)
        self._joint_cache = {}

    def _joint(self, variables):
        key = frozenset(variables)
        if key in self._joint_cache: return self._joint_cache[key]
        continuous = [v for v in self._standardized.columns if v in key]
        discrete = [v for v in self.data.columns if v in key and v not in continuous]
        X = self._standardized[continuous].to_numpy()
        groups = self.data.groupby(discrete, observed=True).indices.values() if discrete else [np.arange(len(X))]
        # The last term converts the density of the standardized values into the density of the original values
        loglik = sum(self._group_loglik(X[idx]) + len(idx) * np.log(len(idx) / len(X)) for idx in groups) - len(X) * self._log_std[continuous].sum()
        self._joint_cache[key] = float(loglik)
        return self._joint_cache[key]

    @staticmethod
    def _group_loglik(X):
        n, k = X.shape
        if k == 0: return 0.0
        scatter = (X - X.mean(axis=0)).T @ (X - X.mean(axis=0))
        # As in pgmpy: the covariance can not be estimated with fewer rows than variables, and is then the identity matrix.
        if n == 1 or n < k: return -0.5 * (n * k * np.log(2 * np.pi) + np.trace(scatter))
        covariance = scatter / (n - 1)
        # The same for a variable that is constant in the group. A variance close to zero has an extremely high density,
        # and the score would then prefer parents that split the data into many small groups.
        constant = np.ptp(X, axis=0) == 0
        covariance[constant, constant] = 1.0
        eigenvalues = np.linalg.eigvalsh(covariance)
        variance = np.maximum(eigenvalues, 1e-8)
        return -0.5 * (n * (k * np.log(2 * np.pi) + np.log(variance).sum()) + (n - 1) * (np.sum(np.maximum(eigenvalues, 0) / variance) - constant.sum()))

    def _log_likelihood(self, variable, parents):
        continuous = [p for p in parents if p in self._standardized.columns]
        if variable in self._standardized.columns or not continuous:
            return self._joint([variable, *parents]) - self._joint(parents)
        discrete = [p for p in parents if p not in continuous]
        X = np.column_stack([np.ones(len(self.data)), self._standardized[continuous].to_numpy()])
        y = self.data[variable].to_numpy()
        groups = self.data.groupby(discrete, observed=True).indices.values() if discrete else [np.arange(len(X))]
        # The log-likelihood is zero in a group with one state
        return float(sum(_logistic_loglik(X[idx], y[idx]) for idx in groups if len(pd.unique(y[idx])) > 1))

    def _get_num_parameters(self, variable, parents):
        n_continuous = sum(p in self._standardized.columns for p in parents)
        if variable in self._standardized.columns or n_continuous == 0:
            return super()._get_num_parameters(variable, parents)
        # Intercept and coefficients of the logistic regressions
        return self._cat_parents_product(parents) * (self.data[variable].nunique() - 1) * (n_continuous + 1)


class LogLikelihoodCG(_CondGaussLikelihood, LogLikelihoodCondGauss):
    """Conditional Gaussian log-likelihood."""


class AICCG(_CondGaussLikelihood, AICCondGauss):
    """Conditional Gaussian AIC score."""


class BICCG(_CondGaussLikelihood, BICCondGauss):
    """Conditional Gaussian BIC score."""


class EBICCG(BICCG):
    """Conditional Gaussian extended BIC: the BIC minus gamma * (number of parents) * log(number of variables). gamma=0 is the BIC."""

    def __init__(self, data, gamma=0.5, **kwargs):
        super().__init__(data, **kwargs)
        self.gamma = gamma

    def local_score(self, variable, parents):
        return super().local_score(variable, parents) - self.gamma * len(parents) * np.log(self.data.shape[1])


# %% Discrete scoring methods that are not part of pgmpy
class EBIC(BIC):
    """Discrete extended BIC: the BIC minus gamma * (number of parents) * log(number of variables). gamma=0 is the BIC.

    References
    ----------
        * Chen and Chen, Extended Bayesian information criteria for model selection with large model spaces, Biometrika, 2008
        * Foygel and Drton, Extended Bayesian Information Criteria for Gaussian Graphical Models, NIPS, 2010
    """

    def __init__(self, data, gamma=0.5, **kwargs):
        super().__init__(data, **kwargs)
        self.gamma = gamma

    def local_score(self, variable, parents):
        return super().local_score(variable, parents) - self.gamma * len(parents) * np.log(self.data.shape[1])


class BDJ(BaseStructureScore):
    """Bayesian Dirichlet score with Jeffreys prior: every pseudo count is 1/2.

    References
    ----------
        * Suzuki, A theoretical analysis of the BDeu scores in Bayesian network structure learning, Behaviormetrika, 2017
    """

    def local_score(self, variable, parents):
        counts = np.asarray(get_state_counts(self.data, self.state_names, variable, parents, reindex=False), dtype=float)
        n_states = counts.shape[0]
        # Parent configurations that do not occur in the data contribute zero.
        score = np.sum(gammaln(counts + 0.5)) - counts.size * gammaln(0.5)
        score += np.sum(gammaln(n_states / 2) - gammaln(counts.sum(axis=0) + n_states / 2))
        return float(score)


@lru_cache(maxsize=100000)
def _multinomial_regret(n_states, n):
    """Log of the normalizing constant C(n_states, n) of the multinomial NML distribution.

    Exact, using the recurrence C(K+2, n) = C(K+1, n) + n/K * C(K, n). The Szpankowski-Weinberger approximation
    is used above 1000 states (many parent configurations).

    References
    ----------
        * Kontkanen and Myllymaki, A linear-time algorithm for computing the multinomial stochastic complexity, 2007
        * Szpankowski and Weinberger, Minimax pointwise redundancy for memoryless models over large alphabets, 2012
    """
    if n == 0 or n_states == 1:
        return 0.0
    if n_states > 1000:
        a = n_states / n
        ca = 0.5 + 0.5 * np.sqrt(1 + 4 / a)
        return float(n * (np.log(a) + (a + 2) * np.log(ca) - 1 / ca) - 0.5 * np.log(ca + 2 / a))
    # C(2, n) = sum_h binom(n, h) (h/n)^h ((n-h)/n)^(n-h), with 0^0 = 1
    h = np.arange(n + 1)
    xlogx = h * np.log(np.maximum(h, 1) / n)
    previous, current = 0.0, float(logsumexp(gammaln(n + 1) - gammaln(h + 1) - gammaln(n - h + 1) + xlogx + xlogx[::-1]))
    for k in range(1, n_states - 1):
        previous, current = current, float(np.logaddexp(current, np.log(n / k) + previous))
    return current


class FNML(BaseStructureScore):
    """Factorized normalized maximum likelihood score. It has no hyperparameters.

    References
    ----------
        * Silander et al, Factorized Normalized Maximum Likelihood Criterion for Learning Bayesian Network Structures, PGM, 2008
    """

    def local_score(self, variable, parents):
        counts = np.asarray(get_state_counts(self.data, self.state_names, variable, parents, reindex=False), dtype=float)
        n_parents = counts.sum(axis=0)
        loglik = np.sum(counts * (np.log(np.maximum(counts, 1)) - np.log(np.maximum(n_parents, 1))))
        return float(loglik) - self._regret(variable, parents, n_parents)

    def _regret(self, variable, parents, n_parents):
        n_states = len(self.state_names[variable])
        return sum(_multinomial_regret(n_states, int(n)) for n in n_parents)


class QNML(FNML):
    """Quotient normalized maximum likelihood score. It has no hyperparameters and is score equivalent.

    References
    ----------
        * Silander et al, Quotient Normalized Maximum Likelihood Criterion for Learning Bayesian Network Structures, AISTATS, 2018
    """

    def _regret(self, variable, parents, n_parents):
        n_configs = int(np.prod([len(self.state_names[p]) for p in parents], dtype=float))
        n = int(n_parents.sum())
        return _multinomial_regret(n_configs * len(self.state_names[variable]), n) - _multinomial_regret(n_configs, n)


class BHD(BaseStructureScore):
    """Bayesian Hierarchical Dirichlet score, to learn one network from related data sets, such as hospitals or countries.

    The data sets have the same network, but each data set has its own probabilities. The probabilities of the data sets
    share a prior that is estimated from all data sets together. The score is the Bayesian Dirichlet score, summed over
    the data sets, with pseudo counts iss * kappa. Here, kappa are the estimated prior probabilities of the states of the
    variable and its parents.

    Parameters
    ----------
    data : pd.DataFrame
        Discrete data of all data sets together.
    group : str or array-like
        The data set of every row: a column name, which is then not a variable of the network, or one value per row.
    iss : float, (default: 1)
        Imaginary sample size of the prior in every data set. A larger value results in more edges.
    alpha0 : float, (default: 1)
        Pseudo count for every value of kappa.

    References
    ----------
        * Azzimonti, Corani and Scutari, Structure Learning from Related Data Sets with a Hierarchical Bayesian Score, PGM, 2020
    """

    def __init__(self, data, group=None, iss=1, alpha0=1, **kwargs):
        if group is None: raise ValueError('[bnlearn] >scoretype="bhd" requires group: the column with the data set of every row.')
        if iss <= 0 or alpha0 <= 0: raise ValueError('[bnlearn] >bhd requires iss > 0 and alpha0 > 0.')
        if isinstance(group, str):
            if group not in data.columns: raise ValueError('[bnlearn] >group="%s" is not a column in the dataframe.' % (group))
            group, data = data[group], data.drop(columns=group)
        if len(group) != len(data): raise ValueError('[bnlearn] >group requires one value for every row.')
        super().__init__(data, **kwargs)
        self.iss, self.alpha0 = iss, alpha0
        self._group = pd.factorize(np.asarray(group))[0]
        if np.any(self._group < 0): raise ValueError('[bnlearn] >group contains missing values.')
        self._codes = {col: pd.factorize(self.data[col])[0] for col in self.data.columns}

    def _local_score(self, variable, parents):
        # Counts per parent configuration that occurs in the data, state of the variable, and data set
        config = np.zeros(len(self.data), dtype=int)
        for parent in parents:
            config = np.unique(config * len(self.state_names[parent]) + self._codes[parent], return_inverse=True)[1]
        shape = (config.max() + 1, len(self.state_names[variable]), self._group.max() + 1)
        counts = np.bincount(np.ravel_multi_index((config, self._codes[variable], self._group), shape), minlength=np.prod(shape)).reshape(shape)

        # Combinations that never occur have the same kappa, and are estimated together. n_cells also counts these.
        n_cells = np.prod([len(self.state_names[v]) for v in (variable, *parents)], dtype=float)
        observed = counts.sum(axis=2) > 0
        kappa = np.empty(shape[:2])
        kappa[observed], kappa[~observed] = _bhd_kappa(counts[observed], n_cells, self.iss, self.alpha0)

        alpha = self.iss * kappa[:, :, None]
        alpha_config = alpha.sum(axis=1)
        score = np.sum(gammaln(alpha + counts) - gammaln(alpha))
        return float(score + np.sum(gammaln(alpha_config) - gammaln(alpha_config + counts.sum(axis=1))))


def _bhd_kappa(counts, n_cells, iss, alpha0):
    """Estimate the prior probabilities (kappa) that the data sets share, with variational inference.

    The model for the counts of data set f is: a ~ Dirichlet(alpha0), theta_f ~ Dirichlet(iss * a), counts_f ~ Multinomial(theta_f).
    The posterior is approximated with a ~ Dirichlet(tau * kappa) and theta_f ~ Dirichlet(iss * kappa + counts_f).
    kappa and tau maximize the lower bound of the marginal likelihood. The expectation of log(Gamma(iss * a)) has no closed form.
    It is bounded with Jensen's inequality, because log(Gamma(iss * a)) + (1 - iss * a) * log(a) is concave in a.

    Parameters
    ----------
    counts : array with a row for every combination that occurs in the data, and a column for every data set.
    n_cells : number of combinations, including the ones that do not occur.

    Returns
    -------
    kappa for every row in counts, and kappa for every combination that does not occur.
    """
    n_rows, n_groups = counts.shape
    n_empty = n_cells - n_rows
    # One extra row for all combinations that do not occur
    weights = np.append(np.ones(n_rows), n_empty)[:n_rows + (n_empty > 0)]
    counts = np.vstack([counts, np.zeros(n_groups)])[:len(weights)]
    log_weights = np.log(weights)

    def unpack(params):
        return softmax(params[:-1] + log_weights) / weights, np.exp(params[-1])

    def negative_bound(params):
        kappa, tau = unpack(params)
        x, a = tau * kappa, iss * kappa
        e_log = digamma(x) - digamma(tau)
        t = alpha0 - x + n_groups * (1 - a)
        bound = gammaln(x) + t * e_log - n_groups * (gammaln(a) + (1 - a) * np.log(kappa)) + gammaln(a[:, None] + counts).sum(axis=1)
        bound = weights @ bound - gammaln(tau) - n_groups * iss * (n_cells - 1) / tau
        # Gradient for kappa and tau, and then for the parameters of the softmax and log(tau)
        grad = tau * t * polygamma(1, x) - n_groups * iss * e_log + iss * digamma(a[:, None] + counts).sum(axis=1)
        grad -= n_groups * (iss * digamma(a) - iss * np.log(kappa) + (1 - a) / kappa)
        grad_tau = weights @ (t * (kappa * polygamma(1, x) - polygamma(1, tau))) + n_groups * iss * (n_cells - 1) / tau**2
        probability = weights * kappa
        return -bound, -np.append(probability * (grad - probability @ grad), tau * grad_tau)

    start = np.append(np.log(counts.sum(axis=1) + alpha0), np.log(n_cells * alpha0 + n_groups))
    kappa, _ = unpack(minimize(negative_bound, start, jac=True, method='L-BFGS-B', options={'maxiter': 1000, 'ftol': 1e-13, 'gtol': 1e-6}).x)
    return kappa[:n_rows], kappa[-1]


# %% Structure Learning
def fit(df,
        methodtype='hc',
        scoretype='auto',
        black_list=None,
        white_list=None,
        bw_list_method=None,
        max_indegree=None,
        tabu_length=100,
        epsilon=1e-4,
        max_iter=1e6,
        root_node=None,
        start_dag=None,
        class_node=None,
        fixed_edges=None,
        return_all_dags=False,
        params_lingam = {'random_state': None, 'prior_knowledge': None, 'apply_prior_knowledge_softly': False, 'measure': 'pwling'},
        params_pc = {'ci_test': 'auto', 'alpha': 0.05},
        skeleton=None,
        params_hnet = {'alpha': 0.05, 'y_min': 10, 'multtest': 'holm'},
        n_jobs=-1,
        prior=None,
        prior_beta=None,
        restart=0,
        seed=None,
        group=None,
        ):
    """Structure learning fit model.

    Search strategies for structure learning
    The search space of DAGs is super-exponential in the number of variables and the above scoring functions allow for local maxima.

    To learn model structure (a DAG) from a data set, there are three broad techniques:
        1. Score-based structure learning: using scoring functions as defined in scoretype and search strategy as defined in methodtype.
        2. Constraint-based structure learning (PC): Using statistics such as chi-square test for strength of edges prior the modeling.
        3. Hybrid structure learning (The combination of both techniques)

    Score-based Structure Learning
    ------------------------------
    This approach performes model selection as an optimization task. It has two building blocks:
    A scoring function sD:->R that maps models to a numerical score, based on how well they fit to a given data set D.
    A search strategy to traverse the search space of possible models M and select a model with optimal score.
    Commonly used scoring functions to measure the fit between model and data are Bayesian Dirichlet scores such as BDeu or K2 and the Bayesian Information Criterion (BIC, also called MDL).
    BDeu is dependent on an equivalent sample size.

    The BDs score is determined by adjusting certain settings based on the size of the dataset and the observed
    variable counts. This adjustment involves using a value called "equivalent sample size" divided by the number of
    parent configurations with observed variable counts. The score-method evaluates how effectively a model can describe the provided dataset.

    The Direct-LiNGAM method or also named 'direct-lingam' is a semi-parametric approach that assumes a linear relationship among observed variables while ensuring that the error terms follow a non-Gaussian distribution, with the constraint that the graph remains acyclic.
    Or in other words, the lingam-direct method allows you to model continuous and mixed datasets.

    Parameters
    ----------
    df : pd.DataFrame()
        Input dataframe.
    methodtype : str, (default : 'hc')
        String Search strategy for structure_learning.
        # Constraintsearch
        'pc' or 'cs' or 'constraintsearch'
        # Score-Based
        'ex' or 'exhaustivesearch'
        'hc' or 'hillclimbsearch'   default
        'tabu'                      hillclimbsearch that continues after a local optimum. See tabu_length.
        'cl' or 'chow-liu'          requires: <root_node>
        'nb' or 'naivebayes'        requires: <root_node>
        'tan'                       requires: <root_node> and <class_node>
        # Hybrid: hillclimbsearch within a skeleton that is learned with conditional independence tests. See skeleton.
        'mmhc'                      skeleton='mmpc'
        'h2pc'                      skeleton='hpc'
        'rsmax2'                    skeleton of choice (default: 'pc')
        # Score-Based: For continuous and mixed datasets
        'direct-lingam'
        'ica-lingam'
    scoretype : str, (default : 'bic')
        Scoring function for the search spaces.
            * 'bic'        (discrete)
            * 'k2'         (discrete)
            * 'bdeu'       (discrete)
            * 'bds'        (discrete)
            * 'aic'        (discrete)
            * 'ebic'       (discrete, extended BIC: BIC with an extra penalty per edge that grows with the number of variables)
            * 'bdj'        (discrete, Bayesian Dirichlet with Jeffreys prior)
            * 'fnml'       (discrete, factorized normalized maximum likelihood)
            * 'qnml'       (discrete, quotient normalized maximum likelihood)
            * 'bhd'        (discrete, one network from related data sets such as hospitals. Requires group.)
            * 'loglik-g'   (continuous variables, Gaussian)
            * 'aic-g'      (continuous variables, Gaussian)
            * 'bic-g'      (continuous variables, Gaussian)
            * 'ebic-g'     (continuous variables, Gaussian, extended BIC)
            * 'bge'        (continuous variables, Gaussian, Bayesian score)
            * 'bic-cg'     (mixed discrete+continuous, Conditional Gaussian; only with methodtype='hc')
            * 'aic-cg'     (mixed discrete+continuous, Conditional Gaussian; only with methodtype='hc')
            * 'loglik-cg'  (mixed discrete+continuous, Conditional Gaussian; only with methodtype='hc')
            * 'ebic-cg'    (mixed discrete+continuous, Conditional Gaussian, extended BIC; only with methodtype='hc')
            * 'auto'       (choose bic / bic-g / bic-cg based on detected column types)
    black_list : List or None, (default : None)
        List of edges are black listed.
        In case of filtering on nodes, the nodes black listed nodes are removed from the dataframe. The resulting model will not contain any nodes that are in black_list.
    white_list : List or None, (default : None)
        List of edges are white listed.
        In case of filtering on nodes, the search is limited to those edges. The resulting model will then only contain nodes that are in white_list.
        Works only in case of methodtype='hc' See also paramter: `bw_list_method`
    bw_list_method : list of str or tuple, (default : None)
        A list of edges can be passed as `black_list` or `white_list` to exclude or to limit the search.
            * 'edges' : [('A', 'B'), ('C','D'), (...)] This option is limited to only methodtype='hc'
            * 'nodes' : ['A', 'B', ...] Filter the dataframe based on the nodes for `black_list` or `white_list`. Filtering can be done for every methodtype/scoretype.
    start_dag : dict or pgmpy.base.DAG, (default : None)
        For hill climbing, tabu search and hybrid methods, pass a result of `fit` or
        `bn.make_DAG` whose 'model' is a pgmpy DAG, or pass the model itself.
        The starting point for the local search. By default, a completely disconnected network is used.
    max_indegree : int, (default : None)
        If provided and unequal None, the procedure only searches among models where all nodes have at most max_indegree parents. (only in case of methodtype='hc')
    tabu_length : int, (default : 100)
        'tabu' : The last tabu_length networks can not be visited again, and the search stops after tabu_length steps in a row without a better network. A larger value searches longer.
        'hc'   : The last tabu_length changes can not be reversed.
    epsilon: float (default: 1e-4)
        Defines the exit condition. If the improvement in score is less than `epsilon`, the learned model is returned. (only in case of methodtype='hc')
    max_iter: int (default: 1e6)
        The maximum number of iterations allowed. Returns the learned model when the number of iterations is greater than `max_iter`. (only in case of methodtype='hc' or 'tabu')
    root_node: String. (only for "cl","tan")
        The root node for treeSearch based methods.
    class_node: String
        The class node that is required for "tan"
    fixed_edges: iterable, Only in case of HillClimbSearch.
        A list of edges that will always be there in the final learned model. The algorithm will add these edges at the start of the algorithm and will never change it.
    return_all_dags : Bool, (default: False)
        True: Return all possible DAGs. Only in case methodtype='exhaustivesearch'
        False: Do not return DAGs
    params_lingam : dict: {'random_state': None, 'prior_knowledge': None, 'apply_prior_knowledge_softly': False, 'measure': 'pwling'}
        prior_knowledge : array-like, shape (n_features, n_features), optional (default=None)
            Prior knowledge used for causal discovery, where ``n_features`` is the number of features.
        apply_prior_knowledge_softly : boolean, optional (default=False)
            If True, apply prior knowledge softly.
        measure : String: (default='pwling')
            For fast execution with GPU, 'pwling_fast' can be used (culingam is required).
            'pwling', 'kernel', 'pwling_fast'
    params_pc : dict: {'ci_test': 'auto', 'alpha': 0.05}
        * 'ci_test': 'auto' ('pearsonr' if all variables are continuous, 'mixed' if discrete and continuous variables are combined, 'chi_square' otherwise), 'chi_square', 'pearsonr', 'mixed', 'g_sq', 'log_likelihood', 'freeman_tuckey', 'modified_log_likelihood', 'neyman', 'cressie_read', 'power_divergence'
        * 'alpha': 0.05

        Also used to learn the skeletons 'mmpc', 'hpc' and 'pc'.

    skeleton : str or None, (default : None)
        Restrict the search space of the score-based search to a skeleton (undirected graph).
        Only in case of methodtype='hc'.

        * None   : No skeleton; every edge can be added by the search.
        * 'hnet' : The skeleton is derived with HNET (https://github.com/erdogant/hnet), which tests for associations
          between categorical-categorical and categorical-numeric variable pairs. Numeric-numeric pairs
          can not be tested by HNET and are tested using the Pearson correlation test instead.
          Edges are only added to the DAG if they are part of the skeleton, and their direction is
          determined by the score. Requires: <pip install "hnet>=1.3.2">
        * 'mmpc' : Max-Min Parents and Children. Conditional independence tests with the test and alpha in params_pc.
        * 'hpc'  : Hybrid Parents and Children. Finds more of the true edges than 'mmpc' in general, with more tests.
        * 'pc'   : First part of the PC algorithm.
    params_hnet : dict: {'alpha': 0.05, 'y_min': 10, 'multtest': 'holm'}
        Only used when skeleton='hnet'. All keys are passed to ``hnet.hnet`` (e.g., 'perc_min_num', 'dtypes'), except
        that k=1 is always used because combinatoric features are not variables of the DAG.
        * 'alpha': Variable pairs are part of the skeleton if the (multiple-test corrected) p-value <= alpha.
        * 'y_min': Minimum number of samples in a group.
        * 'multtest': Multiple test correction method. The numeric-numeric tests are corrected with the same method.
    prior : str or None, (default : None)
        Prior beliefs about the edges, which are combined with the score. Only for the methodtypes that search with a score: 'hc', 'tabu', 'ex', 'mmhc', 'h2pc' and 'rsmax2'.
        The effect of the prior becomes smaller with more data. The prior is not included in the output structure_scores.

        * None       : No preference.
        * 'cs'       : Beliefs for specific edges (Castelo and Siebes). Set the probabilities with prior_beta.
        * 'vsp'      : Every variable is a parent with probability prior_beta (default: one expected parent per variable). Results in fewer edges.
        * 'marginal' : Two variables are connected with probability prior_beta (default: 0.5). Results in fewer edges.
    prior_beta : dict or float, (default : None)
        * 'cs' : Dictionary with probabilities, such as {('A','B'): 0.8, ('C','D'): 0.05}. The probability that remains
          is divided equally over the opposite direction and no edge, unless the opposite direction is also in the dictionary.
          Without a belief, A->B, B->A and no edge have probability 1/3 each.
        * 'vsp', 'marginal' : Probability between 0 and 1.
    restart : int, (default : 0)
        Number of times that the search is repeated, to escape from a local optimum. Each time, some edges of the best network
        are changed at random and the search continues from there. The network with the best score is returned.
        Only for the methodtypes 'hc', 'tabu', 'mmhc', 'h2pc' and 'rsmax2'.
    seed : int, (default : None)
        Random seed for the changes with restart.
    group : str, (default : None)
        Column with the data set of every row, such as the hospital. Only for scoretype='bhd', with methodtype 'hc', 'tabu' or 'ex'.
        The column is not a variable in the learned network.

    Returns
    -------
    dict with keys:
        'model' : pgmpy model
        'model_edges' : Edges
        'adjmat' : Adjacency matrix
        'config' : Configurations
        'structure_scores' : Structure scores (the lower the better)
        'skeleton' : Only if skeleton is used. Dict with 'edges' (undirected), 'adjmat' and, only for 'hnet', 'logp' (-log10(P) per variable pair).

    Examples
    --------
    >>> # Import bnlearn
    >>> import bnlearn as bn
    >>>
    >>> # Load DAG
    >>> model = bn.fetch('asia')
    >>>
    >>> # plot ground truth
    >>> G = bn.plot(model)

    Examples
    --------
    >>> # Sampling example
    >>>
    >>> # Load DAG
    >>> model = bn.fetch('asia')
    >>> # Sampling
    >>> df = bn.sampling(model, n=10000)
    >>>
    >>> # Structure learning of sampled dataset
    >>> model_sl = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')
    >>>
    >>> # Compute edge strength using chi-square independence test
    >>> model_sl = bn.independence_test(model_sl, df)
    >>>
    >>> # Plot based on structure learning of sampled data
    >>> bn.plot(model_sl, pos=G['pos'])

    Examples
    --------
    >>> # Compare networks and make plot
    >>> bn.compare(model, model_sl, pos=G['pos'])

    Examples
    --------
    >>> # Hill climbing within a skeleton that is derived with HNET
    >>> model = bn.fetch('asia')
    >>> df = bn.sampling(model, n=10000)
    >>> model_sl = bn.structure_learning.fit(df, methodtype='hc', skeleton='hnet')
    >>> print(model_sl['skeleton']['edges'])

    Examples
    --------
    >>> # Hybrid structure learning with MMHC
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>> model_sl = bn.structure_learning.fit(df, methodtype='mmhc')
    >>>
    >>> # It is likely that Rain leads to Wet_Grass, and unlikely that Cloudy and Wet_Grass are directly connected
    >>> beta = {('Rain', 'Wet_Grass'): 0.9, ('Cloudy', 'Wet_Grass'): 0.05, ('Wet_Grass', 'Cloudy'): 0.05}
    >>> model_sl = bn.structure_learning.fit(df, methodtype='hc', prior='cs', prior_beta=beta)

    Examples
    --------
    >>> # Learn one network from the data of several hospitals, with the hierarchical score
    >>> model = bn.structure_learning.fit(df, scoretype='bhd', group='hospital')

    Examples
    --------
    >>> # Model mixed data sets (both discrete and continuous variables)
    >>>
    >>> # Load DAG
    >>> df = bn.fetch(name='auto_mpg', as_dataframe=True)
    >>>
    >>> # Structure learning of sampled dataset
    >>> model = bn.structure_learning.fit(df, methodtype='direct-lingam')
    >>>
    >>> # Compute edge strength using chi-square independence test
    >>> model = bn.independence_test(model_sl, df)
    >>>
    >>> # Plot based on structure learning of sampled data
    >>> bn.plot(model_sl, pos=G['pos'])

    References
    ----------
        * [1] Scutari, Marco. An Empirical-Bayes Score for Discrete Bayesian Networks. Journal of Machine Learning Research, 2016, pp. 438–48
        * [2] Shimizu et al, DirectLiNGAM: A direct method for learning a linear non-Gaussian structural equation model, https://arxiv.org/abs/1101.2489v3
        * [3] Tsamardinos et al, The max-min hill-climbing Bayesian network structure learning algorithm, Machine Learning, 2006
        * [4] Gasse et al, A hybrid algorithm for Bayesian network structure learning with application to multi-label learning, Expert Systems with Applications, 2014
        * [5] Castelo and Siebes, Priors on network structures. Biasing the search for Bayesian networks, International Journal of Approximate Reasoning, 2000
        * [6] Azzimonti, Corani and Scutari, Structure Learning from Related Data Sets with a Hierarchical Bayesian Score, PGM, 2020

    """
    # Default LiNGAM
    defaults_lingam = {'random_state': None, 'prior_knowledge': None, 'apply_prior_knowledge_softly': False, 'measure': 'pwling'}
    params_lingam = {**defaults_lingam, **params_lingam}
    # Default PC
    defaults_pc = {'ci_test': 'auto', 'alpha': 0.05}
    params_pc = {**defaults_pc, **params_pc}
    # Default HNET
    defaults_hnet = {'alpha': 0.05, 'y_min': 10, 'multtest': 'holm'}
    params_hnet = {**defaults_hnet, **params_hnet}

    # The hybrid methods are hill climbing within a skeleton
    method_name = methodtype
    hybrid_method = methodtype if methodtype in _HYBRID_METHODS else None
    if hybrid_method is not None:
        if skeleton is None: skeleton = _HYBRID_METHODS[hybrid_method]
        elif hybrid_method != 'rsmax2': raise ValueError('[bnlearn] >methodtype="%s" has a fixed skeleton. Use methodtype="rsmax2" to choose the skeleton.' % (hybrid_method))
        methodtype = 'hc'
    # Tabu search has the same options as hill climbing
    tabu = methodtype == 'tabu'
    if tabu: methodtype = 'hc'

    out = []
    # Set config
    config = {'method': methodtype, 'scoring': scoretype, 'black_list': black_list, 'white_list': white_list, 'bw_list_method': bw_list_method, 'start_dag': start_dag, 'max_indegree': max_indegree, 'tabu_length': tabu_length, 'epsilon': epsilon, 'max_iter': max_iter, 'root_node': root_node, 'class_node': class_node, 'fixed_edges': fixed_edges, 'return_all_dags': return_all_dags, 'skeleton': skeleton, 'params_hnet': params_hnet, 'n_jobs': n_jobs, 'prior': prior, 'prior_beta': prior_beta, 'restart': restart, 'seed': seed, 'group': group}
    # Make some checks
    config = _make_checks(df, config)
    # Make sure columns are of type string
    df.columns = df.columns.astype(str)
    # The data set of every row is not a variable in the network
    if group is not None: group, df = df[group], df.drop(columns=group)
    # Filter on white_list and black_list
    df = _white_black_list_filter(df, white_list, black_list, bw_list_method=config['bw_list_method'])
    # Set scoring type
    _, config['scoring'] = SetScoringType(df, scoretype, **({} if group is None else {'group': group}))

    # Lets go!
    logger.info('Computing best DAG using [%s]' %(config['method']))
    # ExhaustiveSearch can be used to compute the score for every DAG and returns the best-scoring one:
    if config['method']=='nb' or config['method']=='naivebayes':
        out = _naivebayes(df,
                          root_node=config['root_node'],
                          estimator_type=None,
                          feature_vars=None,
                          dependent_var=None,
                          n_jobs=config['n_jobs'])

    # ExhaustiveSearch can be used to compute the score for every DAG and returns the best-scoring one:
    if config['method']=='ex' or config['method']=='exhaustivesearch':
        out = _exhaustivesearch(df,
                                scoretype=config['scoring'],
                                return_all_dags=config['return_all_dags'],
                                prior=prior,
                                prior_beta=prior_beta,
                                group=group,
                                n_jobs=config['n_jobs'])

    # HillClimbSearch
    if config['method']=='hc' or config['method']=='hillclimbsearch':
        black_list_hc, white_list_hc, bw_list_method_hc = config['black_list'], config['white_list'], bw_list_method
        skeleton_out = None
        if config['skeleton']=='hnet':
            # The skeleton is computed on the remaining nodes (after optional filtering on nodes).
            skeleton_out = _hnet_skeleton(df, params_hnet)
        elif config['skeleton'] is not None:
            ci_test = bn.utils.default_ci_test(bn.utils.infer_data_type(df)['dtype'], params_pc['ci_test'])
            skeleton_out = learn_skeleton(df, config['skeleton'], ci_test, alpha=params_pc['alpha'])
        if skeleton_out is not None:
            black_list_hc, white_list_hc, bw_list_method_hc = _skeleton_to_search_space(skeleton_out['edges'], config)
        # Now run HC
        out = _hillclimbsearch(df,
                               scoretype=config['scoring'],
                               black_list=black_list_hc,
                               white_list=white_list_hc,
                               start_dag=config['start_dag'],
                               max_indegree=config['max_indegree'],
                               tabu_length=config['tabu_length'],
                               tabu=tabu,
                               bw_list_method=bw_list_method_hc,
                               epsilon=config['epsilon'],
                               max_iter=config['max_iter'],
                               fixed_edges=config['fixed_edges'],
                               prior=prior,
                               prior_beta=prior_beta,
                               restart=config['restart'],
                               seed=config['seed'],
                               group=group,
                               n_jobs=config['n_jobs'],
                               )
        if skeleton_out is not None: out['skeleton'] = skeleton_out

    # Constraint-based Structure Learning
    if config['method']=='cs' or config['method']=='constraintsearch' or config['method']=='pc':
        """Constraint-based Structure Learning
        A different, but quite straightforward approach to build a DAG from data is this:
        Identify independencies in the data set using hypothesis tests
        Construct DAG (pattern) according to identified independencies (Conditional) Independence Tests
        Independencies in the data can be identified using chi_square conditional independence tests."""
        ci_test = bn.utils.default_ci_test(bn.utils.infer_data_type(df)['dtype'], params_pc['ci_test'])
        out = _constraintsearch(df, n_jobs=config['n_jobs'], significance_level=params_pc['alpha'], ci_test=ci_test)

    # TreeSearch-based Structure Learning
    if config['method']=='chow-liu' or config['method']=='tan':
        """TreeSearch based Structure Learning."""
        out = _treesearch(df, config['method'], config['root_node'], class_node=config['class_node'], n_jobs=config['n_jobs'])

    # LiNGAM-based Structure Learning
    if config['method']=='direct-lingam' or config['method']=='ica-lingam':
        """LiNGAM-direct Structure Learning."""
        out = _lingam(df, config, n_jobs=config['n_jobs'], **params_lingam)
        # return
        return out

    # Store
    if hybrid_method is not None or tabu: config['method'] = method_name
    out['model_edges'] = list(out['model'].edges())
    out['adjmat'] = bn.dag2adjmat(out['model'])
    out['config'] = config
    out['structure_scores'] = bn.structure_scores(out, df)

    # return
    return out


# %% Make Checks
def _make_checks(df, config):
    assert isinstance(pd.DataFrame(), type(df)), 'df must be of type pd.DataFrame()'
    # Missing values are not supported: pgmpy's scores raise a LinAlgError from
    # deep inside the scoring function that says nothing about the data, so
    # catch them here and name the columns.
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        cols = ', '.join('%s (%d)' % (col, int(n)) for col, n in missing.items())
        raise ValueError(
            '[bnlearn] >Missing values are not allowed in the input dataframe. '
            'Columns with missing values: %s. Remove the rows with missing values '
            '(df.dropna()), impute them first (bn.impute.network, bn.impute.knn, '
            'bn.impute.mice), or use bn.structural_em.' % (cols)
        )
    if not np.isin(config['scoring'], ['bic', 'k2', 'bdeu', 'bds', 'aic', 'ebic', 'bdj', 'fnml', 'qnml', 'bhd', 'loglik-g', 'aic-g', 'bic-g', 'ebic-g', 'bge', 'bic-cg', 'aic-cg', 'loglik-cg', 'ebic-cg', 'auto']): raise Exception('"scoretype=%s" is invalid.' %(config['scoring']))
    if not np.isin(config['method'], ['ica-lingam', 'direct-lingam', 'naivebayes', 'nb', 'tan', 'cl', 'chow-liu', 'hc', 'ex', 'cs', 'pc', 'exhaustivesearch', 'hillclimbsearch', 'constraintsearch']): raise Exception('"methodtype=%s" is invalid.' %(config['method']))

    if isinstance(config['white_list'], str):
        config['white_list'] = [config['white_list']]
    if isinstance(config['black_list'], str):
        config['black_list'] = [config['black_list']]

    if (config['white_list'] is not None) and len(config['white_list'])==0:
        config['white_list'] = None
    if (config['black_list'] is not None) and len(config['black_list'])==0:
        config['black_list'] = None

    if (config['method']!='hc') and (config['bw_list_method']=='edges'): raise Exception('[bnlearn] >The "bw_list_method=%s" does not work with "methodtype=%s"' %(config['bw_list_method'], config['method']))
    if config['prior'] is not None and config['method'] not in ('hc', 'hillclimbsearch', 'ex', 'exhaustivesearch'): raise ValueError('[bnlearn] >"prior" does not work with "methodtype=%s", because this method does not search with a score.' %(config['method']))
    if (config['scoring'] == 'bhd') != (config['group'] is not None): raise ValueError('[bnlearn] >scoretype="bhd" and "group" require each other: group is the column with the data set of every row.')
    if config['group'] is not None and config['group'] not in df.columns.astype(str): raise ValueError('[bnlearn] >group="%s" is not a column in the dataframe.' %(config['group']))
    if config['scoring'] == 'bhd' and config['method'] not in ('hc', 'hillclimbsearch', 'ex', 'exhaustivesearch'): raise ValueError('[bnlearn] >scoretype="bhd" does not work with "methodtype=%s", because this method does not search with a score.' %(config['method']))
    if config['scoring'] == 'bhd' and config['skeleton'] is not None: raise ValueError('[bnlearn] >scoretype="bhd" does not work with a skeleton ("mmhc", "h2pc", "rsmax2"), because the tests for the skeleton do not separate the data sets.')
    if config['restart'] > 0 and config['method'] not in ('hc', 'hillclimbsearch'): raise ValueError('[bnlearn] >"restart" does not work with "methodtype=%s".' %(config['method']))
    if config['skeleton'] not in (None, 'hnet', 'mmpc', 'hpc', 'pc'): raise Exception('[bnlearn] >"skeleton=%s" is invalid. Choose from: None, "hnet", "mmpc", "hpc", "pc".' %(str(config['skeleton'])))
    if (config['skeleton'] is not None) and (config['method'] not in ('hc', 'hillclimbsearch')): raise Exception('[bnlearn] >The "skeleton=%s" only works with "methodtype=hc" and not with "methodtype=%s"' %(config['skeleton'], config['method']))
    if (config['method']=='tan') and (config['class_node'] is None): raise Exception('[bnlearn] >The treeSearch method TAN requires setting the <class_node> parameter: "%s"' %(str(config['class_node'])))
    if ((config['method']=='nb') | (config['method']=='naivebayes')) and (config['root_node'] is None): raise Exception('[bnlearn] >The <%s> method requires setting the "root_node" parameter: "%s"' %(config['method'], str(config['class_node'])))

    if config['method']=='cl':
        config['method'] = 'chow-liu'
    if config['fixed_edges'] is None:
        config['fixed_edges']=set()

    # Remove this block in future (21-10-2021)
    if config['bw_list_method']=='filter':
        logger.warning('Warning: The parameter bw_list_method="filter" is changed into bw_list_method="nodes". The old naming will be removed in future releases.')
        config['bw_list_method'] = "nodes"
    if config['bw_list_method']=='enforce':
        logger.warning('Warning: The parameter bw_list_method="enforce" is changed into bw_list_method="edges". The old naming will be removed in future releases.')
        config['bw_list_method'] = "edges"
    # End remove block

    # Show warnings
    if (config['bw_list_method'] is None) and ((config['black_list'] is not None) or (config['white_list'] is not None)):
        raise Exception('[bnlearn] >Error: The use of black_list or white_list requires setting bw_list_method.')
    if df.shape[1]>10 and df.shape[1]<15:
        logger.warning('Warning: Computing DAG with %d nodes can take a very long time!' %(df.shape[1]))
    if (config['max_indegree'] is not None) and config['method']!='hc':
        logger.warning('Warning: max_indegree only works in case of methodtype="hc"')
    if (config['class_node'] is not None) and config['method']!='tan':
        logger.warning('Warning: max_indegree only works in case of methodtype="tan"')
    return config


# %% Skeleton
def _hnet_skeleton(df, params_hnet):
    """Derive an undirected skeleton using HNET.

    Description
    -----------
    HNET tests for associations between categorical-categorical and categorical-numeric variable pairs, and
    combines the p-values per variable pair using Fishers method. The -log10(P) values (``simmatLogP_cat``) are used.
    This requires a version of hnet in which very small p-values are not capped or removed in ``simmatLogP_cat``.
    HNET has no test for numeric-numeric pairs; these are tested here with the Pearson correlation test
    (marginal, without conditioning) and corrected using the same multiple test correction.
    The association of a pair is the maximum -log10(P) of both directions, i.e., the pair is part of the skeleton if
    either direction is significant: HNET tests numeric-categorical pairs in one direction only.

    Parameters
    ----------
    df : pd.DataFrame()
        Input dataframe. It is not modified.
    params_hnet : dict
        Parameters for hnet.hnet. k=1 is always used.

    Returns
    -------
    dict with keys:
        'edges' : list of undirected edges as (source, target) with source before target in the column order.
        'adjmat' : Symmetric boolean adjacency matrix.
        'logp' : Symmetric -log10(P) matrix.

    """
    try:
        from hnet import hnet
    except ImportError as e:
        raise ImportError('[bnlearn] >skeleton="hnet" requires the hnet library. Try: <pip install "hnet>=1.3.2">') from e
    import df2onehot
    from statsmodels.stats.multitest import multipletests
    from bnlearn.CITests import pearsonr

    params = {**params_hnet, 'k': 1, 'verbose': 'warning'}
    alpha = params.get('alpha', 0.05)
    cols = list(df.columns)
    logp = pd.DataFrame(0.0, index=cols, columns=cols)

    # HNET modifies the input dataframe in place; give it a copy.
    hn = hnet(**params)
    _, dtypes = df2onehot.set_dtypes(df.copy(), dtypes=hn.dtypes, deep_extract=False, perc_min_num=hn.perc_min_num, num_if_decimal=True)
    num_cols = [c for c, t in zip(cols, dtypes) if t == 'num']

    # Categorical-categorical and categorical-numeric pairs. HNET requires at least one categorical variable.
    if len(num_cols) < len(cols):
        logger.info('Compute skeleton with HNET across [%d] variables.' %(len(cols)))
        logp_cat = hn.association_learning(df.copy())['simmatLogP_cat']
        unknown = (set(logp_cat.index) | set(logp_cat.columns)) - set(cols)
        if len(unknown) > 0: raise ValueError('[bnlearn] >HNET returned variables that are not in the dataframe: %s' %(unknown))
        # HNET drops variables without any association (dropna=True); these keep logp=0 and become isolated nodes.
        logp.loc[logp_cat.index, logp_cat.columns] = logp_cat.fillna(0).values

    # Numeric-numeric pairs.
    pairs = list(itertools.combinations(num_cols, 2))
    if len(pairs) > 0:
        logger.info('Compute skeleton for [%d] numeric-numeric pairs with pearsonr.' %(len(pairs)))
        pvalues = np.array([pearsonr(X=i, Y=j, Z=[], data=df, boolean=False)[1] for i, j in pairs], dtype=float)
        pvalues = np.nan_to_num(pvalues, nan=1.0)
        if params.get('multtest') is not None:
            pvalues = multipletests(pvalues, method=params['multtest'])[1]
        for (i, j), p in zip(pairs, pvalues):
            logp.loc[i, j] = -np.log10(max(p, 1e-323))

    # Symmetrize: a pair is associated if either direction is.
    # With pandas >= 3 (copy-on-write) DataFrame.values is read-only, so the diagonals are set on NumPy arrays
    # before they are wrapped in a DataFrame.
    arr = logp.to_numpy(dtype=float, copy=True)
    arr = np.maximum(arr, arr.T)
    np.fill_diagonal(arr, 0.0)
    logp = pd.DataFrame(arr, index=cols, columns=cols)

    assoc = arr >= -np.log10(alpha)
    np.fill_diagonal(assoc, False)
    adjmat = pd.DataFrame(assoc, index=cols, columns=cols)
    adjmat.index.name, adjmat.columns.name = 'source', 'target'
    edges = [(cols[i], cols[j]) for i, j in zip(*np.where(np.triu(assoc, k=1)))]
    logger.info('Skeleton contains [%d] edges.' %(len(edges)))
    return {'edges': edges, 'adjmat': adjmat, 'logp': logp}


def _skeleton_to_search_space(skeleton_edges, config):
    """Convert skeleton edges into the search space of hillclimbsearch.

    Returns black_list, white_list and bw_list_method such that only edges (in both directions) of the skeleton can be added.
    A user defined white_list of edges is intersected with the skeleton, a black_list of edges is kept as is,
    and fixed_edges are always allowed. Lists with nodes are already applied when filtering the dataframe.

    """
    search_space = set(skeleton_edges) | {(j, i) for i, j in skeleton_edges}
    black_list = None
    if config['bw_list_method']=='edges':
        if config['white_list'] is not None: search_space &= set(map(tuple, config['white_list']))
        black_list = config['black_list']
    search_space |= set(map(tuple, config['fixed_edges']))
    return black_list, sorted(search_space), 'edges'


# %% TreeSearch methods
def _naivebayes(df, root_node, estimator_type=None, feature_vars=None, dependent_var=None, n_jobs=-1):
    """Naive Bayesian model.

    Description
    -----------
    Naive Bayes is a special case of Bayesian Model where the only edges in the
    model are from the feature variables to the dependent variable.

    Parameters
    ----------
    df : pandas DataFrame object
        A DataFrame object with column names same as the variable names of network.
    root_node : str
        Parent node of the model.
    estimator_type : TYPE, optional
        Any pgmpy estimator. If nothing is specified, the default ``MaximumLikelihoodEstimator`` would be used.
        * 'MaximumLikelihoodEstimator' (default)
        * 'BayesianEstimator'
    feature_vars: list (array-like)
        A list of variable predictor variables (i.e. the features) in the model.
    dependent_var: hashable object
        The dependent variable (i.e. the variable to be predicted) in the model.

    Returns
    -------
    None.

    References
    ----------
    * https://pgmpy.org/models/naive.html
    * https://pgmpy.org/_modules/pgmpy/models/NaiveBayes.html#NaiveBayes

    """
    if n_jobs>0: logger.debug('n_jobs is not supported for [NaiveBayes]')
    model = NaiveBayes(feature_vars=feature_vars, dependent_var=dependent_var)
    model.fit(df, parent_node=root_node, estimator=estimator_type)

    # Store
    out = {}
    out['model']=model
    # Return
    return(out)


# %% white_list and black_list
def _white_black_list_filter(df, white_list, black_list, bw_list_method='edges'):
    if bw_list_method=='nodes':
        # Keep only variables that are in white_list.
        if white_list is not None:
            logger.info('Filter variables (nodes) on white_list..')
            white_list = [x.lower() for x in white_list]
            Iloc = np.isin(df.columns.str.lower(), white_list)
            df = df.loc[:, Iloc]

        # Exclude variables that are in black_list.
        if black_list is not None:
            logger.info('Filter variables (nodes) on black_list..')
            black_list = [x.lower() for x in black_list]
            Iloc = ~np.isin(df.columns.str.lower(), black_list)
            df = df.loc[:, Iloc]

        if (white_list is not None) or (black_list is not None):
            logger.info('Number of features after white/black listing: %d' %(df.shape[1]))
        if df.shape[1]<=1: raise Exception('[bnlearn] >Error: [%d] variables are remaining. A minimum of 2 would be nice.' %(df.shape[1]))
    return df


# %% TreeSearch methods
def _treesearch(df, estimator_type, root_node, class_node=None, n_jobs=-1):
    """Tree search methods.

    Description
    -----------
    The TreeSearch methods Chow-liu and TAN (Tree-augmented Naive Bayes)
    searches for DAGs with attempts to find a model with optimal score.

    """
    out={}
    est = TreeSearch(df, root_node=root_node, n_jobs=n_jobs)
    model = est.estimate(estimator_type=estimator_type, class_node=class_node)

    # Store
    out['model']=model
    # Return
    return(out)


# %% Constraint-based Structure Learning
def _constraintsearch(df, significance_level=0.05, ci_test='chi_square', n_jobs=-1):
    """Contrain search.

    PC PDAG construction is only guaranteed to work under the assumption that the
    identified set of independencies is *faithful*, i.e. there exists a DAG that
    exactly corresponds to it. Spurious dependencies in the data set can cause
    the reported independencies to violate faithfulness. It can happen that the
    estimated PDAG does not have any faithful completions (i.e. edge orientations
    that do not introduce new v-structures). In that case a warning is issued.

    test_conditional_independence() returns a tripel (chi_square, p_value, sufficient_data),
    consisting in the computed chi_square test statistic, the p_value of the test, and a heuristig
    flag that indicates if the sample size was sufficient.
    The p_value is the probability of observing the computed chi_square statistic (or an even higher chi_square value),
    given the null hypothesis that X and Y are independent given Zs.
    This can be used to make independence judgements, at a given level of significance.

    DAG (pattern) construction
    With a method for independence testing at hand, we can construct a DAG from the data set in three steps:
        1. Construct an undirected skeleton - `estimate_skeleton()`
        2. Orient compelled edges to obtain partially directed acyclid graph (PDAG; I-equivalence class of DAGs) - `skeleton_to_pdag()`
        3. Extend DAG pattern to a DAG by conservatively orienting the remaining edges in some way - `pdag_to_dag()`

    ci_test:
        "chi_square"
        "independence_match"
        "pearsonr"
        "g_sq"
        "log_likelihood"
        "freeman_tuckey"
        "modified_log_likelihood"
        "neyman"
        "cressie_read"
        "power_divergence"
        "mixed" (discrete and continuous variables, see bnlearn.CITests.mixed)

    """
    if n_jobs>0: logger.debug('n_jobs is not supported for [constraintsearch]')
    logger.info(f'Build skeleton with [{ci_test}] and alpha={significance_level}')
    out = {}
    # The test for mixed data is not part of pgmpy, which also accepts a function.
    if ci_test == 'mixed': ci_test = mixed
    # Set search algorithm
    model = ConstraintBasedEstimator(df)

    # pgmpy 1.x removed skeleton_to_pdag; estimate() runs the whole
    # skeleton -> PDAG pipeline, so the conditional-independence tests happen here.
    # variant='stable' matches the pre-pgmpy-1.x default (1.x defaults to 'parallel').
    pdag = model.estimate(significance_level=significance_level, ci_test=ci_test, variant='stable', return_type='pdag', show_progress=logger.isEnabledFor(logging.DEBUG))

    skel = pdag.to_undirected()
    logger.debug("Undirected edges: ", skel.edges())
    logger.debug("PDAG edges: ", pdag.edges())
    dag = pdag.to_dag()
    logger.debug("DAG edges: ", dag.edges())
    out['undirected'] = skel
    out['undirected_edges'] = skel.edges()
    out['pdag'] = pdag
    out['pdag_edges'] = pdag.edges()
    out['dag'] = dag
    out['dag_edges'] = dag.edges()

    # The fully oriented DAG from the pipeline above is the estimated model.
    out['model'] = dag

    return out


# %% hillclimbsearch
def _hillclimbsearch(df,
                     scoretype='bic',
                     black_list=None,
                     white_list=None,
                     start_dag=None,
                     max_indegree=None,
                     tabu_length=100,
                     tabu=False,
                     epsilon=1e-4,
                     max_iter=1e6,
                     bw_list_method='edges',
                     fixed_edges=set(),
                     prior=None,
                     prior_beta=None,
                     restart=0,
                     seed=None,
                     group=None,
                     n_jobs=-1):
    """Heuristic hill climb searches for DAGs, to learn network structure from data. `estimate` attempts to find a model with optimal score.

    Description
    -----------
    Performs local hill climb search to estimates the `DAG` structure
    that has optimal score, according to the scoring method supplied in the constructor.
    Starts at model `start` and proceeds by step-by-step network modifications
    until a local maximum is reached. Only estimates network structure, no parametrization.

    Once more nodes are involved, one needs to switch to heuristic search.
    HillClimbSearch implements a greedy local search that starts from the DAG
    "start" (default: disconnected DAG) and proceeds by iteratively performing
    single-edge manipulations that maximally increase the score.
    The search terminates once a local maximum is found.

    For details on scoring see Koller & Friedman, Probabilistic Graphical Models, Section 18.4.3.3 (page 818).
    If a number `max_indegree` is provided, only modifications that keep the number
    of parents for each node below `max_indegree` are considered. A list of
    edges can optionally be passed as `black_list` or `white_list` to exclude those
    edges or to limit the search.

    """
    out = {}
    if n_jobs > 0: logger.debug('n_jobs is not supported for [hillclimbsearch]')
    if isinstance(start_dag, dict) and start_dag.get('model', None) is not None:
        start_dag = start_dag['model']
    if start_dag is not None and not isinstance(start_dag, DAG):
        logger.info('WARNING: start_dag is invalid. No pgmpy DAG found. start_dag is set to None.')
        start_dag = None
    if start_dag is not None:
        logger.info('start_dag is set.')

    # Set scoring type
    scoring_method = _scoring_with_prior(df, scoretype, prior, prior_beta, group)
    # Map bnlearn's black_list/white_list/fixed_edges onto pgmpy's ExpertKnowledge:
    # forbidden_edges <- black_list, search_space <- white_list, required_edges <- fixed_edges.
    expert_knowledge = None
    use_edge_lists = bw_list_method=='edges'
    if use_edge_lists and (white_list is not None) and len(white_list)==0:
        # An empty search space: no edge can be added. (An empty list would otherwise be seen as no restriction.)
        logger.info('The search space is empty. Return DAG without edges.')
        best_model = DAG()
        best_model.add_nodes_from(df.columns)
        out['model'] = best_model
        return out
    if use_edge_lists and ((black_list is not None) or (white_list is not None)):
        logger.info('Filter edges based on black_list/white_list')
    if (use_edge_lists and (black_list or white_list)) or fixed_edges:
        expert_knowledge = ExpertKnowledge(
            forbidden_edges=black_list if use_edge_lists else None,
            search_space=white_list if use_edge_lists else None,
            required_edges=fixed_edges if fixed_edges else None,
        )

    # Compute best DAG. At this point, variables are readily filtered based on bw_list_method or not (if nothing defined).
    params = {'max_indegree': max_indegree, 'tabu_length': tabu_length, 'epsilon': epsilon, 'max_iter': max_iter, 'expert_knowledge': expert_knowledge, 'show_progress': False}
    if restart > 0: _cache_local_score(scoring_method)

    def search(start_dag):
        return (TabuSearch if tabu else HillClimbSearch)(scoring_method=scoring_method, start_dag=start_dag, return_type='dag', **params).fit(df).causal_graph_

    best_model = search(start_dag)
    if restart > 0:
        best_model = _random_restarts(search, best_model, list(df.columns), scoring_method, restart, seed, params)

    # Ensure isolated variables are retained in sparse or empty DAGs.
    best_model.add_nodes_from(df.columns)

    # Store
    out['model'] = best_model
    # Return
    return out


def _cache_local_score(scoring_method):
    """Remember the local scores, because the restarts need the same ones many times."""
    compute, cache = scoring_method.local_score, {}

    def local_score(variable, parents):
        key = (variable, frozenset(parents))
        if key not in cache: cache[key] = compute(variable, tuple(parents))
        return cache[key]
    scoring_method.local_score = local_score


def _random_restarts(search, best, nodes, scoring_method, restart, seed, params):
    """Repeat the search from the best network with random changes, and return the network with the highest score."""
    def total(dag): return sum(scoring_method.local_score(node, tuple(dag.predecessors(node))) for node in nodes)

    rng = np.random.default_rng(seed)
    best_score, n_better = total(best), 0
    for _ in range(restart):
        dag = search(_random_changes(best, nodes, rng, params))
        score = total(dag)
        if score > best_score + params['epsilon']:
            best, best_score, n_better = dag, score, n_better + 1
    logger.info('A better network is found in %d of %d restarts.' % (n_better, restart))
    return best


def _random_changes(dag, nodes, rng, params):
    """Copy of the network with random changes: edges are added, removed or reversed, as many times as there are edges."""
    knowledge = params['expert_knowledge']
    forbidden = set(knowledge.forbidden_edges) if knowledge is not None else set()
    required = set(knowledge.required_edges) if knowledge is not None else set()
    max_indegree = params['max_indegree'] or len(nodes)
    out = DAG()
    out.add_nodes_from(nodes)
    out.add_edges_from(dag.edges())

    def add(i, j):
        if (i, j) not in forbidden and out.in_degree(j) < max_indegree and not nx.has_path(out, j, i): out.add_edge(i, j)

    for _ in range(max(3, out.number_of_edges())):
        i, j = (nodes[k] for k in rng.choice(len(nodes), 2, replace=False))
        # Add i->j, reverse it, or remove it
        if not (out.has_edge(i, j) or out.has_edge(j, i)): add(i, j)
        elif out.has_edge(i, j) and (i, j) not in required:
            out.remove_edge(i, j)
            if rng.random() < 0.5: add(j, i)
    return out


# %% ExhaustiveSearch
def _all_dags(nodes):
    """Every DAG with these nodes. The ExhaustiveSearch of pgmpy does not accept the scores of pgmpy.structure_score."""
    nodes = sorted(nodes)
    edges = list(itertools.combinations(nodes, 2))
    edges.extend([(j, i) for i, j in edges])
    for graph_edges in itertools.chain.from_iterable(itertools.combinations(edges, k) for k in range(len(edges) + 1)):
        dag = nx.DiGraph(graph_edges)
        dag.add_nodes_from(nodes)
        if nx.is_directed_acyclic_graph(dag): yield dag


def _exhaustivesearch(df, scoretype='bic', return_all_dags=False, prior=None, prior_beta=None, group=None, n_jobs=-1):
    """Exhaustivesearch.

    Description
    ------------
    The first property makes exhaustive search intractable for all but very
    small networks, the second prohibits efficient local optimization
    algorithms to always find the optimal structure. Thus, identifiying the
    ideal structure is often not tractable. Despite these bad news, heuristic
    search strategies often yields good results if only few nodes are involved
    (read: less than 5).

    Parameters
    ----------
    df : pandas DataFrame object
        A DataFrame object with column names same as the variable names of network.
    scoretype : str, (default : 'bic')
        Scoring function for the search spaces.
        'bic', 'k2', 'bdeu', 'loglik-g', 'aic-g', 'bic-g'
    return_all_dags : Bool, (default: False)
        Return all possible DAGs.

    Returns
    -------
    None.

    """
    if df.shape[1] > 15:
        logger.warning('Structure learning with more then 15 nodes is computationally not feasible with exhaustivesearch. Use hillclimbsearch or constraintsearch instead!')  # noqa
    if n_jobs > 0: logger.debug('n_jobs is not supported for [exhaustivesearch]')

    out = {}
    # Set scoring type
    scoring_method = _scoring_with_prior(df, scoretype, prior, prior_beta, group)
    # Exhaustive search across all dags
    best_dag = max(_all_dags(df.columns), key=scoring_method.score)
    # Compute best DAG
    best_model = DAG()
    best_model.add_nodes_from(sorted(best_dag.nodes()))
    best_model.add_edges_from(sorted(best_dag.edges()))
    # Ensure isolated variables are retained in sparse or empty DAGs.
    best_model.add_nodes_from(df.columns)

    # Store
    out['model'] = best_model

    # Compute all possible DAGs
    if return_all_dags:
        out['scores'] = []
        out['dag'] = []
        # print("\nAll DAGs by score:")
        for [score, dag] in reversed(sorted(((scoring_method.score(dag), dag) for dag in _all_dags(df.columns)), key=lambda x: x[0])):
            out['scores'].append(score)
            out['dag'].append(dag)
            # print(score, dag.edges())

        plt.plot(out['scores'])
        plt.show()

    return out


# %% Set scoring type
def SetScoringType(df, scoretype, **kwargs):
    """Set scoring function.

    Parameters
    ----------
    df : pandas DataFrame object
        dataframe object where each column represents one variable.
        (If some values in the data are missing the data cells should be set to `numpy.NaN`.
        Note that pandas converts each column containing `numpy.NaN`s to dtype `float`.)
    scoretype : string
        Name of the scoring type method.
            * bic          (discrete)
            * k2           (discrete)
            * bdeu         (discrete)
            * bds          (discrete)
            * aic          (discrete)
            * ebic         (discrete)
            * bdj          (discrete)
            * fnml         (discrete)
            * qnml         (discrete)
            * bhd          (discrete, requires group: a column name or one value per row. Optional: iss, alpha0)
            * loglik-g     (continuous, Gaussian)
            * aic-g        (continuous, Gaussian)
            * bic-g        (continuous, Gaussian)
            * ebic-g       (continuous, Gaussian)
            * bge          (continuous, Gaussian)
            * bic-cg       (mixed, Conditional Gaussian)
            * aic-cg       (mixed, Conditional Gaussian)
            * loglik-cg    (mixed, Conditional Gaussian)
            * ebic-cg      (mixed, Conditional Gaussian)
            * auto         (choose from data types automatically)

    Returns
    -------
    scoring method initialized with parameters.

    References
    ----------
        * [1] Scutari, Marco. An Empirical-Bayes Score for Discrete Bayesian Networks. Journal of Machine Learning Research, 2016, pp. 438–48

    """
    logger.info('Set scoring type at [%s]' %(scoretype))

    # Resolve 'auto' to the appropriate score based on detected column types.
    if scoretype == 'auto':
        dtype = bn.utils.infer_data_type(df)['dtype']
        if dtype == 'continuous':
            scoretype = 'bic-g'
        elif dtype == 'mixed':
            scoretype = 'bic-cg'
        else:
            scoretype = 'bic'
        logger.info('scoretype="auto" -> [%s] for %s data' % (scoretype, dtype))

    if scoretype == 'bic':
        scoring_method = BIC(df)
    elif scoretype == 'k2':
        scoring_method = K2(df)
    elif scoretype == 'bdeu':
        scoring_method = BDeu(df, equivalent_sample_size=5)
    elif scoretype == 'bds':
        scoring_method = BDs(df, equivalent_sample_size=5)
    elif scoretype == 'aic':
        scoring_method = AIC(df)
    elif scoretype == 'ebic':
        scoring_method = EBIC(df, **kwargs)
    elif scoretype == 'bdj':
        scoring_method = BDJ(df)
    elif scoretype == 'fnml':
        scoring_method = FNML(df)
    elif scoretype == 'qnml':
        scoring_method = QNML(df)
    elif scoretype == 'bhd':
        scoring_method = BHD(df, **kwargs)
    elif scoretype == 'loglik-g':
        scoring_method = LogLikelihoodGauss(df, **kwargs)
    elif scoretype == 'aic-g':
        scoring_method = AICGauss(df, **kwargs)
    elif scoretype == 'bic-g':
        scoring_method = BICGauss(df, **kwargs)
    elif scoretype == 'ebic-g':
        scoring_method = EBICGauss(df, **kwargs)
    elif scoretype == 'bge':
        scoring_method = BGe(df, **kwargs)
    elif scoretype == 'loglik-cg':
        scoring_method = LogLikelihoodCG(df, **kwargs)
    elif scoretype == 'aic-cg':
        scoring_method = AICCG(df, **kwargs)
    elif scoretype == 'bic-cg':
        scoring_method = BICCG(df, **kwargs)
    elif scoretype == 'ebic-cg':
        scoring_method = EBICCG(df, **kwargs)
    else:
        raise ValueError('[bnlearn] >Unknown scoretype: %s' % scoretype)

    return scoring_method, scoretype


class PriorScore(BaseStructureScore):
    """Add the log of the prior probability of the edges to a structure score."""

    def __init__(self, score, weights, data):
        super().__init__(data)
        self.base_score = score
        self.weights = weights

    def local_score(self, variable, parents):
        return self.base_score.local_score(variable, tuple(parents)) + sum(self.weights[(p, variable)] for p in parents)


def _prior_weights(nodes, prior, beta=None):
    """Log prior odds of every edge versus no edge: {(source, target): weight}.

    For each of the priors, the log prior of a network is the sum of these weights over its edges, plus a constant.
    """
    nodes = list(nodes)
    pairs = list(itertools.permutations(nodes, 2))
    if prior in ('vsp', 'marginal'):
        if beta is None: beta = 0.5 if prior == 'marginal' else min(0.5, 1 / (len(nodes) - 1))
        if not (np.isscalar(beta) and 0 < beta < 1): raise ValueError('[bnlearn] >prior="%s" requires a prior_beta between 0 and 1. Got: %s' % (prior, beta))
        # vsp: every candidate parent has probability beta. marginal: two variables are connected with probability beta.
        weight = np.log((beta if prior == 'vsp' else beta / 2) / (1 - beta))
        return dict.fromkeys(pairs, weight)
    if prior != 'cs': raise ValueError('[bnlearn] >prior="%s" is invalid. Choose from: None, "vsp", "marginal", "cs".' % (prior))

    if not isinstance(beta, dict): raise ValueError('[bnlearn] >prior="cs" requires a dictionary, such as prior_beta={("A", "B"): 0.8}.')
    unknown = [edge for edge in beta if edge not in pairs]
    if unknown: raise ValueError('[bnlearn] >Edges in prior_beta that are not possible with the variables in the data: %s' % (unknown))
    weights = dict.fromkeys(pairs, 0.0)
    for i, j in beta:
        forward, backward = beta[(i, j)], beta.get((j, i))
        # The remaining probability is divided over the opposite direction and no edge.
        if backward is None: backward = (1 - forward) / 2
        no_edge = 1 - forward - backward
        if min(forward, backward) <= 0 or no_edge <= 1e-12:
            raise ValueError('[bnlearn] >The probabilities for %s and %s in prior_beta must be larger than 0, with a sum below 1. Use fixed_edges or black_list for edges that are certain.' % (i, j))
        weights[(i, j)], weights[(j, i)] = np.log(forward / no_edge), np.log(backward / no_edge)
    return weights


def _scoring_with_prior(df, scoretype, prior=None, prior_beta=None, group=None):
    scoring_method, _ = SetScoringType(df, scoretype, **({} if group is None else {'group': group}))
    if prior is None: return scoring_method
    return PriorScore(scoring_method, _prior_weights(df.columns, prior, prior_beta), df)


# %%
def _is_independent(model, X, Y, Zs=None, significance_level=0.05):
    if Zs is None:
        Zs = []
    return model.test_conditional_independence(X, Y, Zs)[1] >= significance_level


# %%
def _lingam(df,
            config,
            n_jobs=-1,
            random_state=None,
            prior_knowledge=None,
            apply_prior_knowledge_softly=False,
            measure='pwling',
            ):
    """Construct a DirectLiNGAM model

    Description
    -----------
    The Direct-LiNGAM method or 'direct-lingam' is a semi-parametric approach that assumes a linear relationship among observed variables while ensuring that the error terms follow a non-Gaussian distribution, with the constraint that the graph remains acyclic.
    This method involves repeated regression analysis and independence assessments using linear regression with least squares. In each regression, one variable serves as the dependent variable (outcome), while the other acts as the independent variable (predictor). This process is applied to each type of variable.
    When regression analysis is conducted in the correct causal order, the independent variables and error terms will exhibit independence. Conversely, if the regression is performed under an incorrect causal order, the independence of the explanatory variables and error terms is disrupted. By leveraging the dependency properties (where both residuals and explanatory variables share common error terms), it becomes possible to infer the causal order among the variables.
    Furthermore, for a given observed variable, any explanatory variable that remains independent of the residuals, regardless of the other variables considered, can be inferred as the first in the causal hierarchy.
    Or in other words, the lingam-direct method allows you to model continuous and mixed datasets.

    Parameters
    ----------
    random_state : int, optional (default=None)
        ``random_state`` is the seed used by the random number generator.
    prior_knowledge : array-like, shape (n_features, n_features), optional (default=None)
        Prior knowledge used for causal discovery, where ``n_features`` is the number of features.

        The elements of prior knowledge matrix are defined as follows [1]_:

        * ``0`` : :math:`x_i` does not have a directed path to :math:`x_j`
        * ``1`` : :math:`x_i` has a directed path to :math:`x_j`
        * ``-1`` : No prior knowledge is available to know if either of the two cases above (0 or 1) is true.
    apply_prior_knowledge_softly : boolean, optional (default=False)
        If True, apply prior knowledge softly.
    measure : {'pwling', 'kernel', 'pwling_fast'}, optional (default='pwling')
        Measure to evaluate independence: 'pwling' [2]_ or 'kernel' [1]_.
        For fast execution with GPU, 'pwling_fast' can be used (culingam is required).
    """
    out = {}

    # To run causal discovery, we create a DirectLiNGAM object and call the fit method.
    if config['method'] == 'direct-lingam':
        model = lingam.DirectLiNGAM(random_state=random_state, prior_knowledge=prior_knowledge, apply_prior_knowledge_softly=apply_prior_knowledge_softly, measure=measure)
    elif config['method'] == 'ica-lingam':
        model = lingam.ICALiNGAM(random_state=random_state)

    # Fit
    model.fit(df)

    # Also, using the adjacency_matrix_ properties, we can see the adjacency matrix as a result of the causal discovery.
    adjmat = pd.DataFrame(model.adjacency_matrix_.T, columns=df.columns.values, index=df.columns.values)
    adjmat.index.name = 'source'
    adjmat.columns.name = 'target'

    # Compute edges
    # out['model_edges'] = bn.utils.adjmat2vec(adjmat, min_weight=0, rem_weight=0, absolute=True)
    out['model_edges'] = bn.utils.adjmat2vec(adjmat.abs()>0)
    out['model_edges'] = list(zip(out['model_edges']['source'], out['model_edges']['target']))

    # Using the causal_order_ properties,
    # we can see the causal ordering as a result of the causal discovery.
    out['model'] = model
    out['adjmat'] = adjmat
    out['causal_order'] = list(df.columns[model.causal_order_])
    out['structure_scores'] = None
    out['config'] = config

    # Return
    return out
