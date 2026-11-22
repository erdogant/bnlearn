"""This is a module of bnlearn for the generation of synthetic data."""
# ------------------------------------
# Name        : sampling.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------
import logging
logger = logging.getLogger("bnlearn")
from pgmpy.sampling import BayesianModelSampling, GibbsSampling
from pgmpy.factors.discrete import State
from pgmpy.inference import VariableElimination
from pgmpy.models import LinearGaussianBayesianNetwork
import numpy as np
import networkx as nx
import pandas as pd
# import logging
# logging.getLogger("pgmpy").setLevel(logging.ERROR)

_original_from_records = pd.DataFrame.from_records.__func__

# Noise distributions that are available for linear-Gaussian models.
_NOISE_TYPES = ('gaussian', 'uniform')


# %% Patch
#   Patch pd.DataFrame.from_records itself. This is the single choke point
#   that every code path goes through, regardless of how _return_samples was
#   imported. If the data passed in is already a DataFrame, return it directly.
#   Otherwise, call the original from_records as normal.

@classmethod
def _patched_from_records(cls, data, *args, **kwargs):
    if isinstance(data, pd.DataFrame):
        return data
    return _original_from_records(cls, data, *args, **kwargs)

pd.DataFrame.from_records = _patched_from_records

# %% Sampling from model
def sampling(DAG, n=1000, methodtype='bayes', evidence=None, do=None, seed=None, noise='gaussian'):
    """Generate synthetic data using the joint distribution of the network.

    Parameters
    ----------
    DAG : dict
        Contains model and the adjmat of the DAG.
    methodtype : str (default: 'bayes')
        * 'bayes': Forward sampling using Bayesian. When ``evidence`` is
          provided, rejection sampling is used to draw samples that are
          consistent with the evidence.
        * 'gibbs' : Gibbs sampling (does not support ``evidence``).
        * 'auto': choose from model type (discrete / linear-gaussian / cg).
        * 'linear-gaussian', 'lg': sample from LinearGaussianBayesianNetwork.
        * 'cg', 'conditional-gaussian': sample mixed CG models.
    n : int, optional
        Number of samples to generate. The default is 1000.
    evidence : dict, optional
        Condition the samples on the given evidence, e.g. ``{'Rain': 1,
        'Cloudy': 0}``. Keys must be variable names in the model (case
        sensitive) and values the observed state. For continuous models,
        values may be numeric. Only supported for
        ``methodtype='bayes'`` (rejection) and continuous/CG paths. The default is
        None (unconditional sampling).
    do : dict, optional
        Interventions applied before sampling (continuous / CG / when the
        underlying model supports it). The default is None.
    seed : int, optional
        Random seed for continuous / CG sampling.
    noise : str (default: 'gaussian')
        Distribution of the noise terms of a linear-Gaussian model. It applies
        to linear-Gaussian models only, and any other model raises an error
        when ``noise`` is not 'gaussian'.
        * 'gaussian': Gaussian noise (sampled with pgmpy).
        * 'uniform': Uniform noise with mean zero and the same standard
          deviation as the Gaussian noise of each node. Variances and
          correlations stay the same and only the shape of the noise changes.
          Use this for LiNGAM-type methods, which need non-Gaussian noise.
          Conditioning on ``evidence`` is not supported with this noise.

    Returns
    -------
    df : pd.DataFrame().
        Dataframe containing sampled data from the input DAG model.

    Example
    -------
    >>> # Example 1
    >>>
    >>> # Import library
    >>> import bnlearn as bn
    >>> # Load DAG with model
    >>> DAG = bn.fetch('sprinkler')
    >>> # Sampling
    >>> df = bn.sampling(DAG, n=1000, methodtype='bayes')
    >>>
    >>> # Example 2:
    >>>
    >>> # Load example dataset
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>> edges = [('Cloudy', 'Sprinkler'),
    >>>         ('Cloudy', 'Rain'),
    >>>         ('Sprinkler', 'Wet_Grass'),
    >>>         ('Rain', 'Wet_Grass')]
    >>>
    >>> # Make the actual Bayesian DAG
    >>> DAG = bn.make_DAG(edges, methodtype='bayes')
    >>> # Fit model
    >>> model = bn.parameter_learning.fit(DAG, df, methodtype='bayes')
    >>> # Sampling using gibbs
    >>> df = bn.sampling(model, n=100, methodtype='gibbs')
    >>>
    >>> # Example 3: Conditional sampling
    >>>
    >>> # Draw samples in which it is raining and not cloudy
    >>> df = bn.sampling(model, n=100, evidence={'Rain': 1, 'Cloudy': 0})
    >>>
    >>> # Example 4: Continuous data with uniform noise
    >>>
    >>> DAG = bn.fetch('garden')
    >>> df = bn.sampling(DAG, n=1000, seed=0, noise='uniform')

    """
    if n<=0: raise ValueError('Number of samples (n) must be 1 or larger!')
    if noise not in _NOISE_TYPES:
        raise ValueError('[bnlearn] >noise [%s] is unknown. Use one of %s.' %(noise, list(_NOISE_TYPES)))
    if DAG is None or not isinstance(DAG, dict) or DAG.get('model') is None:
        raise ValueError('The input model (DAG) must be a bnlearn model dict with a fitted model.')

    model = DAG.get('model')
    is_lg = isinstance(model, LinearGaussianBayesianNetwork) or 'LinearGaussian' in type(model).__name__
    is_cg = bool(DAG.get('continuous_cpds'))

    # Resolve methodtype='auto' from model contents
    if methodtype == 'auto':
        if is_cg:
            methodtype = 'cg'
        elif is_lg:
            methodtype = 'linear-gaussian'
        else:
            methodtype = 'bayes'

    # Backward-compatible default: if users keep methodtype='bayes' but provide
    # a continuous model, route to the matching sampler instead of failing in
    # the discrete pgmpy sampler.
    if methodtype == 'bayes' and is_cg:
        logger.info('Detected conditional-Gaussian model; switching sampling method to "cg".')
        methodtype = 'cg'
    elif methodtype == 'bayes' and is_lg:
        logger.info('Detected linear-Gaussian model; switching sampling method to "linear-gaussian".')
        methodtype = 'linear-gaussian'

    # The noise type only exists for linear-Gaussian models. Raise instead of
    # ignoring it, so that a data set is never sampled with another noise than requested.
    if noise != 'gaussian' and methodtype not in ('linear-gaussian', 'lg'):
        raise ValueError("[bnlearn] >noise='%s' is only supported for linear-Gaussian models, and the model is sampled with methodtype [%s]." %(noise, methodtype))

    # --- Continuous: Linear Gaussian ---
    if methodtype in ('linear-gaussian', 'lg'):
        return _sample_linear_gaussian(DAG, n=n, evidence=evidence, do=do, seed=seed, noise=noise)

    # --- Mixed: Conditional Gaussian ---
    if methodtype in ('cg', 'conditional-gaussian'):
        return _sample_cg(DAG, n=n, evidence=evidence, do=do, seed=seed)

    # --- Discrete (original path) ---
    if 'bayesiannetwork' not in str(type(DAG['model'])).lower():
        raise ValueError('The input model (DAG) must contain BayesianNetwork.')

    if len(DAG['model'].get_cpds())==0:
        raise Exception('[bnlearn] >Error! This is a Bayesian DAG containing only edges, and no CPDs. Tip: you need to specify or learn the CPDs. Try: DAG=bn.parameter_learning.fit(DAG, df). At this point you can make a plot with: bn.plot(DAG).')

    if methodtype=='bayes':
        infer_model = BayesianModelSampling(DAG['model'])
        if evidence is None:
            logger.info('Bayesian forward sampling for %.0d samples..' %(n))
            df = infer_model.forward_sample(size=n, seed=None, show_progress=logger.isEnabledFor(logging.INFO))
        else:
            states = _evidence_as_states(evidence, DAG['model'])
            if not _evidence_is_possible(evidence, DAG['model']):
                raise ValueError('[bnlearn] >evidence %s has zero probability under the model. Rejection sampling cannot produce matching samples.' %(evidence))
            logger.info('Bayesian rejection sampling for %.0d samples conditioned on %.0d evidence variable(s)..' %(n, len(states)))
            df = infer_model.rejection_sample(evidence=states, size=n, seed=None, show_progress=logger.isEnabledFor(logging.INFO))
    elif methodtype=='gibbs':
        if evidence is not None:
            raise ValueError("[bnlearn] >Gibbs sampling does not support conditioning on evidence. Use methodtype='bayes' together with evidence=... for conditional (rejection) sampling.")
        logger.info('Gibbs sampling for %.0d samples..' %(n))
        # Gibbs sampling
        gibbs = GibbsSampling(DAG['model'])
        df = gibbs.sample(size=n, seed=None)
    else:
        raise ValueError('[bnlearn] >Sampling methodtype [%s] is unknown. Use "bayes", "gibbs", "linear-gaussian", "cg", or "auto".' %(methodtype))
    return df


def _sample_linear_gaussian(DAG, n=1000, evidence=None, do=None, seed=None, noise='gaussian'):
    """Sample from a fitted LinearGaussianBayesianNetwork."""
    lg = DAG['model']
    if not isinstance(lg, LinearGaussianBayesianNetwork) and 'LinearGaussian' not in type(lg).__name__:
        raise ValueError('[bnlearn] >linear-gaussian sampling requires a LinearGaussianBayesianNetwork.')
    logger.info('Linear-Gaussian sampling for %.0d samples with %s noise..' % (n, noise))
    if noise == 'gaussian':
        return lg.simulate(n_samples=n, do=do or None, evidence=evidence or None, seed=seed)
    if evidence:
        raise ValueError("[bnlearn] >Conditioning on evidence is only supported with noise='gaussian'. With %s noise the conditional distribution is not Gaussian, and it cannot be sampled exactly." % noise)
    return _simulate_linear_non_gaussian(lg, n=n, do=do, seed=seed, noise=noise)


def _simulate_linear_non_gaussian(lg, n=1000, do=None, seed=None, noise='uniform'):
    """Forward sampling of a linear model with non-Gaussian noise.

    Every node is its intercept plus the weighted parents plus noise. The noise
    has mean zero and the standard deviation (``std``) stored in the CPD of the
    node, so that the model has the same variances as with Gaussian noise.
    Nodes in ``do`` are set to a constant and ignore their parents (intervention).
    """
    rng = np.random.default_rng(seed)
    do = dict(do or {})
    unknown = [v for v in do if v not in lg.nodes()]
    if len(unknown) > 0:
        raise ValueError('[bnlearn] >do variable(s) %s are not in the model (case sensitive!). Available nodes: %s' % (unknown, sorted(lg.nodes())))

    data = {}
    for node in nx.topological_sort(lg):
        if node in do:
            data[node] = np.full(n, float(do[node]))
            continue
        cpd = lg.get_cpds(node)
        parents = list(cpd.evidence or [])
        beta = np.asarray(cpd.beta, dtype=float)
        if len(beta) != len(parents) + 1:
            raise ValueError('[bnlearn] >CPD of [%s] has %d coefficients, expected an intercept plus %d parents.' % (node, len(beta), len(parents)))
        mean = np.full(n, beta[0])
        for b, p in zip(beta[1:], parents):
            mean = mean + b * data[p]
        data[node] = mean + _draw_noise(rng, noise, float(cpd.std), n)
    return pd.DataFrame(data)


def _draw_noise(rng, noise, std, n):
    """Draw n noise values with mean zero and standard deviation std."""
    if noise == 'uniform':
        half_width = std * np.sqrt(3)  # a uniform(-a, a) has standard deviation a / sqrt(3)
        return rng.uniform(-half_width, half_width, n)
    raise ValueError('[bnlearn] >noise [%s] is unknown. Use one of %s.' % (noise, list(_NOISE_TYPES)))


def _sample_cg(DAG, n=1000, evidence=None, do=None, seed=None):
    """Sample mixed CG: discrete forward/rejection, then continuous local Gaussians."""
    from bnlearn.inference import _cg_cpd_map, _cg_mean_std

    rng = np.random.default_rng(seed)
    evidence = dict(evidence or {})
    do = dict(do or {})
    continuous_cpds = DAG.get('continuous_cpds') or []
    cpd_map = _cg_cpd_map(continuous_cpds)
    disc_model = DAG.get('model')
    cfg = DAG.get('config') or {}
    discrete_cols = list(cfg.get('discrete_cols') or [])
    continuous_cols = list(cfg.get('continuous_cols') or list(cpd_map.keys()))

    logger.info('Conditional-Gaussian sampling for %.0d samples..' % n)
    # Discrete part
    if disc_model is not None and discrete_cols:
        disc_do = {k: v for k, v in do.items() if k in discrete_cols}
        disc_ev = {k: v for k, v in evidence.items() if k in discrete_cols}
        m = disc_model
        if disc_do:
            m = m.do(list(disc_do.keys()))
        sampler = BayesianModelSampling(m)
        samp_ev = {**disc_do, **disc_ev}
        if samp_ev:
            try:
                states = _evidence_as_states(samp_ev, m)
                df_disc = sampler.rejection_sample(evidence=states, size=n, seed=seed, show_progress=logger.isEnabledFor(logging.INFO))
            except Exception:
                df_disc = sampler.forward_sample(size=n, seed=seed, show_progress=logger.isEnabledFor(logging.INFO))
                for k, v in samp_ev.items():
                    df_disc[k] = v
        else:
            df_disc = sampler.forward_sample(size=n, seed=seed, show_progress=logger.isEnabledFor(logging.INFO))
    else:
        df_disc = pd.DataFrame(index=range(n))

    df = df_disc.copy()
    pending = [c for c in continuous_cols if c in cpd_map]
    resolved = set(df.columns)
    for k, v in {**do, **evidence}.items():
        if k in continuous_cols:
            df[k] = float(v)
            resolved.add(k)
            if k in pending:
                pending.remove(k)

    safety = 0
    while pending and safety < len(cpd_map) + 5:
        safety += 1
        progress = False
        for v in list(pending):
            local = cpd_map[v]
            need = list(local['disc_parents']) + list(local['cont_parents'])
            if not all((p in resolved) or (p in df.columns) for p in need):
                continue
            means, stds = [], []
            for i in range(n):
                row_ev = {}
                for p in need:
                    if p in df.columns:
                        row_ev[p] = df.iloc[i][p]
                    elif p in evidence:
                        row_ev[p] = evidence[p]
                    elif p in do:
                        row_ev[p] = do[p]
                try:
                    mu, std = _cg_mean_std(local, row_ev)
                except Exception:
                    mu, std = 0.0, 1.0
                means.append(mu)
                stds.append(std)
            df[v] = rng.normal(loc=np.asarray(means), scale=np.maximum(np.asarray(stds), 1e-12))
            resolved.add(v)
            pending.remove(v)
            progress = True
        if not progress:
            break

    for v in pending:
        logger.warning('Warning: could not sample CG node "%s".' % v)
        df[v] = np.nan
    return df


# %% Convert an evidence dict into pgmpy State tuples
def _evidence_as_states(evidence, model):
    """Convert an evidence dict {variable: state} into a list of pgmpy State tuples.

    Each variable is checked against the model, and each requested state against
    that variable's state space. Impossible evidence (an unknown variable or a
    state that the variable can never take) therefore fails fast with a clear
    message instead of hanging the rejection sampler, which would otherwise loop
    forever waiting to accept a sample that can never occur.
    """
    if not isinstance(evidence, dict):
        raise TypeError('[bnlearn] >evidence must be a dict of {variable: state}, e.g. {"Rain": 1}.')
    nodes = set(model.nodes())
    unknown = [var for var in evidence if var not in nodes]
    if len(unknown)>0:
        raise ValueError('[bnlearn] >evidence variable(s) %s are not in the model (case sensitive!). Available nodes: %s' %(unknown, sorted(nodes)))

    states = []
    for var, state in evidence.items():
        valid_states = model.get_cpds(var).state_names[var]
        if state not in valid_states:
            raise ValueError('[bnlearn] >evidence state [%s=%s] is not a valid state for variable [%s]. Valid states: %s' %(var, state, var, valid_states))
        states.append(State(var, state))
    return states


def _evidence_is_possible(evidence, model):
    """Return whether the joint evidence has non-zero probability."""
    if len(evidence) == 0:
        return True

    infer_model = VariableElimination(model)
    observed = {}
    for var, state in evidence.items():
        distribution = infer_model.query(variables=[var], evidence=observed, show_progress=False)
        state_number = distribution.get_state_no(var, state)
        # Check each conditional factor directly. Multiplying the factors can
        # underflow and incorrectly classify very unlikely evidence as impossible.
        if distribution.values[state_number] == 0:
            return False
        observed[var] = state
    return True
