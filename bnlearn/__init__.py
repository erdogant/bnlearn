# --------------------------------------------------------------------------
# bnlearn initialization
# --------------------------------------------------------------------------

# --- Windows + Python >= 3.12 joblib/loky crash hotfix ---------------------
import sys
import platform
import warnings
import logging
logging.getLogger('pgmpy').setLevel(logging.ERROR)

# Package logger (standard library levels). Default = INFO.
logging.TRACE = 5
logging.addLevelName(logging.TRACE, 'TRACE')

logger = logging.getLogger('bnlearn')
_log_handler = logging.StreamHandler()
_fmt = '[{asctime}] [{name}] [{levelname}] {message}'
_formatter = logging.Formatter(fmt=_fmt, style='{', datefmt='%d-%m-%Y %H:%M:%S')
_log_handler.setFormatter(_formatter)
_log_handler.setLevel(logging.DEBUG)
logger.addHandler(_log_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

_IS_WINDOWS = platform.system() == "Windows"
_PYTHON_MAJOR = sys.version_info.major
_PYTHON_MINOR = sys.version_info.minor
_PYTHON_BROKEN = _IS_WINDOWS and (_PYTHON_MAJOR == 3 and _PYTHON_MINOR >= 12)

if _PYTHON_BROKEN:
    try:
        from joblib import parallel_backend
        parallel_backend("threading")  # Avoid loky resource tracker bug
        # warnings.warn(f"[bnlearn] Using 'threading' backend instead of 'loky' because Windows + Python {sys.version.split()[0]} causes joblib/loky crashes.", RuntimeWarning)
    except Exception as e:
        warnings.warn(f"[bnlearn] Failed to set joblib threading backend: {e}", RuntimeWarning)
# --------------------------------------------------------------------------

# Suppress pgmpy SyntaxWarnings
warnings.filterwarnings("ignore", category=SyntaxWarning, module="pgmpy")
# bnlearn uses pgmpy.structure_score, but pgmpy.inference (pgmpy 1.1.2) imports the deprecated module by itself.
warnings.filterwarnings("ignore", category=FutureWarning, message="`pgmpy.estimators.StructureScore` is deprecated")

# Some broken pyarrow builds (seen on Windows/Python 3.14 envs) miss
# ``pyarrow.__version__``. Pandas accesses this attribute during import and
# raises AttributeError if absent, which then blocks ``import bnlearn``.
try:
    import pyarrow as _pa
    if not hasattr(_pa, "__version__"):
        _pa.__version__ = "0.0.0"
        warnings.warn(
            "[bnlearn] Detected pyarrow without __version__; set fallback "
            "version to keep pandas import working. Consider reinstalling pyarrow.",
            RuntimeWarning,
        )
except Exception:
    # No pyarrow installed (or import failed) is acceptable here; pandas handles it.
    pass

# --------------------------------------------------------------------------
# Imports
# --------------------------------------------------------------------------
from bnlearn.bnlearn import (
    to_bayesiannetwork,
    make_DAG,
    print_CPD,
    fetch,
    import_DAG,
    example,
    to_undirected,
    compare,
    dag2adjmat,
    topological_sort,
    predict,
    query2df,
    independence_test,
    save,
    load,
    check_model,
    structure_scores,
    get_parents,
    generate_cpt,
    build_cpts_from_structure,
    convert_edges_with_time_slice,
    sampling,
    # cpd_to_dataframe,
    # dataframe_to_cpd,
)

from bnlearn.utils import (
    system_info,
    df2onehot,
    vec2adjmat,
    adjmat2vec,
    vec2df,
    adjmat2dict,
    filter_df,
    set_logger,
    get_logger,
    tiers2blacklist,
    dedup,
    _normalize_weights,
)

from bnlearn.plot import (
    plot,
    plot_stability,
    plot_graphviz,
    get_node_properties,
    get_edge_properties,
    compute_logp,
    hierarchical_layout,
    normalize_independence_frame,
)

# Import functions
import bnlearn.structure_learning as structure_learning
import bnlearn.parameter_learning as parameter_learning
import bnlearn.inference as inference
import bnlearn.network as network
import bnlearn.confmatrix as confmatrix
import bnlearn.impute as impute
from bnlearn.impute import knn_imputer, mice_imputer
from bnlearn.discretize import discretize, discretize_value
from bnlearn.learn_discrete_bayes_net import discretize_all
from bnlearn.sampling import sampling
from bnlearn.strength import boot_strength, averaged_network, arc_strength
from bnlearn.crossval import cross_validate, log_likelihood
from bnlearn.structural_em import structural_em
from bnlearn.network import cpdag, shd, sid, edge_metrics
from bnlearn.export import export_model
from bnlearn.parameter_learning import check_parameters


from packaging import version

__author__ = 'Erdogan Tasksen'
__email__ = 'erdogant@gmail.com'
__version__ = '1.3.4'

import pgmpy
# Check version pgmpy
if version.parse(pgmpy.__version__) < version.parse("1.1.2"):
    raise ImportError('[bnlearn] >Error: This release requires pgmpy version >= 1.1.2. Try to: <pip install -U "pgmpy>=1.1.2,<1.2">')

# Version check
import matplotlib
if not version.parse(matplotlib.__version__) >= version.parse("3.3.4"):
    raise ImportError('[bnlearn] >Error: Matplotlib version should be >= v3.3.4\nTry to: pip install -U matplotlib')

import networkx as nx
if version.parse(nx.__version__) < version.parse("2.7.1"):
    raise ImportError('[bnlearn] >Error: networkx version should be > 2.7.1\nTry to: pip install -U networkx')

import numpy as np
if version.parse(np.__version__) < version.parse("1.24.1"):
    raise ImportError('[bnlearn] >Error: numpy version should be > 1.24.1\nTry to: pip install -U numpy')

# module level doc-string
__doc__ = """
bnlearn - bnlearn is an Python package for learning the graphical structure of Bayesian networks, estimate their parameters, perform inference, sampling and comparing networks.
================================================================================================================================================================================

Description
-----------
* Learning a Bayesian network can be split into:
    * Structure learning: Given a set of data samples, estimate a DAG that captures the dependencies between the variables.
    * Parameter learning: Given a set of data samples and a DAG that captures the dependencies between the variables.
    * Making inferences.
    * Parameter and structure learning is for *discrete* nodes
        * Score-based structure estimation (BIC/BDeu/K2 score; exhaustive search, hill climb/tabu search)
        * Constraint-based structure estimation (PC)
        * Hybrid structure estimation (MMHC, H2PC, RSMAX2, or hill climb search within an HNET skeleton)

Example
-------
>>> # Import library
>>> import bnlearn as bn
>>> bn.set_logger('info')   # or 'info', 'warning', 'error', 'trace', None
>>>
>>> model = bn.fetch('sprinkler')
>>>
>>> # Print CPDs
>>> bn.print_CPD(model)
>>>
>>> # Plot DAG
>>> bn.plot(model)
>>>
>>> # Sampling using DAG and CPDs
>>> df = bn.sampling(model)
>>>
>>> # Do the inference
>>> q1 = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Rain':1, 'Sprinkler':0, 'Cloudy':1})
>>> q2 = bn.inference.fit(model, variables=['Wet_Grass','Rain'], evidence={'Sprinkler':1})
>>>
>>> # Structure learning
>>> model_sl = bn.structure_learning.fit(df)
>>> # Compute edge strength using chi-square independence test
>>> model_sl = bn.independence_test(model_sl, df)
>>> # Plot DAG
>>> bn.plot(model_sl, output='static')
>>>
>>> # Parameter learning
>>> model_pl = bn.parameter_learning.fit(model_sl, df)
>>> # Compute edge strength using chi-square independence test
>>> model_pl = bn.independence_test(model_pl, df)
>>> # Plot DAG
>>> bn.plot(model_pl, output='static', title='Structure learning with independence test')
>>>
>>> # Compare networks
>>> scores, adjmat = bn.compare(model_sl, model)

References
----------
* Blog: https://erdogant.github.io/bnlearn/pages/html/Documentation.html#medium-blog-posts
* Github: https://github.com/erdogant/bnlearn
* Documentation: https://erdogant.github.io/bnlearn/

"""
