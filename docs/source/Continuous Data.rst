Modelling Continuous Datasets
=========================================

Learning Bayesian Networks from continuous data is more challenging than learning from purely discrete variables.
In practice, there are several approaches to model continuous and hybrid datasets, each making different assumptions about the underlying data.

In ``bnlearn``, the following options are available to work with continuous datasets:

1. Analyze directly your continuous variables using Gaussian Bayesian Networks.
    * Learn the network structure directly from continuous data without discretization by assuming that each variable follows a Gaussian distribution conditioned on its parents. Parent-child relationships are modelled using linear regression, making this approach suitable for continuous datasets with approximately linear dependencies.
    * loglik-g — Multivariate Gaussian log-likelihood.
    * aic-g — Akaike Information Criterion (AIC) for Gaussian Bayesian Networks.
    * bic-g — Bayesian Information Criterion (BIC) for Gaussian Bayesian Networks.
2. Probability density discretization.
    * Fit an appropriate probability distribution to each continuous variable and discretize the data based on the estimated density.
3. Bayesian discretization.
    * Automatically discretize continuous variables using a principled Bayesian discretization algorithm that considers the dependency structure of the network.
4. Expert-knowledge discretization.
    * Discretization your data based on expert knowledge by thresholding manually. This provides full control over the discretization process and is often preferred when meaningful boundaries are known.

The Gaussian scores are available for score-based structure learning algorithms such as Hill Climbing and Exhaustive Search, and provide an alternative to discretization when the assumptions of a linear Gaussian model are appropriate.




Linear Gaussian Bayesian Networks
=========================================

An alternative to discretizing continuous variables is to model them directly using a **Linear Gaussian Bayesian Network (LGBN)**.
In this approach, every variable is assumed to follow a Gaussian distribution conditioned on its parent variables, where the conditional mean is modelled as a linear combination of the parents.

More formally, for a variable :math:`X_i` with parents :math:`Pa(X_i)`, the model assumes

.. math::

    X_i = \beta_0 + \sum_{j \in Pa(X_i)} \beta_j X_j + \epsilon,

where :math:`\epsilon \sim \mathcal{N}(0,\sigma^2)` is Gaussian noise.
The structure learning algorithm searches for the directed acyclic graph (DAG) that maximizes a decomposable scoring function computed from these local linear regressions.


Multivariate Gaussian log-likelihood
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* `loglik-g` — **Multivariate Gaussian log-likelihood**. Maximizes the likelihood of the observed data under the assumed linear Gaussian model. Since model complexity is not penalized, this score generally prefers denser networks and is therefore primarily useful for evaluating or comparing fixed network structures.

AIC-Gaussian
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* `aic-g` — **Akaike Information Criterion (AIC)**. Extends the Gaussian log-likelihood with a complexity penalty based on the number of estimated parameters. Compared to BIC, AIC typically favours slightly larger and more complex networks.

BIC-Gaussian
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* `bic-g` — **Bayesian Information Criterion (BIC)**. Applies a stronger complexity penalty that increases with the sample size, often resulting in sparser network structures. BIC is generally the preferred default score for continuous Bayesian network structure learning.

These Gaussian score functions can be used with score-based structure learning algorithms such as **Hill Climbing** and **Exhaustive Search**:


.. code-block:: python

    # Import libraries
    import bnlearn as bn

    # Load dataset
    df = bn.fetch(name='auto_mpg', as_dataframe=True)

    # Perform structure learning
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
    # model = bn.structure_learning.fit(df, methodtype='hc', scoretype='aic-g')
    # model = bn.structure_learning.fit(df, methodtype='hc', scoretype='loglik-g')

    # Compute edge strength
    model = bn.independence_test(model, df, prune=True)

    # Create visualizations
    bn.plot(model)
    dotgraph = bn.plot(model, output='graphviz')
    dotgraph
    dotgraph.view(filename=r'dotgraph_auto_mpg_bic_g')

Linear Gaussian Bayesian Networks provide an attractive alternative to discretization when the relationships between variables are approximately linear and the Gaussian assumption is reasonable. When these assumptions are violated, discretization or more advanced hybrid Bayesian network models may provide better results.


.. |fig6a| image:: ../figs/dotgraph_auto_mpg_bic_g.png
   :scale: 50%

.. table::
   :align: center

   +----------+
   | |fig6a|  |
   +----------+





LiNGAM-based Methods
=========================================

Bnlearn includes LiNGAM-based methods which estimate Linear, Non-Gaussian Acyclic Models from observed data. These methods assume non-Gaussianity of the noise terms in the causal model. Various methods have been developed and published, of which Bnlearn includes two: ICA-based LiNGAM [1]_ and DirectLiNGAM [2]_. The following three methods are not included: VAR-LiNGAM [3]_, RCD [4]_, and CAM-UV [5]_.

.. [1] Shimizu, S., Hoyer, P. O., Hyvarinen, A., Kerminen, A., & Jordan, M. (2006). A linear non-Gaussian acyclic model for causal discovery. Journal of Machine Learning Research, 7(10).
.. [2] Shimizu, S., Inazumi, T., Sogawa, Y., Hyvarinen, A., Kawahara, Y., Washio, T., ... & Bollen, K. (2011). DirectLiNGAM: A direct method for learning a linear non-Gaussian structural equation model. The Journal of Machine Learning Research, 12, 1225-1248.
.. [3] Hyvarinen, A., Zhang, K., Shimizu, S., & Hoyer, P. O. (2010). Estimation of a structural vector autoregression model using non-gaussianity. Journal of Machine Learning Research, 11(5).
.. [4] Maeda, T. N., & Shimizu, S. (2020, June). RCD: Repetitive causal discovery of linear non-Gaussian acyclic models with latent confounders. In International Conference on Artificial Intelligence and Statistics (pp. 735-745). PMLR.
.. [5] Maeda, T. N., & Shimizu, S. (2021). Causal Additive Models with Unobserved Variables. UAI.

Toy Example
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To demonstrate how LiNGAM works, let's create a small toy example with six variables. The goal of this dataset is to demonstrate the contribution of different variables and their causal impact on other variables. All variables must be consistent, as in any other dataset. The sample size is set to n=1000 with a uniform distribution. If the number of samples is much smaller (e.g., in the tens), the method becomes less reliable due to insufficient information to determine causality.

We will establish dependencies between variables and then allow the model to infer the original values:

1. Step 1: ``x3`` is the root node and is initialized with a uniform distribution.
2. Step 2: ``x0`` and ``x2`` are created by multiplying with the values of ``x3``, making them dependent on ``x3``.
3. Step 3: ``x5`` is created by multiplying with the values of ``x0``, making it dependent on ``x0``.
4. Step 4: ``x1`` and ``x4`` are created by multiplying with the values of ``x0``, making them dependent on ``x0``.

.. |fig8a| image:: ../figs/fig_lingam_example_input.png

.. table::
   :align: center

   +----------+
   | |fig8a|  |
   +----------+

.. code-block:: python

    import numpy as np
    import pandas as pd
    from lingam.utils import make_dot

    # Number of samples
    n = 1000

    # Step 1: Initialize root node
    x3 = np.random.uniform(size=n)

    # Step 2: Create dependent variables
    x0 = 3.0 * x3 + np.random.uniform(size=n)
    x2 = 6.0 * x3 + np.random.uniform(size=n)

    # Step 3: Create further dependencies
    x5 = 4.0 * x0 + np.random.uniform(size=n)

    # Step 4: Create final dependencies
    x1 = 3.0 * x0 + 2.0 * x2 + np.random.uniform(size=n)
    x4 = 8.0 * x0 - 1.0 * x2 + np.random.uniform(size=n)

    # Create DataFrame
    df = pd.DataFrame(np.array([x0, x1, x2, x3, x4, x5]).T,
                     columns=['x0', 'x1', 'x2', 'x3', 'x4', 'x5'])
    df.head()

    # Define adjacency matrix
    m = np.array([[0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
                 [3.0, 0.0, 2.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 6.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                 [8.0, 0.0,-1.0, 0.0, 0.0, 0.0],
                 [4.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    dot = make_dot(m)
    dot

Structure learning can be applied with the direct-lingam method for fitting:

.. code-block:: python

    # Fit the model
    model = bn.structure_learning.fit(df, methodtype='direct-lingam')

    # Examine the output to see how well the dependency values are recovered
    print(model['adjmat'])
    # target        x0        x1       x2   x3        x4       x5
    # source
    # x0      0.000000  2.987320  0.00000  0.0  8.057757  3.99624
    # x1      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
    # x2      0.000000  2.010043  0.00000  0.0 -0.915306  0.00000
    # x3      2.971198  0.000000  5.98564  0.0 -0.704964  0.00000
    # x4      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
    # x5      0.000000  0.000000  0.00000  0.0  0.000000  0.00000

    # Visualize the model
    bn.plot(model)

    # Compute edge strength with chi-square test statistic
    model = bn.independence_test(model, df, prune=False)

    print(model['adjmat'])
    # target        x0        x1       x2   x3        x4       x5
    # source
    # x0      0.000000  2.987320  0.00000  0.0  8.057757  3.99624
    # x1      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
    # x2      0.000000  2.010043  0.00000  0.0 -0.915306  0.00000
    # x3      2.971198  0.000000  5.98564  0.0 -0.704964  0.00000
    # x4      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
    # x5      0.000000  0.000000  0.00000  0.0  0.000000  0.00000

    # Examine the causal ordering
    print(model['causal_order'])
    # ['x3', 'x0', 'x5', 'x2', 'x1', 'x4']

    # Visualize the causal graph
    bn.plot(model)

.. |fig7a| image:: ../figs/fig_lingam_example_1.png

.. table::
   :align: center

   +----------+
   | |fig7a|  |
   +----------+

This example nicely demonstrates that we can accurately capture the dependencies with the causal factors.

Direct-LiNGAM Method
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Direct-LiNGAM method 'direct-lingam' is a semi-parametric approach that assumes a linear relationship among observed variables while ensuring that the error terms follow a non-Gaussian distribution, with the constraint that the graph remains acyclic. This method involves repeated regression analysis and independence assessments using linear regression with least squares. In each regression, one variable serves as the dependent variable (outcome), while the other acts as the independent variable (predictor). This process is applied to each type of variable. When regression analysis is conducted in the correct causal order, the independent variables and error terms will exhibit independence. Conversely, if the regression is performed under an incorrect causal order, the independence of the explanatory variables and error terms is disrupted. By leveraging the dependency properties (where both residuals and explanatory variables share common error terms), it becomes possible to infer the causal order among the variables. Furthermore, for a given observed variable, any explanatory variable that remains independent of the residuals, regardless of the other variables considered, can be inferred as the first in the causal hierarchy.

When regression analysis is conducted in the correct causal order, the independent variables and error terms will exhibit independence. Conversely, if the regression is performed under an incorrect causal order, the independence of the explanatory variables and error terms is disrupted. By leveraging the dependency properties (where both residuals and explanatory variables share common error terms), it becomes possible to infer the causal order among the variables. Furthermore, for a given observed variable, any explanatory variable that remains independent of the residuals, regardless of the other variables considered, can be inferred as the first in the causal hierarchy.

In other words, the lingam-direct method allows you to model continuous and mixed datasets. A limitation is that causal discovery of structure learning is the endpoint when using this method. It is not possible to perform parameter learning and inferences.

.. code-block:: python

    # Import libraries
    import bnlearn as bn

    # Load dataset
    df = bn.fetch(name='auto_mpg', as_dataframe=True)
    del df['origin']

    # Perform structure learning
    model = bn.structure_learning.fit(df,
                                    methodtype='direct-lingam',
                                    params_lingam={'random_state': 2})

    # Compute edge strength
    model = bn.independence_test(model, df, prune=True)

    # Create visualizations
    bn.plot(model)
    dotgraph = bn.plot(model, output='graphviz')
    dotgraph
    dotgraph.view(filename=r'dotgraph_auto_mpg_lingam_direct')

Using the LINGAM method, the values on the edges describe the dependency using a multiplication factor of one variable to another. For example, Origin -> -10 -> Displacement tells us that Displacement has values that are a factor of -10 lower than origin.

.. |fig4b| image:: ../figs/fig_auto_mpg_lingam_b.png

.. table::
   :align: center

   +----------+
   | |fig4b|  |
   +----------+

ICA-LiNGAM Method
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ICA-LiNGAM method ('ica-lingam') is also from lingam and follows the same procedure.

.. code-block:: python

    # Import libraries
    import bnlearn as bn

    # Load dataset
    df = bn.fetch(name='auto_mpg', as_dataframe=True)
    del df['origin']

    # Perform structure learning
    model = bn.structure_learning.fit(df, methodtype='ica-lingam')

    # Compute edge strength
    model = bn.independence_test(model, df, prune=True)

    # Create visualizations
    bn.plot(model)
    dotgraph = bn.plot(model, output='graphviz')
    dotgraph
    dotgraph.view(filename=r'dotgraph_auto_mpg_lingam_ica')

.. |fig6b| image:: ../figs/fig_auto_mpg_lingam_ica_b.png

.. table::
   :align: center

   +----------+
   | |fig6b|  |
   +----------+

PC Method
=========================================

A different, but quite straightforward approach to building a DAG from data is identifying independencies in the dataset using hypothesis tests and then constructing a DAG (pattern) according to the identified independencies (Conditional Independence Tests). Independencies in the data can be identified using chi2 conditional independence tests.

The Constraint-Based PC Algorithm (named after Peter and Clark, its inventors) is a popular method in causal inference and Bayesian network learning. It is a type of constraint-based algorithm that uses conditional independence tests to build a causal graph from data. This algorithm is widely used to learn the structure of Bayesian networks and causal graphs by identifying relationships between variables.

DAG (pattern) construction involves three steps:
1. Construct an undirected skeleton
2. Orient compelled edges to obtain a partially directed acyclic graph
3. Extend the DAG pattern to a DAG by conservatively orienting the remaining edges

.. code-block:: python

    # Import libraries
    import bnlearn as bn

    # Load dataset
    df = bn.fetch(name='auto_mpg', as_dataframe=True)

    # Perform structure learning
    model = bn.structure_learning.fit(df, methodtype='pc')

    # Compute edge strength
    model = bn.independence_test(model, df, prune=True)

    # Create visualizations
    bn.plot(model)
    dotgraph = bn.plot(model, output='graphviz')
    dotgraph
    dotgraph.view(filename=r'dotgraph_auto_mpg_PC')

PC PDAG construction is only guaranteed to work under the assumption that the identified set of independencies is *faithful*, i.e. there exists a DAG that exactly corresponds to it. Spurious dependencies in the data set can cause the reported independencies to violate faithfulness. It can happen that the estimated PDAG does not have any faithful completions (i.e. edge orientations that do not introduce new v-structures). In that case a warning is issued.

.. |fig5b| image:: ../figs/fig_auto_mpg_PC_b.png

.. table::
   :align: center

   +----------+
   | |fig5b|  |
   +----------+




Columns that are almost identical
=========================================

Data sets often have the same measurement twice, for example in different units. Such columns hide each other's edges: structure learning can not tell which of the two is connected to the other variables. ``bn.dedup`` keeps the first of the columns with a correlation above the threshold.

.. code-block:: python

    # Remove continuous columns with an absolute correlation above 0.9 with an earlier column
    df = bn.dedup(df, threshold=0.9)

The removed columns are shown in the log. Look at these before you continue, because two variables can also be highly correlated since one causes the other.


Conditional Gaussian (Hybrid) Networks
=========================================

Many real datasets mix continuous sensor readings with discrete labels (for example failure indicators).
A **Conditional Gaussian (CG)** network models this hybrid setting:

* **Discrete nodes** keep standard conditional probability tables (CPTs), as in a discrete Bayesian network.
* **Continuous nodes** are modelled as linear Gaussian regressions on their parents.
* If a continuous node has discrete parents, it gets one set of regression coefficients and one residual standard deviation **per configuration** of those discrete parents.

This is the natural model when you want coefficient-level insight among continuous
variables, including under discrete regimes (e.g. sensor distributions given a
failure flag). A discrete node with continuous parents is modelled with a softmax regression,
so discrete targets can be conditioned on continuous evidence as well.

See :doc:`Mixed data` for a complete example, and a comparison of the structure learning methods for mixed data.

Structure scores for hybrid data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Score-based structure learning supports Conditional Gaussian scores. The scores do not depend on the unit of the variables, and scaling the data is not required:

* ``loglik-cg`` — Conditional Gaussian log-likelihood (no complexity penalty).
* ``aic-cg`` — AIC for Conditional Gaussian networks.
* ``bic-cg`` — BIC for Conditional Gaussian networks (preferred default for mixed data).
* ``ebic-cg`` — extended BIC, with an additional penalty for data with many variables.

A discrete node with continuous parents is scored with a logistic regression, the same model as in parameter learning.

You can also set ``scoretype='auto'``. bnlearn then detects discrete / continuous / mixed columns and selects ``bic``, ``bic-g``, or ``bic-cg`` accordingly.

Text, categorical and boolean columns are discrete, and columns with decimals (float) are continuous. An integer column is discrete if the number of distinct values is at most 10, or at most 5% of the number of rows. This means that a variable such as age in years can be handled as discrete in a large data set. Convert the column if this is not intended:

.. code-block:: python

    df['age'] = df['age'].astype(float)          # continuous
    df['region'] = df['region'].astype(str)      # discrete

A complete example:

.. code-block:: python

    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # Synthetic mixed data: discrete failure label + continuous torque
    rng = np.random.default_rng(42)
    n = 500
    fail = rng.integers(0, 2, size=n)
    torque = rng.normal(size=n) + fail * 1.5
    df = pd.DataFrame({'fail': fail, 'torque': torque})

    # Structure learning with Conditional Gaussian BIC
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-cg')
    # Or let bnlearn choose the score from the data types:
    # model = bn.structure_learning.fit(df, methodtype='hc', scoretype='auto')

    bn.plot(model)


Parameter learning for continuous and hybrid models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After structure learning, estimate parameters with the matching method:

* ``methodtype='linear-gaussian'`` (alias ``'lg'``) — pure continuous data; fits a ``LinearGaussianBayesianNetwork``.
* ``methodtype='cg'`` (alias ``'conditional-gaussian'``) — mixed data; discrete CPTs plus configuration-specific linear Gaussians stored in ``continuous_cpds``.
* ``methodtype='auto'`` — chooses bayes / linear-gaussian / cg from detected column types.

.. code-block:: python

    import bnlearn as bn
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=0.4, size=n)
    df = pd.DataFrame({'X': x, 'Y': y})

    # Continuous structure + linear-Gaussian parameters
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
    model = bn.parameter_learning.fit(model, df, methodtype='linear-gaussian')

    # Mixed example
    fail = rng.integers(0, 2, size=n)
    torque = rng.normal(size=n) + fail * 2.0
    df_mix = pd.DataFrame({'fail': fail, 'torque': torque})
    model_mix = bn.structure_learning.fit(df_mix, methodtype='hc', scoretype='bic-cg')
    model_mix = bn.parameter_learning.fit(model_mix, df_mix, methodtype='cg')
    # model_mix['continuous_cpds'] holds the CG local regressions


Inference on continuous and hybrid models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``bn.inference.fit`` routes automatically:

* Discrete Bayesian networks → Variable Elimination (``fit_discrete``).
* Linear-Gaussian models → conditional means, standard deviations and intervals (``fit_continuous``).
* Conditional-Gaussian models → Variable Elimination when only discrete nodes are involved, otherwise likelihood weighting.

.. code-block:: python

    # Query continuous Y given X (linear-Gaussian model from above)
    q = bn.inference.fit(model, variables=['Y'], evidence={'X': 0.5})
    print(q.means)   # conditional mean of Y

    # Intervention: set X by do-operator
    q_do = bn.inference.fit(model, variables=['Y'], do={'X': 1.0})

    # CG: continuous node given discrete evidence (supported)
    q_cg = bn.inference.fit(model_mix, variables=['torque'], evidence={'fail': 1})


Discrete targets with continuous evidence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A CG model can answer questions such as ``P(Machine failure | Torque [Nm] = 40)``, where failure is discrete and torque
is continuous. These queries use likelihood weighting, so the result is approximate. Set ``n_samples`` and ``seed``.

.. code-block:: python

    # Probability table of failure at a torque of 1.0
    q = bn.inference.fit(model_mix, variables=['fail'], evidence={'torque': 1.0}, seed=0)

    # Probability of an event or range
    p = bn.inference.probability(model_mix, event={'torque': ('>', 2)}, evidence={'fail': 1}, seed=0)

Discretizing (``bn.discretize``) is an alternative when the relation is not linear, or when fixed
thresholds are easier to explain. See :doc:`Discretizing` and :doc:`Inference`.


Sampling from continuous and hybrid models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``bn.sampling`` supports continuous and CG models in addition to discrete forward / Gibbs sampling:

* ``methodtype='linear-gaussian'`` (or ``'lg'``)
* ``methodtype='cg'`` (or ``'conditional-gaussian'``)
* ``methodtype='auto'`` — detect type from the fitted model

.. code-block:: python

    # Samples from a linear-Gaussian network
    df_s = bn.sampling(model, n=200, methodtype='linear-gaussian', seed=0)

    # Samples from a Conditional-Gaussian network
    df_s = bn.sampling(model_mix, n=200, methodtype='cg', seed=0)

    # Or let bnlearn detect the model type
    df_s = bn.sampling(model, n=200, methodtype='auto')


See also :doc:`Structure learning`, :doc:`Parameter learning`, :doc:`Inference`, and :doc:`Sampling` for discrete workflows and further options.




.. include:: add_bottom.add
