.. _parameter-learning-main:

Parameter learning
==================

Parameter learning is the task of estimating the values of Conditional Probability Distributions (CPDs). This process involves analyzing the frequency of variable states in the data. When variables are dependent on parent nodes, these counts are performed conditionally for each parent configuration.

Currently, the library supports parameter learning for *discrete* nodes using two main approaches:

1. Maximum Likelihood Estimation (MLE)
2. Bayesian Estimation

Maximum Likelihood Estimation
-----------------------------------------

MLE estimates the parameters by maximizing the likelihood of the observed data. However, it can overfit the data, especially when dealing with small datasets.

While very straightforward, the ML estimator has the problem of *overfitting* to the data. If the observed data is not representative for the underlying distribution, ML estimations will be extremely far off. When estimating parameters for Bayesian networks, lack of data is a frequent problem. Even if the total sample size is very large, the fact that state counts are done conditionally for each parents configuration causes immense fragmentation. If a variable has 3 parents that can each take 10 states, then state counts will be done separately for `10^3 = 1000` parents configurations. This makes MLE very fragile and unstable for learning Bayesian Network parameters. A way to mitigate MLE's overfitting is *Bayesian Parameter Estimation*.

Bayesian Parameter Estimation
-----------------------------------------

Bayesian Parameter Estimation incorporates prior beliefs about the distributions of variables. This helps prevent overfitting and provides more robust parameter estimates.

One can think of the priors as consisting in *pseudo state counts*, that are added to the actual counts before normalization. Unless one wants to encode specific beliefs about the distributions of the variables, one commonly chooses uniform priors, i.e. ones that deem all states equiprobable.

A very simple prior is the so-called *K2* prior, which simply adds "1" to the count of every single state. A somewhat more sensible choice of prior is *BDeu* (Bayesian Dirichlet equivalent uniform prior). For BDeu we need to specify an *equivalent sample size* "N" and then the pseudo-counts are the equivalent of having observed `N` uniform samples of each variable (and each parent configuration).

Parameter Learning Examples
=========================================

Example 1: Sprinkler Dataset
-----------------------------------------

For this example, we will be investigating the sprinkler dataset. This is a very simple dataset with 4 variables and each variable can contain value [1] or [0]. The question we can ask: What are the parameters for the DAG given a dataset? Note that this dataset is already pre-processed and no missing values are present. We need both a directed acyclic graph (DAG) and dataset with the same variables. The idea is to link the dataset with the DAG.

Let's bring in our dataset:

.. code-block:: python

    import bnlearn
    df = bnlearn.fetch(as_dataframe=True)
    df.head()

.. table::

    +--------+-----------+------+-------------+
    |Cloudy  | Sprinkler | Rain |  Wet_Grass  |
    +========+===========+======+=============+
    |    0   |      1    |  0   |      1      |
    +--------+-----------+------+-------------+
    |    1   |      1    |  1   |      1      |
    +--------+-----------+------+-------------+
    |    1   |      0    |  1   |      1      |
    +--------+-----------+------+-------------+
    |    ... |      ...  | ...  |     ...     |
    +--------+-----------+------+-------------+
    |    0   |      0    |  0   |      0      |
    +--------+-----------+------+-------------+
    |    1   |      0    |  0   |      0      |
    +--------+-----------+------+-------------+
    |    1   |      0    |  1   |      1      |
    +--------+-----------+------+-------------+

Next, we import the DAG structure:

.. code-block:: python

    DAG = bnlearn.fetch('sprinkler', with_cpt=False)
    print(DAG)

.. table::

    +-----------+--------+-----------+-------+-----------+
    |           | Cloudy | Sprinkler | Rain  | Wet_Grass |
    +===========+========+===========+=======+===========+
    | Cloudy    | False  | True      | True  | False     |
    +-----------+--------+-----------+-------+-----------+
    | Sprinkler | False  | False     | False | True      |
    +-----------+--------+-----------+-------+-----------+
    | Rain      | False  | False     | False | True      |
    +-----------+--------+-----------+-------+-----------+
    | Wet_Grass | False  | False     | False | False     |
    +-----------+--------+-----------+-------+-----------+

Visualize the DAG:

.. code-block:: python

    bnlearn.plot(DAG)

.. _fig-pl:

.. figure:: ../figs/fig_sprinkler_sl.png

    DAG of the Sprinkler dataset.

Suppose we observed **N** "cloudy" occurrences among a total of "all clouds", so we might guess that about "50%" of "cloudy" are "sprinkler" or so. According to MLE, we should fill the CPDs in such a way, that P(data|model) is maximal. This is achieved when using the *relative frequencies*. From the *bnlearn* library, we'll need the :class:`~bnlearn.parameter_learning.fit` for this exercise:

.. code-block:: python

    DAG_update = bnlearn.parameter_learning.fit(DAG, df)

The learned CPDs are:

CPD of Cloudy:
    +-----------+-------+
    | Cloudy(0) | 0.494 |
    +===========+=======+
    | Cloudy(1) | 0.506 |
    +-----------+-------+

CPD of Sprinkler:
    +--------------+-------------+----------+
    | Cloudy       | Cloudy(0)   | Cloudy(1)|
    +==============+=============+==========+
    | Sprinkler(0) | 0.48        | 0.70     |
    +--------------+-------------+----------+
    | Sprinkler(1) | 0.51        | 0.29     |
    +--------------+-------------+----------+

CPD of Rain:
    +---------+-----------+-----------+
    | Cloudy  | Cloudy(0) | Cloudy(1) |
    +=========+===========+===========+
    | Rain(0) | 0.65      | 0.33      |
    +---------+-----------+-----------+
    | Rain(1) | 0.34      | 0.66      |
    +---------+-----------+-----------+

CPD of Wet_Grass:
    +--------------+--------------+--------------+--------------+--------------+
    | Rain         | Rain(0)      | Rain(0)      | Rain(1)      | Rain(1)      |
    +==============+==============+==============+==============+==============+
    | Sprinkler    | Sprinkler(0) | Sprinkler(1) | Sprinkler(0) | Sprinkler(1) |
    +--------------+--------------+--------------+--------------+--------------+
    | Wet_Grass(0) | 0.75         | 0.33         | 0.25         | 0.37         |
    +--------------+--------------+--------------+--------------+--------------+
    | Wet_Grass(1) | 0.24         | 0.66         | 0.74         | 0.62         |
    +--------------+--------------+--------------+--------------+--------------+

Great! We have the probabilities! Let's check how much they differ from the truth. In general it can be seen that the estimated values are not very close at every point to the true values. The main reason is because the dataframe only contains 1000 samples.

.. code-block:: python

    DAG_true = bnlearn.fetch('sprinkler', with_cpt=True)

True CPDs:

CPD of Cloudy:
    +-----------+-----+
    | Cloudy(0) | 0.5 |
    +-----------+-----+
    | Cloudy(1) | 0.5 |
    +-----------+-----+

CPD of Sprinkler:
    +--------------+-----------+-----------+
    | Cloudy       | Cloudy(0) | Cloudy(1) |
    +--------------+-----------+-----------+
    | Sprinkler(0) | 0.5       | 0.9       |
    +--------------+-----------+-----------+
    | Sprinkler(1) | 0.5       | 0.1       |
    +--------------+-----------+-----------+

CPD of Rain:
    +---------+-----------+-----------+
    | Cloudy  | Cloudy(0) | Cloudy(1) |
    +---------+-----------+-----------+
    | Rain(0) | 0.8       | 0.2       |
    +---------+-----------+-----------+
    | Rain(1) | 0.2       | 0.8       |
    +---------+-----------+-----------+

CPD of Wet_Grass:
    +--------------+--------------+--------------+--------------+--------------+
    | Sprinkler    | Sprinkler(0) | Sprinkler(0) | Sprinkler(1) | Sprinkler(1) |
    +--------------+--------------+--------------+--------------+--------------+
    | Rain         | Rain(0)      | Rain(1)      | Rain(0)      | Rain(1)      |
    +--------------+--------------+--------------+--------------+--------------+
    | Wet_Grass(0) | 1.0          | 0.1          | 0.1          | 0.01         |
    +--------------+--------------+--------------+--------------+--------------+
    | Wet_Grass(1) | 0.0          | 0.9          | 0.9          | 0.99         |
    +--------------+--------------+--------------+--------------+--------------+

Let's generate more samples and learn again the parameters. You will see that these results are much closer to the true values.

.. code-block:: python

    df = bnlearn.sampling(DAG, n=10000)
    DAG_update = bnlearn.parameter_learning.fit(DAG, df)

Example 2: Asia Dataset
-----------------------------------------

Let's try out a more complex model. We need both a directed acyclic graph (DAG) and dataset with the same variables. So again, the idea is to link the dataset with the DAG.

Let's bring in the **asia** dataset:

.. code-block:: python

    import bnlearn

    # Load asia dataset
    DAG = bnlearn.fetch('asia')
    # Plot
    G = bnlearn.plot(DAG)

.. figure:: ../figs/fig2a_asia_groundtruth.png

    DAG of the Asia dataset.

.. code-block:: python

    # Generate samples
    df = bnlearn.sampling(DAG, n=10000)

    # Learn parameters
    DAG_update = bnlearn.parameter_learning.fit(DAG, df)

This DAG is now updated with parameters which is great because it opens many possibilities in terms of inference or you can start sampling any number of samples you desire.

CPD of asia:
    +---------+-------+
    | asia(0) | 0.055 |
    +---------+-------+
    | asia(1) | 0.944 |
    +---------+-------+

CPD of bronc:
    +----------+----------+----------+
    | smoke    | smoke(0) | smoke(1) |
    +----------+----------+----------+
    | bronc(0) | 0.585    | 0.319    |
    +----------+----------+----------+
    | bronc(1) | 0.414    | 0.680    |
    +----------+----------+----------+

CPD of dysp:
    +---------+-----------+-----------+-----------+-----------+
    | bronc   | bronc(0)  | bronc(0)  | bronc(1)  | bronc(1)  |
    +---------+-----------+-----------+-----------+-----------+
    | either  | either(0) | either(1) | either(0) | either(1) |
    +---------+-----------+-----------+-----------+-----------+
    | dysp(0) | 0.714     | 0.787     | 0.586     | 0.123     |
    +---------+-----------+-----------+-----------+-----------+
    | dysp(1) | 0.285     | 0.212     | 0.413     | 0.876     |
    +---------+-----------+-----------+-----------+-----------+

CPD of either:
    +-----------+---------+---------+---------+---------+
    | lung      | lung(0) | lung(0) | lung(1) | lung(1) |
    +-----------+---------+---------+---------+---------+
    | tub       | tub(0)  | tub(1)  | tub(0)  | tub(1)  |
    +-----------+---------+---------+---------+---------+
    | either(0) | 0.507   | 0.837   | 0.642   | 0.012   |
    +-----------+---------+---------+---------+---------+
    | either(1) | 0.492   | 0.1625  | 0.357   | 0.987   |
    +-----------+---------+---------+---------+---------+

CPD of lung:
    +---------+----------+----------+
    | smoke   | smoke(0) | smoke(1) |
    +---------+----------+----------+
    | lung(0) | 0.132    | 0.0537   |
    +---------+----------+----------+
    | lung(1) | 0.867    | 0.9462   |
    +---------+----------+----------+

CPD of smoke:
    +----------+-------+
    | smoke(0) | 0.498 |
    +----------+-------+
    | smoke(1) | 0.501 |
    +----------+-------+

CPD of tub:
    +--------+---------+---------+
    | asia   | asia(0) | asia(1) |
    +--------+---------+---------+
    | tub(0) | 0.418   | 0.0336  |
    +--------+---------+---------+
    | tub(1) | 0.581   | 0.9663  |
    +--------+---------+---------+

CPD of xray:
    +---------+-----------+-----------+
    | either  | either(0) | either(1) |
    +---------+-----------+-----------+
    | xray(0) | 0.7693    | 0.070     |
    +---------+-----------+-----------+
    | xray(1) | 0.230     | 0.929     |
    +---------+-----------+-----------+

Parameters that the data can not support
===========================================

Parameter learning always returns a complete model, also if there is no data for a part of it. The number of parameters grows quickly with the number of parents, and some combinations of parent states may not be in the data at all. A probability table then contains equal probabilities for this combination, which look like a result but are not learned from the data.

``bn.parameter_learning.fit`` gives a warning if this happens. Use ``bn.check_parameters`` for the details.

.. code-block:: python

    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # Machine C is only used twice, and never at night. Machine B is never used at night.
    rng = np.random.default_rng(1)
    df = pd.DataFrame({'machine': ['A'] * 50 + ['B'] * 48 + ['C'] * 2,
                       'shift': ['day', 'night'] * 25 + ['day'] * 50,
                       'failure': np.where(rng.random(100) < 0.2, 'yes', 'no')})
    df.loc[98:, 'failure'] = 'no'

    model = bn.make_DAG([('machine', 'failure'), ('shift', 'failure')])
    model = bn.parameter_learning.fit(model, df)
    # The data does not contain enough information for all parameters of 1 of 3 nodes.
    # Number of parent configurations without enough data: failure (2 of 6).

    print(bn.check_parameters(model, df))
    #       node  configurations  min_rows  unobserved  not_unique  singular  identifiable
    # 0  machine               1       100           0           0         0          True
    # 1  failure               6         0           2           0         1         False
    # 2    shift               1       100           0           0         0          True

The columns are:

* ``configurations``: number of combinations of the states of the discrete parents.
* ``min_rows``: number of rows for the combination with the fewest rows. A low number means that the parameters are uncertain.
* ``unobserved``: combinations without any rows. In the example, machine B and C at night.
* ``not_unique``: combinations with too few (different) rows for the coefficients of the continuous parents. This also happens if a parent is a linear combination of other parents.
* ``singular``: combinations in which the node does not vary, which results in a probability of 0 or 1 with maximum likelihood, or a standard deviation of 0. In the example, the two rows of machine C without a failure. This can be correct if the node is fully determined by its parents.
* ``identifiable``: ``True`` if all parameters can be determined from the data.

What to do about it: remove parents (``max_indegree`` in structure learning), combine states that are rare, or collect more data. The check works for discrete, continuous and mixed data.


Dynamic Bayesian Networks
===========================================

A Dynamic Bayesian Network (DBN) describes variables that are measured repeatedly over time. The edges are within a time slice, or from one time slice to the next, and the tables are the same for every step in time. Use discrete data in which each row is one sequence, and name the columns ``(variable, time slice)``. At least two time slices are required, starting at 0. The tables are learned with maximum likelihood, also if another ``methodtype`` is given.

.. code-block:: python

    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # 500 machines, observed on three days. A worn machine often gives an alarm.
    rng = np.random.default_rng(1)
    data = {}
    worn = rng.random(500) < 0.2
    for day in range(3):
        if day > 0:
            worn = worn | (rng.random(500) < 0.3)
        data[('worn', day)] = worn.astype(int)
        data[('alarm', day)] = (rng.random(500) < np.where(worn, 0.9, 0.1)).astype(int)
    df = pd.DataFrame(data)

    # Alarm depends on worn on the same day, and worn depends on worn of the day before
    edges = [(('worn', 0), ('alarm', 0)), (('worn', 0), ('worn', 1))]
    DAG = bn.make_DAG(edges, methodtype='DBN')
    model = bn.parameter_learning.fit(DAG, df)
    print(model['model'].get_cpds(('worn', 1)))
    # +--------------+--------------------+--------------+
    # | (worn, 0)    | (worn, 0)(0)       | (worn, 0)(1) |
    # +--------------+--------------------+--------------+
    # | (worn, 1)(0) | 0.6962879136617053 | 0.0          |
    # +--------------+--------------------+--------------+
    # | (worn, 1)(1) | 0.3037120863382947 | 1.0          |
    # +--------------+--------------------+--------------+

A worn machine stays worn, and a machine that is fine has a probability of 0.30 to be worn on the next day, as in the data.

If the data is one long series with one row per time step, combine each row with the next one first:

.. code-block:: python

    now = df.iloc[:-1].reset_index(drop=True)
    nxt = df.iloc[1:].reset_index(drop=True)
    now.columns = [(col, 0) for col in df.columns]
    nxt.columns = [(col, 1) for col in df.columns]
    df = pd.concat([now, nxt], axis=1)

``bn.inference.fit`` and ``bn.sampling`` do not support Dynamic Bayesian Networks. Use pgmpy with the learned model in ``model['model']``.


Conditional Probability Distributions (CPD)
===========================================

The **Conditional Probabilistic Tables (CPTs)** or Conditional Probability Distributions (CPD) quantitatively describe the statistical relationship between each node and its parents, and can be computed using Parameter learning as shown in the examples. In the following example I will show how to extract the CPDs from a model.

.. code-block:: python

    # Import library
    import bnlearn as bn

    # Import one of the example models
    # sprinkler', 'alarm', 'andes', 'asia', 'sachs', 'filepath/to/model.bif',
    model = bn.fetch('asia', with_cpt=True)

    # Print the CPD for the model
    CPDs = bn.print_CPD(model)

    # Deeper investigate the CPDs
    CPDs.keys()
    # dict_keys(['asia', 'bronc', 'dysp', 'either', 'lung', 'smoke', 'tub', 'xray'])

    print(CPDs['smoke'])
    #    smoke    p
    # 0      0  0.5
    # 1      1  0.5

.. include:: add_bottom.add
