Related data sets (hierarchical score)
======================================

Data is often collected at several places, such as hospitals, countries or machines. The relations between the variables are the same everywhere, but the probabilities are not: one hospital has older patients, another one has more smokers. When all rows are combined, these differences look like relations between the variables. The result is a network with false edges, and *more* data gives *more* false edges.

The Bayesian Hierarchical Dirichlet score, ``scoretype='bhd'``, learns one network from all data sets, where each data set has its own probabilities. The probabilities are not learned from scratch in each data set: they share a prior that is estimated from all data sets together.


Learn one network from several data sets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Combine the rows in one dataframe, with a column for the data set. In this example, smoking changes the probability to cough, and age is not related to the other variables.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import bnlearn as bn

    rng = np.random.default_rng(0)
    data = []
    for i in range(6):
        # Every hospital has its own probabilities
        p_smoker, p_age, p_cough = rng.random(), rng.random(), rng.random(2)
        smoker = (rng.random(300) < p_smoker).astype(int)
        cough = (rng.random(300) < p_cough[smoker]).astype(int)
        age = np.where(rng.random(300) < p_age, 'old', 'young')
        data.append(pd.DataFrame({'Smoker': smoker, 'Cough': cough, 'Age': age, 'hospital': 'h%d' % i}))
    df = pd.concat(data, ignore_index=True)

    # Learn the network. The column hospital is not a variable in the network.
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bhd', group='hospital')
    print(model['model_edges'])
    # [('Cough', 'Smoker')]

    # Without the hospitals, the true edge is missed and two false edges are found
    pooled = bn.structure_learning.fit(df.drop(columns='hospital'), methodtype='hc', scoretype='bdeu')
    print(pooled['model_edges'])
    # [('Smoker', 'Age'), ('Cough', 'Age')]

The direction between ``Cough`` and ``Smoker`` can not be learned from data, because both directions describe the data equally well.


Scores and probabilities
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    # Score of the network, and the loss in score when an edge is removed
    bn.structure_scores(model, df, scoring_method='bhd')
    bn.arc_strength(model, df, test='bhd')['arc_strength']

    # The hyperparameters are iss=1 and alpha0=1 by default
    bn.structure_scores(model, df, scoring_method='bhd', iss=5)

* ``iss`` is the imaginary sample size of the prior in each data set. Structure learning uses 1, as in most experiments in the paper. A larger value gives more edges.
* ``alpha0`` is the pseudo count for the shared prior. In the paper, changing its strength did not change the learned network.

``bn.parameter_learning.fit(model, df)`` combines the data sets, and gives one set of probabilities. Add the hospital as a parent of every variable to get the probabilities of each hospital:

.. code-block:: python

    edges = model['model_edges'] + [('hospital', node) for node in ['Smoker', 'Cough', 'Age']]
    model_hospital = bn.parameter_learning.fit(bn.make_DAG(edges), df)

    bn.inference.fit(model_hospital, variables=['Cough'], evidence={'hospital': 'h4', 'Smoker': 1})


When to use it
^^^^^^^^^^^^^^

We simulated 10 data sets with 10 binary variables each, for 30 random networks per row, and learned the network with hill climbing. The table shows the average number of errors in the network (structural Hamming distance, lower is better). ``bic`` and ``bdeu`` use the combined data. In the last column, ``bdeu`` is used with the data set as a fixed parent of every variable, which gives each data set its own probabilities without a shared prior.

.. table::

    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    | Probabilities                            | Rows per data set | ``bhd`` | ``bdeu`` | ``bic`` | ``bdeu``, fixed parent |
    +==========================================+===================+=========+==========+=========+========================+
    | Different, but related                   | 20                | 9.3     | 13.6     | 10.8    | 8.0                    |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    |                                          | 100               | 4.8     | 11.3     | 9.7     | 5.8                    |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    |                                          | 500               | 3.5     | 16.4     | 12.9    | 3.4                    |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    | Different, and not related               | 20                | 10.0    | 12.7     | 11.8    | 10.8                   |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    |                                          | 100               | 4.5     | 13.3     | 12.1    | 5.8                    |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    |                                          | 500               | 3.7     | 15.3     | 15.1    | 4.5                    |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    | The same in all data sets                | 20                | 11.6    | 9.1      | 10.2    | 11.8                   |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    |                                          | 100               | 8.7     | 7.8      | 7.0     | 9.9                    |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+
    |                                          | 500               | 5.5     | 4.9      | 6.5     | 6.1                    |
    +------------------------------------------+-------------------+---------+----------+---------+------------------------+

* Use ``bhd`` if the probabilities can differ between the data sets. The gain comes mostly from fewer false edges, and increases with the number of rows.
* Do not use ``bhd`` if the data sets are random parts of the same data. The usual scores on the combined data then miss fewer edges, in particular with few rows.
* The difference with the fixed parent is small, and mostly within the uncertainty of this simulation. ``bhd`` does not need the additional edges in the network.


Example: when it is not needed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``bhd`` is not always the better choice. The predictive maintenance data has 10000 records for three product types (L, M, H), which look like related data sets. However, the machine is used in the same way for all types: the percentages differ by at most 4 percentage points.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import bnlearn as bn

    # Load the data and create discrete variables
    raw = bn.fetch('predictive_maintenance', as_dataframe=True)
    df = pd.DataFrame()
    df['Failure'] = raw['Machine failure']
    df['HotAir'] = (raw['Air temperature [K]'] >= 300).astype(int)
    df['HotProcess'] = (raw['Process temperature [K]'] >= 310).astype(int)
    df['LowSpeed'] = (raw['Rotational speed [rpm]'] < 1400).astype(int)
    df['HighTorque'] = (raw['Torque [Nm]'] >= 50).astype(int)
    df['WornTool'] = (raw['Tool wear [min]'] >= 180).astype(int)
    df['Type'] = raw['Type']

    # Compare the percentages of the data sets
    print(df.groupby('Type').mean().round(3))
    #       Failure  HotAir  HotProcess  LowSpeed  HighTorque  WornTool
    # Type
    # H       0.021   0.483       0.488     0.162       0.147     0.163
    # L       0.039   0.522       0.529     0.186       0.160     0.175
    # M       0.028   0.524       0.519     0.190       0.156     0.170

    # Both approaches find the same 6 edges, if the directions are ignored
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bhd', group='Type')
    pooled = bn.structure_learning.fit(df.drop(columns='Type'), methodtype='hc', scoretype='bdeu')
    print({frozenset(edge) for edge in model['model_edges']} == {frozenset(edge) for edge in pooled['model_edges']})
    # True

The edges agree with the rules that cause a failure in this data: a failure depends on the torque, tool wear, speed and air temperature. Some of the directions differ between the two networks.

To check your own data, shuffle the values within each data set. This removes all relations between the variables, but keeps the differences between the data sets. Every edge that is still found is false, and caused by chance or by the differences between the data sets. If there are many, use ``bhd``.

.. code-block:: python

    # Shuffle every column within the data sets
    rng = np.random.default_rng(0)
    shuffled = df.groupby('Type').transform(rng.permutation)

    # Combining the product types does not give false edges
    noise = bn.structure_learning.fit(shuffled, methodtype='hc', scoretype='bdeu')
    print(noise['model_edges'])
    # []

Using ``bhd`` when it is not needed has a cost, because the rows are divided over the probabilities of each data set. The table shows how many of the 6 edges are found in random samples of this data (average of 50 samples).

.. table::

    +---------------+---------+----------+---------+
    | Rows in total | ``bhd`` | ``bdeu`` | ``bic`` |
    +===============+=========+==========+=========+
    | 500           | 3.7     | 4.5      | 3.7     |
    +---------------+---------+----------+---------+
    | 1000          | 4.0     | 5.1      | 4.1     |
    +---------------+---------+----------+---------+
    | 2000          | 4.3     | 5.5      | 4.7     |
    +---------------+---------+----------+---------+
    | 4000          | 4.9     | 5.9      | 5.5     |
    +---------------+---------+----------+---------+
    | 8000          | 5.8     | 6.0      | 5.9     |
    +---------------+---------+----------+---------+

The other side is that ``bhd`` finds fewer incorrect edges than ``bdeu`` in samples up to 4000 rows: 0.1 or less on average, compared to 0.4.


Limitations
^^^^^^^^^^^

* Only for discrete data, and for the methodtypes ``hc``, ``tabu`` and ``ex``. The hybrid methods and PC use conditional independence tests on the combined data, which have the same problem as the usual scores.
* The network is assumed to be the same in all data sets.
* False edges can return when the variables are (almost) constant within each data set, such as a hospital with only smokers and another one with only non-smokers.
* The score is not exactly the same for equivalent networks, because the prior is estimated for each variable and its parents. The differences are small, but do not interpret the direction of an edge that can be reversed. See ``bn.cpdag``.
* ``bn.structural_em`` does not support ``bhd``.
* ``method='hdir'`` in the R package bnlearn is a different function. It uses the same hierarchical model to estimate the *probabilities* of a known network, and can not learn the network.

**References**

    1. Azzimonti, Corani and Scutari, `Structure Learning from Related Data Sets with a Hierarchical Bayesian Score <https://proceedings.mlr.press/v138/azzimonti20a>`_, PGM, 2020
    2. Azzimonti, Corani and Zaffalon, Hierarchical estimation of parameters in Bayesian networks, Computational Statistics and Data Analysis, 2019


.. include:: add_bottom.add
