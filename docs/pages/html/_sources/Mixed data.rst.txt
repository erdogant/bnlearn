Modelling Mixed Datasets
=========================================

Many real datasets are mixed: they contain discrete variables, such as a machine type or a failure (yes/no), together with continuous variables, such as a temperature or a torque.
Methods for discrete data can not use the continuous measurements directly, and methods for continuous data can not use the categories. In ``bnlearn``, the following options are available to work with mixed datasets:

1. Conditional Gaussian Bayesian Networks.
    * Model the discrete and continuous variables together, without discretizing. This is the only option that keeps the measurements and also supports parameter learning, inference, prediction and sampling.
2. Constraint-based and hybrid structure learning.
    * Learn the network with conditional independence tests for mixed data (``pc``), or combine the tests with a score (``mmhc``, ``h2pc``, ``rsmax2``). The result can be used as the structure of a Conditional Gaussian network.
3. Discretizing.
    * Convert the continuous variables into categories, and continue with a discrete Bayesian network. See :doc:`Discretizing`.
4. LiNGAM.
    * Encode the categories as numbers and use ``direct-lingam``. The method assumes that all variables are continuous, and does not support parameter learning or inference. See :doc:`Continuous Data`.

This page uses two datasets: a simulated machine, for which the true network is known, and the predictive maintenance dataset. A quick start:

.. code-block:: python

    # Mixed data is detected automatically
    model = bn.structure_learning.fit(df, methodtype='mmhc')
    model = bn.parameter_learning.fit(model, df)
    q = bn.inference.fit(model, variables=['failure'], evidence={'temperature': 75})


Discrete or continuous?
=========================================

The type of each column determines how it is modelled, so check this first. The rules are:

* Text, categorical and boolean columns are **discrete**.
* Columns with decimals (float) are **continuous**.
* Integer columns are **discrete** if the number of distinct values is at most 10, or at most 5% of the number of rows. Otherwise they are continuous.

The last rule depends on the size of the dataset. A count or a duration that is stored as integer can therefore become discrete in a large dataset. Use ``infer_data_type`` to see the result, and convert the column if this is not intended:

.. code-block:: python

    print(bn.utils.infer_data_type(df))

    df['age'] = df['age'].astype(float)          # continuous
    df['region'] = df['region'].astype(str)      # discrete

Missing values are not allowed. Remove these rows, or see :doc:`impute`. Scaling is not required.


Conditional Gaussian Bayesian Networks
=========================================

In a Conditional Gaussian network, the model of each node depends on its own type and on the type of its parents [2]_:

.. table::
   :align: center

   +------------+-------------------------------+-----------------------------------------------------------------+
   | Node       | Parents                       | Model                                                           |
   +============+===============================+=================================================================+
   | Discrete   | Discrete                      | Conditional probability table                                   |
   +------------+-------------------------------+-----------------------------------------------------------------+
   | Continuous | Continuous                    | Linear regression with Gaussian noise                           |
   +------------+-------------------------------+-----------------------------------------------------------------+
   | Continuous | Discrete, or both             | One linear regression per combination of the discrete parents   |
   +------------+-------------------------------+-----------------------------------------------------------------+
   | Discrete   | Continuous, or both           | Softmax (logistic) regression, one per combination of the       |
   |            |                               | discrete parents                                                |
   +------------+-------------------------------+-----------------------------------------------------------------+

For a continuous variable :math:`X_i` with continuous parents :math:`C` and discrete parents in state :math:`d`, the model is

.. math::

    X_i = \beta_{0,d} + \sum_{j \in C} \beta_{j,d} X_j + \epsilon_d, \qquad \epsilon_d \sim \mathcal{N}(0,\sigma_d^2).

The intercept, the slopes and the noise can all be different for each state :math:`d`. For a discrete variable :math:`Y` with continuous parents, the probability of state :math:`k` is

.. math::

    P(Y=k \mid C, d) = \frac{\exp(\alpha_{k,d} + \sum_{j \in C} \gamma_{jk,d} X_j)}{\sum_{l} \exp(\alpha_{l,d} + \sum_{j \in C} \gamma_{jl,d} X_j)}.


Toy example with a known network
=========================================

To see whether the methods work, we simulate a machine with three discrete and three continuous variables. It contains each of the combinations in the table above.

1. ``cooling`` (on/off) and ``load`` are the root nodes.
2. ``temperature`` depends on both. With the cooling on, each unit of load adds 0.4 degrees. With the cooling off, it adds 1.0 degree.
3. ``failure`` depends on the temperature. The probability is 50% at 70 degrees.
4. ``alarm`` and ``downtime`` depend on the failure. The alarm also goes off in 5% of the cases without failure, and is stored as 0/1.

.. code-block:: python

    # Import libraries
    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # Reproducible data
    rng = np.random.default_rng(42)
    n = 2000

    # Step 1: root nodes
    cooling = rng.choice(['on', 'off'], size=n, p=[0.7, 0.3])
    load = rng.normal(50, 10, size=n)

    # Step 2: the effect of load depends on cooling
    slope = np.where(cooling == 'on', 0.4, 1.0)
    temperature = 30 + slope * load + rng.normal(scale=4, size=n)

    # Step 3: a discrete variable with a continuous parent
    p_failure = 1 / (1 + np.exp(-(temperature - 70) / 4))
    failure = np.where(rng.random(n) < p_failure, 'yes', 'no')

    # Step 4: effects of the failure
    alarm = np.where(rng.random(n) < np.where(failure == 'yes', 0.9, 0.05), 1, 0)
    downtime = np.where(failure == 'yes', rng.normal(8, 2, size=n), rng.normal(1, 0.3, size=n))

    df = pd.DataFrame({'cooling': cooling, 'load': load, 'temperature': temperature,
                       'failure': failure, 'alarm': alarm, 'downtime': downtime})
    print(df.head())
    #   cooling       load  temperature failure  alarm  downtime
    # 0     off  39.754711    61.743456      no      0  1.309718
    # 1      on  59.080628    50.592780      no      0  0.912211
    # 2     off  37.973034    71.905994     yes      1  8.822045
    # 3      on  47.136339    46.338754      no      0  0.906655
    # 4      on  44.139484    44.340293      no      0  1.138527

    # Check the data types
    print(bn.utils.infer_data_type(df))
    # {'dtype': 'mixed', 'discrete': ['cooling', 'failure', 'alarm'], 'continuous': ['load',
    #  'temperature', 'downtime']}

    # The true network
    edges = [('cooling', 'temperature'), ('load', 'temperature'), ('temperature', 'failure'),
             ('failure', 'alarm'), ('failure', 'downtime')]


Structure learning on mixed data
=========================================

Hill climbing and MMHC
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Hill climbing (``hc``, the default) searches for the network with the best score. MMHC (``mmhc``) first uses conditional independence tests to determine which variables can be connected, and then searches with the same score.
For mixed data, the test (``mixed``) and the score (``bic-cg``) are selected automatically.

.. code-block:: python

    # Structure learning
    model = bn.structure_learning.fit(df, methodtype='mmhc')
    # model = bn.structure_learning.fit(df, methodtype='hc')
    # model = bn.structure_learning.fit(df, methodtype='tabu')
    print(model['model_edges'])
    # [('cooling', 'temperature'), ('load', 'temperature'), ('temperature', 'failure'), ('failure',
    #  'downtime'), ('failure', 'alarm')]

    # Compare with the true network
    true_model = bn.make_DAG(edges)
    bn.compare(true_model, model)

    # Strength of each edge, given the other parents
    model = bn.arc_strength(model, df)
    print(model['arc_strength'][['source', 'target', 'p_value']])
    #         source       target        p_value
    # 0      cooling  temperature   0.000000e+00
    # 1         load  temperature   0.000000e+00
    # 2  temperature      failure   0.000000e+00
    # 3      failure     downtime   0.000000e+00
    # 4      failure        alarm  1.483928e-299

    # Create visualizations
    bn.plot(model)
    dotgraph = bn.plot(model, output='graphviz')
    dotgraph

.. |figmix1| image:: ../figs/mixed_data_true_vs_learned.png

.. table::
   :align: center

   +-------------+
   | |figmix1|   |
   +-------------+

The learned network is equal to the true network. All five edges are found, in the correct direction. The methods ``hc`` and ``tabu`` give the same network.

.. note::
    Use ``bn.arc_strength`` for mixed data, and not ``bn.independence_test``. The latter uses a chi-square test, which handles each distinct value of a continuous variable as a separate category.


PC
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

PC only uses the conditional independence tests [4]_. The test is selected based on the types of the variables that are involved, see :doc:`Structure learning`.

.. code-block:: python

    model_pc = bn.structure_learning.fit(df, methodtype='pc', params_pc={'alpha': 0.01})
    print(model_pc['model_edges'])
    # [('cooling', 'temperature'), ('temperature', 'failure'), ('failure', 'alarm'), ('failure',
    #  'downtime'), ('load', 'failure'), ('load', 'temperature')]

Here, PC returns one extra edge between load and failure. The test assumes that effects are linear and additive, while the effect of load on temperature depends on the cooling.


Conditional Gaussian scores
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The scores for mixed data [3]_ are:

* ``loglik-cg`` — Conditional Gaussian log-likelihood. There is no penalty for complexity, so it returns dense networks.
* ``aic-cg`` — Akaike Information Criterion (AIC) for Conditional Gaussian networks.
* ``bic-cg`` — Bayesian Information Criterion (BIC) for Conditional Gaussian networks. It has a stronger penalty than AIC and is the default for mixed data.
* ``ebic-cg`` — Extended BIC. It has an additional penalty for each edge that increases with the number of variables. Use it if there are many variables and ``bic-cg`` returns too many edges.

These can be used with ``hc``, ``tabu``, ``ex``, and with the hybrid methods:

.. code-block:: python

    model_hc = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-cg')
    print(model_hc['model_edges'])
    # [('cooling', 'temperature'), ('load', 'temperature'), ('temperature', 'failure'), ('failure',
    #  'downtime'), ('failure', 'alarm')]

The score of a network is the sum of the scores of its nodes, and each node is scored with a model from the table above. A discrete variable with continuous parents is scored with a logistic regression for each combination of its discrete parents, as in parameter learning.


Comparison of the methods
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One dataset can be a lucky or an unlucky case. We therefore repeated the simulation 20 times, with 2000 rows each. The true network has 5 edges. The table shows the average per dataset.

.. table::
   :align: center

   +--------------------------------------+---------------+-------------------+---------------+
   | Method                               | Edges found   | Correct direction | False edges   |
   +======================================+===============+===================+===============+
   | ``hc``                               | 5.00          | 5.00              | 0.00          |
   +--------------------------------------+---------------+-------------------+---------------+
   | ``tabu``                             | 5.00          | 5.00              | 0.00          |
   +--------------------------------------+---------------+-------------------+---------------+
   | ``mmhc``                             | 5.00          | 5.00              | 0.00          |
   +--------------------------------------+---------------+-------------------+---------------+
   | ``rsmax2``                           | 5.00          | 5.00              | 0.00          |
   +--------------------------------------+---------------+-------------------+---------------+
   | ``h2pc``                             | 5.00          | 5.00              | 0.00          |
   +--------------------------------------+---------------+-------------------+---------------+
   | ``pc`` (alpha=0.01)                  | 5.00          | 3.70 to 4.60      | 0.75          |
   +--------------------------------------+---------------+-------------------+---------------+
   | Discretized in 4 bins, ``hc``        | 4.90          | 1.85              | 1.40          |
   +--------------------------------------+---------------+-------------------+---------------+
   | ``direct-lingam``, categories as 0/1 | 5.00          | 2.95              | 2.70          |
   +--------------------------------------+---------------+-------------------+---------------+

All methods that use the Conditional Gaussian score return the true network in each dataset. PC finds all connections, but some directions are wrong. If a direction can not be determined, PC chooses one, and this choice can differ between Python sessions. That is why a range is shown.
Discretizing finds the connections too, but more than half of the directions are lost.

The next table shows larger networks: the average of 10 random networks with 20 variables (half of them discrete), 20 edges and 1000 rows.

.. table::
   :align: center

   +--------------+---------------+-------------------+---------------+
   | Method       | Edges found   | Correct direction | False edges   |
   +==============+===============+===================+===============+
   | ``hc``       | 19.9          | 17.2              | 4.9           |
   +--------------+---------------+-------------------+---------------+
   | ``tabu``     | 20.1          | 18.2              | 2.5           |
   +--------------+---------------+-------------------+---------------+
   | ``mmhc``     | 19.0          | 16.8              | 0.5           |
   +--------------+---------------+-------------------+---------------+

Here is a trade-off: ``hc`` and ``tabu`` find nearly all edges, and ``mmhc`` misses one but has far fewer false edges. These numbers are for simulated data that fits the model. The results on other data can be different.


Use what you know about the data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Structure learning improves if you add what is already known. With ``tiers2blacklist`` you specify the order in time: a variable can not cause a variable in an earlier tier.

.. code-block:: python

    black_list = bn.tiers2blacklist([['cooling', 'load'], ['temperature'], ['failure'], ['alarm', 'downtime']])
    model = bn.structure_learning.fit(df, methodtype='mmhc', black_list=black_list, bw_list_method='edges')
    print(model['model_edges'])
    # [('cooling', 'temperature'), ('load', 'temperature'), ('temperature', 'failure'), ('failure',
    #  'downtime'), ('failure', 'alarm')]

The order was not required for this dataset, but it is for the `Example: predictive maintenance`_ below. See also :doc:`whitelist_blacklist`, :doc:`Prior beliefs`, and :doc:`Edge strength` for the stability of the edges.


Parameter learning on mixed data
=========================================

The method is detected from the data. You can also set ``methodtype='cg'`` (alias ``'conditional-gaussian'``).

.. code-block:: python

    model = bn.parameter_learning.fit(model, df, methodtype='cg', discrete_method='ml')

    # Continuous nodes: intercept, slopes and standard deviation per combination of the discrete parents
    for node in model['continuous_cpds']:
        for state, params in node['configs'].items():
            print(node['variable'], node['disc_parents'], state, node['cont_parents'], np.round(params['beta'], 2), round(params['std'], 2))
    # load [] () [] [50.2] 9.95
    # temperature ['cooling'] ('off',) ['load'] [28.7   1.03] 4.08
    # temperature ['cooling'] ('on',) ['load'] [29.24  0.42] 3.99
    # downtime ['failure'] ('no',) [] [1.] 0.3
    # downtime ['failure'] ('yes',) [] [7.99] 2.01

The regressions of temperature are close to the values in the simulation. The slope of load is 0.42 with the cooling on (0.4 in the simulation) and 1.03 with the cooling off (1.0 in the simulation), and the noise is 4 in both cases.

.. |figmix2| image:: ../figs/mixed_data_regression.png

.. table::
   :align: center

   +-------------+
   | |figmix2|   |
   +-------------+

The other nodes are stored in two places. The probability tables are in ``model['model']``. The discrete nodes with continuous parents are in ``model['softmax_cpds']``:

.. code-block:: python

    print(model['model'].get_cpds('alarm'))
    # +----------+----------------------+---------------------+
    # | failure  | failure(no)          | failure(yes)        |
    # +----------+----------------------+---------------------+
    # | alarm(0) | 0.9492656875834445   | 0.10956175298804781 |
    # +----------+----------------------+---------------------+
    # | alarm(1) | 0.050734312416555405 | 0.8904382470119522  |
    # +----------+----------------------+---------------------+

    for node in model['softmax_cpds']:
        print(node['variable'], node['states'], node['cont_parents'], node['configs'][()]['coef'].round(3).tolist())
    # failure ['no', 'yes'] ['temperature'] [[-0.125], [0.125]]

The difference between the two coefficients is 0.25: each degree multiplies the odds of a failure by exp(0.25) = 1.28. This is also the value in the simulation (1/4).

.. note::
    We used ``discrete_method='ml'`` (maximum likelihood). The default is ``'bayes'``, which adds a strong prior to the probability tables, equal to 1000 extra rows. In this dataset that changes the probability of a false alarm from 0.05 to 0.16. The regressions are not affected.
    With few rows per state, the prior prevents probabilities of exactly 0 or 1.


Inference on mixed data
=========================================

Discrete and continuous variables can be combined freely in ``variables``, ``evidence`` and ``do``.
A continuous variable returns the mean, the standard deviation, and the range with 95% probability. A discrete variable returns a probability table.

.. code-block:: python

    # Continuous variable, given a discrete and a continuous variable
    q = bn.inference.fit(model, variables=['temperature'], evidence={'cooling': 'off', 'load': 60}, seed=0)
    print(q.df)
    #       variable       mean       std      lower      upper
    # 0  temperature  90.396359  4.077126  82.365245  98.363157

    # Discrete variable, given a continuous variable
    q = bn.inference.fit(model, variables=['failure'], evidence={'temperature': 75}, seed=0)
    print(q.df)
    #   failure         p
    # 0      no  0.229567
    # 1     yes  0.770433

    # From effect to cause: was the cooling on when the machine failed?
    q = bn.inference.fit(model, variables=['cooling'], evidence={'failure': 'yes'}, seed=0)
    print(q.df)
    #   cooling         p
    # 0     off  0.953609
    # 1      on  0.046391

These queries are answered with likelihood weighting: samples are drawn from the network and weighted by how well they match the evidence. The results are approximate. Set ``seed`` for reproducible results, and increase ``n_samples`` for more accuracy. A warning is given if the evidence is so rare that few samples contribute.


Probability of an event
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    # Probability of a downtime above 5 at a load of 65
    p_on = bn.inference.probability(model, event={'downtime': ('>', 5)}, evidence={'load': 65, 'cooling': 'on'}, seed=0)
    p_off = bn.inference.probability(model, event={'downtime': ('>', 5)}, evidence={'load': 65, 'cooling': 'off'}, seed=0)
    print(round(p_on, 2), round(p_off, 2))
    # 0.04 0.92


Interventions and counterfactuals
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``do`` we ask what happens if we *set* a variable. A counterfactual goes one step further, and asks what would have happened in a case that was already observed.

.. code-block:: python

    # What happens with the failures if the cooling is always on?
    q = bn.inference.fit(model, variables=['failure'], do={'cooling': 'on'}, seed=0)
    print(q.df)
    #   failure       p
    # 0      no  0.9839
    # 1     yes  0.0161

    # This machine failed at 86 degrees with the cooling off. What if the cooling had been on?
    q = bn.inference.counterfactual(
        model,
        variables=['temperature', 'failure'],
        evidence={'cooling': 'off', 'load': 55, 'temperature': 86, 'failure': 'yes'},
        do={'cooling': 'on'},
        seed=0,
    )
    print(q['continuous'].df)
    print(q['discrete'].df)
    #       variable       mean  std      lower      upper
    # 0  temperature  52.841843  0.0  52.841843  52.841843
    #   failure       p
    # 0      no  0.9857
    # 1     yes  0.0143

The temperature would have been about 53 degrees, and the failure would most likely not have happened. The edges must represent causes for these conclusions, see :doc:`Inference`.


Prediction and sampling
=========================================

``bn.predict`` works for both types. For a continuous variable it returns the expected value and the standard deviation, and for a discrete variable the most likely state and its probability.
We learn the parameters on 1500 rows, and predict the other 500 rows.

.. code-block:: python

    train, test = df.iloc[:1500], df.iloc[1500:]
    model_train = bn.parameter_learning.fit(model, train, methodtype='cg', discrete_method='ml')

    # Continuous
    P = bn.predict(model_train, test[['cooling', 'load', 'failure']], variables='temperature')
    print(P.head(3))
    #    temperature  temperature_std
    # 0    46.390226         3.978410
    # 1    79.084403         3.743792
    # 2    45.920741         3.989477

    # Discrete
    P = bn.predict(model_train, test[['cooling', 'load', 'temperature']], variables='failure', seed=0)
    print(P.head(3))
    print('Accuracy: %.2f' % np.mean(P['failure'].values == test['failure'].values))
    print('Always no failure: %.2f' % np.mean(test['failure'] == 'no'))
    #   failure       p
    # 0      no  0.9949
    # 1     yes  0.7675
    # 2      no  0.9913
    # Accuracy: 0.94
    # Always no failure: 0.73

New data can be created from the model with ``bn.sampling``. The columns have the same types as the original data:

.. code-block:: python

    df_new = bn.sampling(model, n=2000, methodtype='cg', seed=0)
    print(df_new.head(3))
    #   cooling       load  temperature failure  alarm  downtime
    # 0      on  65.490999    50.699529      no      0  1.172250
    # 1     off  39.795621    72.939607      no      0  1.388343
    # 2     off  43.675729    69.397678      no      0  1.540520


Example: predictive maintenance
=========================================

The predictive maintenance dataset (AI4I 2020) [1]_ describes 10000 products that are made on a milling machine. It is a synthetic dataset that reflects real machines, and contains the product type, five measurements, and whether the machine failed.

.. code-block:: python

    # Load dataset
    df = bn.fetch(name='predictive_maintenance', as_dataframe=True)
    df = df[['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]',
             'Torque [Nm]', 'Tool wear [min]', 'Machine failure']]

    print(bn.utils.infer_data_type(df)['discrete'])
    # ['Type', 'Tool wear [min]', 'Machine failure']

The tool wear is detected as discrete, because it is an integer column with 246 distinct values, which is less than 5% of 10000 rows. It is a duration in minutes, so we convert it. We also know that the type is determined first, and that a failure is the result and not the cause of the measurements:

.. code-block:: python

    df['Tool wear [min]'] = df['Tool wear [min]'].astype(float)

    measurements = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    black_list = bn.tiers2blacklist([['Type'], measurements, ['Machine failure']])

    # Structure learning
    model = bn.structure_learning.fit(df, methodtype='mmhc', black_list=black_list, bw_list_method='edges')
    print(model['model_edges'])
    # [('Air temperature [K]', 'Process temperature [K]'), ('Air temperature [K]', 'Machine failure'),
    #  ('Process temperature [K]', 'Machine failure'), ('Rotational speed [rpm]', 'Machine failure'),
    #  ('Torque [Nm]', 'Rotational speed [rpm]'), ('Torque [Nm]', 'Machine failure'), ('Tool wear [min]',
    #  'Machine failure')]

    # Compute edge strength and create visualizations
    model = bn.arc_strength(model, df)
    bn.plot(model)
    dotgraph = bn.plot(model, output='graphviz')
    dotgraph

.. |figmix3| image:: ../figs/mixed_data_predictive_maintenance.png

.. table::
   :align: center

   +-------------+
   | |figmix3|   |
   +-------------+

The numbers on the edges are the -log10(P-values), given the other parents. All five measurements influence the failure. The two temperatures are related, and so are torque and rotational speed. The product type is not connected. The direction between the two temperatures, and between torque and speed, can not be determined from this data: both directions fit equally well.

The order in time is important here. Without the black list, several edges are reversed and point from the failure to the measurements. The reason is that the risk of a failure is not linear in the measurements, as shown below, and the reversed edges then fit better.

.. code-block:: python

    # Parameter learning
    model = bn.parameter_learning.fit(model, df, methodtype='cg', discrete_method='ml')

    # Probability of a failure for various values of the torque
    for torque in [10, 20, 40, 50, 60, 70]:
        p = bn.inference.probability(model, event={'Machine failure': 1}, evidence={'Torque [Nm]': torque}, n_samples=50000, seed=0)
        observed = df.loc[(df['Torque [Nm]'] - torque).abs() < 2.5, 'Machine failure'].mean()
        print(torque, round(p, 3), round(observed, 3))
    # 10 0.001 1.0
    # 20 0.003 0.007
    # 40 0.021 0.006
    # 50 0.049 0.043
    # 60 0.105 0.199
    # 70 0.2 0.9

    # High torque with a worn tool
    p = bn.inference.probability(model, event={'Machine failure': 1}, evidence={'Torque [Nm]': 60, 'Tool wear [min]': 200}, n_samples=50000, seed=0)
    print(round(p, 2))
    # 0.22

.. |figmix4| image:: ../figs/mixed_data_failure_torque.png

.. table::
   :align: center

   +-------------+
   | |figmix4|   |
   +-------------+

The model shows that failures increase with the torque, but the probabilities are not accurate everywhere. In the data, failures are frequent below 15 Nm (although there are few such rows), rare between 20 and 45 Nm, and rise steeply above 55 Nm. The softmax regression can only increase or decrease with the torque and can not follow this shape: it misses the failures at a low torque, and is much too low at 70 Nm.
Always compare the model with the data in this way before using the probabilities.


Discretizing as alternative
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If a relation has thresholds, discretizing the variable describes it better. Only the torque is converted here, the other measurements remain continuous:

.. code-block:: python

    df['Torque [Nm]'] = pd.cut(df['Torque [Nm]'], bins=[0, 15, 45, 55, 65, 100], labels=['<15', '15-45', '45-55', '55-65', '>65']).astype(str)

    DAG = bn.make_DAG([('Torque [Nm]', 'Machine failure'), ('Tool wear [min]', 'Machine failure')])
    model = bn.parameter_learning.fit(DAG, df, methodtype='cg', discrete_method='ml')

    for torque in ['<15', '15-45', '45-55', '55-65', '>65']:
        p = bn.inference.probability(model, event={'Machine failure': 1}, evidence={'Torque [Nm]': torque}, n_samples=50000, seed=0)
        observed = df.loc[df['Torque [Nm]'] == torque, 'Machine failure'].mean()
        print(torque, round(p, 3), round(observed, 3))
    # <15 0.503 0.508
    # 15-45 0.009 0.007
    # 45-55 0.047 0.047
    # 55-65 0.174 0.173
    # >65 0.824 0.831


Which method should I use?
=========================================

* **Start with** ``hc`` (default) or ``mmhc``, followed by ``parameter_learning.fit``. This keeps the measurements, and all inference functions can be used.
* **Use** ``mmhc`` if there are many variables, or if false edges are worse than missing edges.
* **Use** ``tabu`` to search longer than ``hc``. It takes about twice as long.
* **Use** ``pc`` if you only need to know which variables are connected.
* **Add the order in time** of the variables if it is known, in particular if relations can be non-linear.
* **Discretize** if relations are not linear or have thresholds, or if fixed categories are easier to explain. Information within a category is lost.

Limitations of Conditional Gaussian networks:

* Relations between continuous variables are linear within each group, and the noise is Gaussian.
* The number of regressions grows with the number of combinations of the discrete parents. Combinations with few rows give unreliable parameters, and a combination that is not in the data can not be used in a query.
* Learned edges are not proof of causality.


See also :doc:`Continuous Data`, :doc:`Structure learning`, :doc:`Parameter learning`, :doc:`Inference`, :doc:`Predict` and :doc:`Sampling`.


**References**

.. [1] Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications. Third International Conference on Artificial Intelligence for Industries (AI4I), 69-74.
.. [2] Lauritzen, S. L., & Wermuth, N. (1989). Graphical models for associations between variables, some of which are qualitative and some quantitative. The Annals of Statistics, 17(1), 31-57.
.. [3] Andrews, B., Ramsey, J., & Cooper, G. F. (2018). Scoring Bayesian networks of mixed variables. International Journal of Data Science and Analytics, 6, 3-18.
.. [4] Tsagris, M., Borboudakis, G., Lagani, V., & Tsamardinos, I. (2018). Constraint-based causal discovery with mixed data. International Journal of Data Science and Analytics, 6, 19-30.


.. include:: add_bottom.add
