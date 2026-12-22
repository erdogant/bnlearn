Missing and hidden variables (Structural EM)
============================================

Structure learning requires complete rows. With 40% missing values in only six columns, fewer than 1 in 20 rows are complete. ``bn.structural_em`` uses all rows. It repeats two steps until the edges remain the same:

1. Learn the network on the completed data.
2. Use the network to draw new values for the missing values, given the values that are observed in the same row.

It works for discrete, continuous and mixed data.


Learn with missing values
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    # Initialize libraries
    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # Continuous measurements of a machine
    rng = np.random.default_rng(3)
    n = 1000
    load = rng.normal(50, 10, n)
    outside = rng.normal(15, 5, n)
    temperature = 20 + 0.8 * load + 1.0 * outside + rng.normal(0, 4, n)
    vibration = 0.1 * load + rng.normal(0, 1, n)
    noise = 60 + 2 * vibration + rng.normal(0, 2, n)
    wear = 0.5 * temperature + 3 * vibration + rng.normal(0, 4, n)
    df = pd.DataFrame({'load': load, 'outside': outside, 'temperature': temperature, 'vibration': vibration, 'noise': noise, 'wear': wear})

    # Remove 40% of the values
    df_missing = df.mask(rng.random(df.shape) < 0.4)
    print(len(df_missing.dropna()))
    # 45

    # Learn the structure and the parameters
    model = bn.structural_em(df_missing, seed=42)

    # Compare with the true network
    true_model = bn.make_DAG([('load', 'temperature'), ('outside', 'temperature'), ('load', 'vibration'), ('vibration', 'noise'), ('temperature', 'wear'), ('vibration', 'wear')])
    print(bn.shd(true_model, model))
    # 0

    # The same with the complete rows only
    print(bn.shd(true_model, bn.structure_learning.fit(df_missing.dropna())))
    # 2

The output is the same as that of ``bn.parameter_learning.fit``, and can be used for inference, sampling and plots. The key ``structural_em`` has the completed data (``df``), whether the edges stopped changing (``converged``), and the number of edges per iteration (``history``).

All parameters of ``bn.structure_learning.fit`` can be used, for example ``bn.structural_em(df_missing, methodtype='tabu', black_list=[('noise', 'load')], bw_list_method='edges')``.


Learn with a hidden variable
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A hidden variable is never observed, but does influence other variables. Without it, the variables that it influences all become connected to each other. In the example below, there are two types of customers, but nobody recorded the type.

.. code-block:: python

    rng = np.random.default_rng(1)
    n = 1500
    customer = rng.choice([0, 1], n, p=[0.6, 0.4])
    df = pd.DataFrame({'visits': 5 + 4 * customer + rng.normal(0, 1.5, n),
                       'spend': 20 + 25 * customer + rng.normal(0, 10, n),
                       'age': 45 - 12 * customer + rng.normal(0, 6, n),
                       'app': np.where(rng.random(n) < 0.2 + 0.6 * customer, 'yes', 'no'),
                       'returns': np.where(rng.random(n) < 0.1 + 0.4 * customer, 'yes', 'no')})

    # Without the hidden variable: 8 edges between the observed variables
    model = bn.structure_learning.fit(df)
    print(model['model_edges'])

    # With the hidden variable: all 5 edges are connected to it
    model = bn.structural_em(df, hidden={'type': 2}, seed=1)
    print(model['model_edges'])
    # [('app', 'type'), ('type', 'visits'), ('type', 'spend'), ('type', 'age'), ('type', 'returns')]

    # Describe the types. The states are numbered, and have no name
    df_complete = model['structural_em']['df']
    print(df_complete.groupby('type')[['visits', 'spend', 'age']].mean())
    #         visits      spend        age
    # type
    # 0     5.046755  19.784821  44.971339
    # 1     9.004375  44.887065  32.980002

The type of 98% of the customers is recovered in this example. The number of states must be chosen. Compare a few numbers, and check that the states can be explained.


How well does it work?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The table shows the average distance (SHD, lower is better) to the true network. Each value is the average of 16 random networks with 1000 rows. The discrete and continuous networks have 8 variables. For mixed data, one network with 6 variables was used with 16 random data sets.

.. table::

    +---------------+-----------------+---------------------------+------------------+-----------------+
    | Data          | Missing values  | Average complete rows     | Complete rows    | Structural EM   |
    +===============+=================+===========================+==================+=================+
    | Continuous    | 20%             | 167                       | 4.8              | 2.8             |
    +---------------+-----------------+---------------------------+------------------+-----------------+
    | Continuous    | 40%             | 15                        | 10.4             | 3.5             |
    +---------------+-----------------+---------------------------+------------------+-----------------+
    | Discrete      | 20%             | 167                       | 2.4              | 1.8             |
    +---------------+-----------------+---------------------------+------------------+-----------------+
    | Discrete      | 40%             | 15                        | 5.4              | 2.8             |
    +---------------+-----------------+---------------------------+------------------+-----------------+
    | Mixed         | 20%             | 260                       | 1.1              | 0.4             |
    +---------------+-----------------+---------------------------+------------------+-----------------+
    | Mixed         | 40%             | 44                        | 1.4              | 0.8             |
    +---------------+-----------------+---------------------------+------------------+-----------------+

The gain is the largest if only a few rows are complete. These are averages. For a single data set, the complete rows can give a better network. With strong relations and few variables, as in the machine example above, the complete rows are often sufficient.

An imputed value is not real evidence. ``structural_em`` therefore requires stronger evidence for an edge if one of its two variables is often missing. Without this correction, the learned networks had more false edges. The correction uses the parameter ``prior``, and is skipped if you set a ``prior`` yourself, or use a method without a score such as ``pc``.

**When to be careful**

* Values must be missing at random. The method can not correct for values that are missing because of the value itself, such as high incomes that are not reported.
* The result can depend on the random draws. Use a few different seeds, and trust the edges that are found each time.
* If ``converged`` is ``False``, then the edges were still changing after ``max_iter`` iterations. Look at ``history``: a few edges that come and go are uncertain.
* An error in the first networks can remain, because the missing values are drawn from these networks. Add edges that you know with ``fixed_edges`` or ``black_list``.
* A hidden variable can only be found if it has a strong relation with several observed variables. In our simulations with six observed variables, of which 10% of the values were missing, it was connected to at least five of them in 11 of the 12 networks, but in one of these the states had little to do with the true ones.

**References**

    1. Friedman, The Bayesian Structural EM Algorithm, UAI, 1998. Friedman computes the expected score of every network. Here, the missing values are drawn from their distribution, which works for all scores and data types.


.. include:: add_bottom.add
