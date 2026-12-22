Cross-validation
=========================================

A structure score is computed on the data that was used to learn the network. Cross-validation shows how well a network describes *new* data: the network is learned on a part of the rows, and evaluated on the rows that were left out. Use it to choose between networks, methods, or scores.


Compare methods
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Without a model, the structure and the parameters are learned again in every fold. All parameters of ``bn.structure_learning.fit`` can be used.

.. code-block:: python

    import bnlearn as bn

    df = bn.fetch('sprinkler', as_dataframe=True)

    # The same seed gives the same folds, which makes the comparison fair
    hc = bn.bn_cv(df, methodtype='hc', scoretype='bic', k=10, seed=42)
    nb = bn.bn_cv(df, methodtype='nb', root_node='Wet_Grass', k=10, seed=42)

    # The lower the better
    print(hc['loss'], nb['loss'])

    # Loss per fold
    print(hc['folds'])


Compare networks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With a model, the structure is fixed and only the parameters are learned again. This is useful to compare networks that are based on expert knowledge.

.. code-block:: python

    dag1 = bn.make_DAG([('Cloudy', 'Sprinkler'), ('Cloudy', 'Rain'), ('Sprinkler', 'Wet_Grass'), ('Rain', 'Wet_Grass')])
    dag2 = bn.make_DAG([('Cloudy', 'Sprinkler'), ('Cloudy', 'Rain'), ('Rain', 'Wet_Grass')])

    print(bn.bn_cv(df, model=dag1, seed=42)['loss'])
    print(bn.bn_cv(df, model=dag2, seed=42)['loss'])

.. note::
    Do not evaluate a learned structure on the data that was used to learn it. The rows that are left out were then already used to select the edges, and the loss is too optimistic. Evaluate the method instead, without ``model``.


Loss functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``loss='logl'`` (default): the negative log-likelihood per row. It evaluates the network as a whole, for discrete, continuous and mixed data. The values can only be compared for the same variables, and not between discretized and continuous data.
* ``loss='pred'``: the prediction error of one variable (``target``) given all others. This is the fraction of wrong predictions for a discrete target, and the mean squared error for a continuous target.

.. code-block:: python

    out = bn.bn_cv(df, methodtype='hc', loss='pred', target='Wet_Grass', seed=42)
    print(out['loss'])

    # Repeat with other folds to see how much the loss depends on the folds
    out = bn.bn_cv(df, methodtype='hc', runs=5, seed=42)
    print(out['folds'].groupby('run')['loss'].mean())

Parameters are learned with the defaults of ``bn.parameter_learning.fit``, and can be changed: ``params_parameter={'methodtype': 'ml'}``. For discrete data the defaults add a strong prior (an equivalent sample size of 1000), which can hide the difference between networks in small data sets.

A row is skipped if its values do not occur in the training data, for example a rare state. The number of skipped rows is in ``out['folds']`` and a warning is given.


.. include:: add_bottom.add
