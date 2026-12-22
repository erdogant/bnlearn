Edge strength
=========================================

Structure learning returns one network, but it does not tell how certain each edge is. There are two different questions:

* **Is the edge stable?** Would the edge be found again in a new data set? Use :func:`bnlearn.strength.boot_strength`, followed by :func:`bnlearn.strength.averaged_network`.
* **What does the edge add to the network?** Is the edge still required, given the other parents of the target? Use :func:`bnlearn.strength.arc_strength`.


Bootstrap edge strength
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``boot_strength`` samples the rows with replacement, learns the structure again, and counts how often each edge is found. It works with every method and score of ``bn.structure_learning.fit``, whose parameters can be passed along.

.. code-block:: python

    import bnlearn as bn

    df = bn.fetch('sprinkler', as_dataframe=True)

    strength = bn.boot_strength(df, n_boot=100, methodtype='hc', scoretype='bic', seed=42)
    print(strength.head(10))

The result has one row for each ordered pair of variables:

* ``strength``: fraction of the networks in which source and target are connected, in any direction.
* ``direction``: fraction of *those* networks in which the edge points from source to target. A value around 0.5 means that the data can not tell the direction.

.. note::
    For many edges the direction can not be determined with observational data: ``A->B`` and ``B->A`` describe the same (in)dependencies and get the same score. Hill climbing still returns one of the two. With ``cpdag=True`` (default) such edges count for one half in both directions, so that an arbitrary choice does not look like a certain one. Directions that follow from ``black_list``, ``white_list`` or ``fixed_edges`` are kept. The LiNGAM methods determine all directions, and ``cpdag`` is not used for these.


Averaged network
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``averaged_network`` combines the bootstrap results into one network with only the stable edges.

.. code-block:: python

    model = bn.averaged_network(strength)

    print(model['config']['threshold'])
    print(model['model_edges'])
    bn.plot(model)

    # Continue as with any other network
    model = bn.parameter_learning.fit(model, df)

An edge is included if its strength is above the threshold. The threshold is estimated from the data with the method of Scutari and Nagarajan, or can be set manually: ``bn.averaged_network(strength, threshold=0.85)``. The estimated threshold separates strong from weak edges and can be low if there is a clear gap; set a threshold if only edges above a certain strength should be used.

Each edge gets the direction that is seen most often, and an edge that creates a cycle with stronger edges is left out with a warning. Check the ``direction`` column before interpreting a direction: with values close to 0.5, two arrows can end up pointing to the same variable by chance, which suggests a v-structure that is not supported by the data.


Strength given the other parents
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``bn.independence_test`` tests the source and target of each edge without looking at other variables. An edge can therefore be highly significant while it is redundant: the association runs through another parent. ``arc_strength`` takes the other parents of the target into account.

.. code-block:: python

    # Test each edge, given the other parents of the target
    model = bn.arc_strength(model, df)
    print(model['arc_strength'])

    # The P-values are used in the plot
    bn.plot(model)

    # Or: how much does the score decrease when the edge is removed?
    model = bn.arc_strength(model, df, test='bic')
    print(model['arc_strength'])

The test is selected based on the data (``test='auto'``): ``chi_square`` for discrete, ``pearsonr`` (partial correlation) for continuous and ``mixed`` for mixed data. When a score is used, a positive value means that the edge improves the network.


**References**

    1. Friedman, Goldszmidt and Wyner, Data Analysis with Bayesian Networks: A Bootstrap Approach, UAI, 1999
    2. Scutari and Nagarajan, Identifying significant edges in graphical models of molecular networks, Artificial Intelligence in Medicine, 2013


.. include:: add_bottom.add
