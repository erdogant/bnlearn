Compare networks
=========================================

Use ``bn.compare`` to plot the differences between two networks, see the section on comparing networks in :doc:`Plot`. The functions on this page describe the differences with a number, and show which directions can be learned from data.


Equivalent networks (CPDAG)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Different networks can describe exactly the same (in)dependencies. For example, ``A->B->C``, ``A<-B<-C`` and ``A<-B->C`` all state that A and C are independent given B. Observational data can not tell which of these is correct. Only ``A->B<-C`` is different.

``cpdag`` shows which edges have the same direction in all equivalent networks, and which edges can point either way.

.. code-block:: python

    import bnlearn as bn

    model = bn.fetch('sprinkler')
    out = bn.cpdag(model)

    print(out['directed_edges'])
    # [('Sprinkler', 'Wet_Grass'), ('Rain', 'Wet_Grass')]

    print(out['undirected_edges'])
    # [('Cloudy', 'Sprinkler'), ('Cloudy', 'Rain')]

The direction of the edges towards *Wet_Grass* can be learned from data. For the edges with *Cloudy*, knowledge of the domain or an experiment is required. ``out['adjmat']`` contains all edges, where an undirected edge is ``True`` in both directions.

.. note::
    ``cpdag`` only uses the network. It does not know about directions that you have set with ``black_list``, ``white_list`` or ``fixed_edges``, or that are determined by a LiNGAM method.


Distance between networks (SHD)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The structural Hamming distance (SHD) is the number of connections that differ: edges that are missing in one of the networks, plus edges with another direction. It is 0 for the same network.

.. code-block:: python

    # True network, and a network that is learned from data
    true_model = bn.fetch('sprinkler')
    df = bn.sampling(true_model, n=2000)
    model = bn.structure_learning.fit(df, methodtype='hc')

    bn.shd(true_model, model)
    # 0

    bn.shd(true_model, model, cpdag=False)
    # 1

In this example, hill climbing returned ``Sprinkler->Cloudy`` instead of ``Cloudy->Sprinkler``. Data can not tell the difference, and by default this is not counted. With ``cpdag=False`` every different direction counts. Use this for methods that determine all directions, such as LiNGAM.

Both networks must have the same variables, and both can be a model or an adjacency matrix. The distance only depends on the structure, and can be used for discrete, continuous and mixed data.


Precision and recall of the edges
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

SHD is one number, and does not show whether edges are missing, added, or have the wrong direction. ``edge_metrics`` evaluates the connections and their directions separately.

.. code-block:: python

    true_model = bn.make_DAG([('A', 'B'), ('B', 'C')])
    model = bn.make_DAG([('B', 'A'), ('B', 'C'), ('A', 'C')])

    bn.edge_metrics(true_model, model)
    # {'edges': 3, 'precision': 0.67, 'recall': 1.0, 'f1': 0.8, 'direction_recall': 0.5}

Two of the three connections are true (precision), and both true connections are found (recall). One of them has the correct direction (direction recall).


Distance in causal effects (SID)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

SHD counts edges, but not every wrong edge has the same consequence. The structural intervention distance (SID) counts for how many pairs of variables the effect of an intervention would be computed incorrectly with the second network, if the first network is true. Use it when the network is used for ``do`` questions.

.. code-block:: python

    true_model = bn.make_DAG([('A', 'B'), ('B', 'C'), ('C', 'D')])

    # The first edge is reversed. This is an equivalent network, and SHD does not count it.
    model = bn.make_DAG([('B', 'A'), ('B', 'C'), ('C', 'D')])
    bn.shd(true_model, model)
    # 0
    bn.sid(true_model, model)
    # 4

    # One additional edge. All effects are still correct, because the true effect of the edge is zero.
    model = bn.make_DAG([('A', 'B'), ('B', 'C'), ('C', 'D'), ('A', 'D')])
    bn.shd(true_model, model)
    # 2
    bn.sid(true_model, model)
    # 0

The order of the networks matters: ``bn.sid(true_model, model)`` differs from ``bn.sid(model, true_model)``. The highest possible distance is the number of ordered pairs of variables, which is 12 for four variables. A direction that can not be determined with data does count, and even the best learned network can therefore have a distance above 0.


**References**

    1. Chickering, Learning Equivalence Classes of Bayesian-Network Structures, Journal of Machine Learning Research, 2002
    2. Tsamardinos et al, The max-min hill-climbing Bayesian network structure learning algorithm, Machine Learning, 2006
    3. Peters and Bühlmann, Structural Intervention Distance for Evaluating Causal Graphs, Neural Computation, 2015


.. include:: add_bottom.add
