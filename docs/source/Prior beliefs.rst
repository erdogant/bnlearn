Prior beliefs on edges
=========================================

``black_list``, ``white_list`` and ``fixed_edges`` are strict: an edge is forbidden or required, whatever the data shows. With a prior you can express that an edge is *likely* or *unlikely*. The belief is combined with the structure score, and the data can still overrule it. The more data, the smaller the effect of the prior.

Priors can be used with the methods that search with a score (``hc``, ``tabu``, ``ex``, ``mmhc``, ``h2pc``, ``rsmax2``), and for all scores: discrete, continuous and mixed.


Beliefs for specific edges
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``prior='cs'`` (Castelo and Siebes), with a probability for each edge you have a belief about.

.. code-block:: python

    import bnlearn as bn

    df = bn.fetch('sprinkler', as_dataframe=True)

    beta = {('Cloudy', 'Rain'): 0.9,           # Cloudy -> Rain is likely
            ('Cloudy', 'Wet_Grass'): 0.05,     # A direct connection is unlikely, in both directions
            ('Wet_Grass', 'Cloudy'): 0.05}

    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bdeu', prior='cs', prior_beta=beta)
    print(model['model_edges'])

There are three possibilities for a pair of variables: ``A->B``, ``B->A`` and no edge. Without a belief, each has a probability of 1/3 and nothing changes. If only ``('A', 'B'): 0.8`` is given, the other 0.2 is divided equally over ``B->A`` and no edge. To make a connection unlikely, set both directions to a low probability.

The data can often not tell the direction of an edge. A belief about the direction then decides, also if the belief is weak.


Fewer or more edges
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two priors have the same probability for all edges, and control how many edges are learned:

* ``prior='vsp'`` (variable selection prior): each variable is a parent of another variable with probability ``prior_beta``. The default is 1/(number of variables - 1), which means one expected parent per variable.
* ``prior='marginal'``: two variables are connected with probability ``prior_beta``. The default is 0.5, which is 0.25 for each direction.

.. code-block:: python

    # Only keep edges with strong support
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bdeu', prior='vsp', prior_beta=0.01)

.. note::
    The prior is used during the search only. ``model['structure_scores']`` contains the scores without the prior, so that networks can be compared.


**References**

    1. Castelo and Siebes, Priors on network structures. Biasing the search for Bayesian networks, International Journal of Approximate Reasoning, 2000
    2. Scutari, An Empirical-Bayes Score for Discrete Bayesian Networks, Journal of Machine Learning Research, 2016


.. include:: add_bottom.add
