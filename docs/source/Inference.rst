Inference
=========

The basic concept of variable elimination is same as doing marginalization over Joint Distribution.
But variable elimination avoids computing the Joint Distribution by doing marginalization over much smaller factors.
So basically if we want to eliminate **X** from our distribution, then we compute
the product of all the factors involving **X** and marginalize over them,
thus allowing us to work on much smaller factors.


Inference Algorithms
======================================

The main categories for inference algorithms:
  1. Exact Inference: These algorithms find the exact probability values for our queries.
  2. Approximate Inference: These algorithms try to find approximate values by saving on computation.

**Two common Inference algorithms with variable Elimination**
  a. Clique Tree Belief Propagation
  b. Variable Elimination


Examples Inference
======================================


Example (1)
^^^^^^^^^^^^^^^^^^^

Lets load the Sprinkler data set and make some inferences.


What is the probability of *wet grass* given that it *Rains*, and the *sprinkler* is off and its *cloudy*: P(wet grass | rain=1, sprinkler=0, cloudy=1)?

.. code-block:: python

   # Import library
   import bnlearn as bn

   model = bn.fetch('sprinkler')
   q1 = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Rain':1, 'Sprinkler':0, 'Cloudy':1})


The probability having wet grass is 0.9 and not-wet-gras is 0.1.

  +--------------+------------------+
  | Wet_Grass    |   phi(Wet_Grass) |
  +==============+==================+
  | Wet_Grass(0) |           0.1000 |
  +--------------+------------------+
  | Wet_Grass(1) |           0.9000 |
  +--------------+------------------+


Example (2)
^^^^^^^^^^^^^^^^^^^

What is the probability of wet grass given and Rain given that the *Sprinkler* is on?

.. code-block:: python

   q2 = bn.inference.fit(model, variables=['Wet_Grass','Rain'], evidence={'Sprinkler':1})


The highest probability is that in these condition, there is wet grass and no rain (P=0.63)

  +--------------+---------+-----------------------+
  | Wet_Grass    | Rain    |   phi(Wet_Grass,Rain) |
  +==============+=========+=======================+
  | Wet_Grass(0) | Rain(0) |                0.0700 |
  +--------------+---------+-----------------------+
  | Wet_Grass(0) | Rain(1) |                0.0030 |
  +--------------+---------+-----------------------+
  | Wet_Grass(1) | Rain(0) |                0.6300 |
  +--------------+---------+-----------------------+
  | Wet_Grass(1) | Rain(1) |                0.2970 |
  +--------------+---------+-----------------------+


Example (3)
^^^^^^^^^^^^^^^^^^^

Given our model, what is the probability on lung cancer given that the person is a smoker and xray is negative?
P(lung | smoker=1, xray=0)

.. code-block:: python

   # Import library
   import bnlearn as bn

   # Lets create the dataset
   model = bn.fetch('asia')

Lets make the inference:

.. code-block:: python

   q1 = bn.inference.fit(model, variables=['lung'], evidence={'xray':0, 'smoke':1})

  +---------+-------------+
  | lung    |   phi(lung) |
  +=========+=============+
  | lung(0) |      0.1423 |
  +---------+-------------+
  | lung(1) |      0.8577 |
  +---------+-------------+

  # Do operator
  q2 = bn.inference.fit(model, variables=['lung'], do={'xray':0, 'smoke':1})

  +----+--------+------+
  |    |   lung |    p |
  +====+========+======+
  |  0 |      0 | 0.01 |
  +----+--------+------+
  |  1 |      1 | 0.99 |
  +----+--------+------+


Do-calculus (Intervention)
======================================

Observational inference answers ``P(Y | X=x)`` (conditioning on evidence).
Intervention answers a different question: ``P(Y | do(X=x))`` — what happens
to **Y** if we *actively set* **X** to **x**.

In ``bnlearn``, Pearl's do-operator is available via the ``do`` argument of
``bn.inference.fit``. Internally the query runs Variable Elimination on the
**mutilated** network (incoming edges of the intervened nodes are cut), with
the intervened values fixed as evidence. That is exact and combines freely
with ordinary ``evidence``.

A variable cannot appear in both ``do`` and ``evidence``.


Example (4) — Observational vs interventional
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On the sprinkler network, observing that the sprinkler is on is evidence that
it is probably not cloudy. Setting the sprinkler on by intervention cuts the
``Cloudy → Sprinkler`` edge, so the weather is unaffected. The two queries
therefore differ:

.. code-block:: python

   import bnlearn as bn

   model = bn.fetch('sprinkler')

   # Observational: P(Wet_Grass | Sprinkler=1) ≈ 0.927
   q_obs = bn.inference.fit(
       model,
       variables=['Wet_Grass'],
       evidence={'Sprinkler': 1},
   )

   # Interventional: P(Wet_Grass | do(Sprinkler=1)) ≈ 0.945
   q_do = bn.inference.fit(
       model,
       variables=['Wet_Grass'],
       do={'Sprinkler': 1},
   )


Example (5) — Combining do and evidence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Interventions and ordinary evidence can be used together:

.. code-block:: python

   # P(Wet_Grass | do(Sprinkler=1), Rain=1)
   q_mix = bn.inference.fit(
       model,
       variables=['Wet_Grass'],
       do={'Sprinkler': 1},
       evidence={'Rain': 1},
   )


Example (6) — Multiple interventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   q_multi = bn.inference.fit(
       model,
       variables=['Wet_Grass'],
       do={'Sprinkler': 1, 'Rain': 0},
   )


When ``to_df=True`` (the default), interventions are labeled ``do(X)=…`` in
``query.text``. ``do`` is the last parameter of ``fit``, so existing positional
calls remain compatible.


Continuous and hybrid inference
=========================================

``bn.inference.fit`` detects the fitted model type and routes accordingly:

* **Discrete** Bayesian networks → ``fit_discrete`` (Variable Elimination; original behaviour).
* **Linear-Gaussian** networks → ``fit_continuous`` (exact conditional mean, standard deviation and interval).
* **Conditional-Gaussian** (mixed) networks → Variable Elimination when only discrete nodes are involved, otherwise likelihood weighting.

You can also call ``fit_discrete`` or ``fit_continuous`` directly. The do-operator works
for discrete, continuous, and CG models.

.. code-block:: python

    import bnlearn as bn
    import numpy as np
    import pandas as pd
    bn.set_logger('info')   # or 'info', 'warning', 'error', 'trace', None

    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=0.4, size=n)
    df = pd.DataFrame({'X': x, 'Y': y})

    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
    model = bn.parameter_learning.fit(model, df, methodtype='linear-gaussian')

    # Conditional mean of Y given X
    q = bn.inference.fit(model, variables=['Y'], evidence={'X': 0.0})
    print(q.means)

    # Intervention do(X=1)
    q_do = bn.inference.fit(model, variables=['Y'], do={'X': 1.0})
    print(q_do.means)

Continuous results are returned as a ``ContinuousQueryResult`` with attributes
``.means``, ``.stds``, ``.lower``, ``.upper``, ``.df``, and ``.text``.

Mixed evidence in CG models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Discrete and continuous nodes can be combined freely in ``variables``, ``evidence`` and ``do``. For example,
``P(Machine failure | Torque = 40)`` with a binary failure and a continuous torque is conditioned on the torque.

* Queries that only involve discrete nodes, in a model where no discrete node has a continuous parent, are
  answered exactly with Variable Elimination.
* All other queries use likelihood weighting. These results are approximate. Set ``n_samples`` and ``seed``, and check
  the effective sample size in the attribute ``ess``.

See :doc:`Continuous Data` for more hybrid examples.


Uncertainty of continuous queries
=========================================

A query on a continuous variable returns the mean, the standard deviation, and the range that contains the variable with
95% probability. The numbers are in ``.means``, ``.stds``, ``.lower`` and ``.upper``, and together in ``.df``.

The example below is used in the next sections as well. The load of a machine influences its temperature, and both
influence the wear.

.. code-block:: python

    import bnlearn as bn
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    n = 2000
    load = rng.normal(50, 10, size=n)
    temperature = 20 + 0.8 * load + rng.normal(scale=4, size=n)
    wear = 5 + 0.1 * load + 0.2 * temperature + rng.normal(scale=2, size=n)
    df = pd.DataFrame({'load': load, 'temperature': temperature, 'wear': wear})

    DAG = bn.make_DAG([('load', 'temperature'), ('load', 'wear'), ('temperature', 'wear')])
    model = bn.parameter_learning.fit(DAG, df, methodtype='linear-gaussian')

    # Which wear do we expect at a load of 70?
    q = bn.inference.fit(model, variables=['wear'], evidence={'load': 70})
    print(q.df)

    #   variable   mean   std  lower  upper
    # 0     wear  27.11  2.16  22.88  31.34

The expected wear is 27.1, and 95% of the machines with this load have a wear between 22.9 and 31.3.
The spread describes the variable itself. It does not include the uncertainty of the learned parameters, which matters
for small datasets.


Probability of an event or range
=========================================

``bn.inference.probability`` answers questions such as ``P(X > 5 | Y)``. It works for discrete, continuous and mixed models.
The event is a dictionary with one condition per variable:

* ``{'X': ('>', 5)}``: a comparison with ``>``, ``>=``, ``<`` or ``<=``.
* ``{'X': (2, 5)}``: a range, from 2 up to and including 5.
* ``{'Rain': 1}``: a state of a discrete variable.
* ``{'Season': ['summer', 'autumn']}``: one of several states.

With more than one variable, all conditions must hold.

.. code-block:: python

    # Continuous: probability that the wear exceeds 30 at a load of 70
    bn.inference.probability(model, event={'wear': ('>', 30)}, evidence={'load': 70})
    # 0.090

    # Probability of a range
    bn.inference.probability(model, event={'wear': (25, 30)}, evidence={'load': 70})
    # 0.746

    # Discrete: wet grass and no rain, given that the sprinkler is on
    sprinkler = bn.fetch('sprinkler')
    bn.inference.probability(sprinkler, event={'Wet_Grass': 1, 'Rain': 0}, evidence={'Sprinkler': 1})
    # 0.63

``do`` can be used in the same way as in ``bn.inference.fit``.

In a mixed model, a discrete outcome can depend on a continuous measurement:

.. code-block:: python

    torque = rng.normal(40, 10, size=n)
    failure = (rng.random(n) < 1 / (1 + np.exp(-(torque - 55) / 4))).astype(int)
    df_mix = pd.DataFrame({'torque': torque, 'failure': failure})
    model_mix = bn.parameter_learning.fit(bn.make_DAG([('torque', 'failure')]), df_mix, methodtype='cg')

    bn.inference.probability(model_mix, event={'failure': 1}, evidence={'torque': 40}, seed=0)
    # 0.02
    bn.inference.probability(model_mix, event={'failure': 1}, evidence={'torque': 60}, seed=0)
    # 0.83


Counterfactuals
=========================================

A counterfactual asks what would have happened in a case that was already observed, if something had been different.

* ``evidence`` only: what do we expect for machines with a load of 50?
* ``do``: what do we expect when we set the load of a machine to 50?
* counterfactual: **this** machine had a load of 70 and a wear of 31. What would its wear have been at a load of 50?

The observation tells us something about this specific machine, such as that it wears faster than average. The
counterfactual keeps that information. The steps are those of Pearl: estimate the noise of the case from the evidence, apply the
intervention, and compute the network again with the same noise.

.. code-block:: python

    q = bn.inference.counterfactual(
        model,
        variables=['temperature', 'wear'],
        evidence={'load': 70, 'temperature': 80, 'wear': 31},   # what happened
        do={'load': 50},                                        # what if
    )
    print(q.df)

    #       variable   mean  std  lower  upper
    # 0  temperature  64.23  0.0  64.23  64.23
    # 1         wear  25.88  0.0  25.88  25.88

The wear would have been 25.9. The average machine at a load of 50 has a wear of 22.0, so this machine remains worse than
average. The standard deviation is 0 because all variables of this machine were observed. With partial evidence, the
standard deviation shows the uncertainty that remains.

A variable can be in both ``evidence`` and ``do``, as the load is here. In ``bn.inference.fit`` that is not possible, because
there the evidence is observed after the intervention.

It also works for discrete and mixed models:

.. code-block:: python

    # The sprinkler was on, there was no rain, and the grass was dry. Would rain have made it wet?
    q = bn.inference.counterfactual(
        sprinkler,
        variables=['Wet_Grass'],
        evidence={'Rain': 0, 'Sprinkler': 1, 'Wet_Grass': 0},
        do={'Rain': 1},
        seed=0,
    )
    print(q.df)

    #    Wet_Grass         p
    # 0          0  0.097844
    # 1          1  0.902156

The probability is 0.90. Without the observed dry grass it would be 0.99, so the dry grass is a sign that this case is less easily wet.

.. note::

    * The edges must represent causes, without hidden common causes. A structure that is learned from data does not guarantee this.
    * For discrete nodes, probability tables alone do not determine a counterfactual. ``bnlearn`` uses the Gumbel-max model
      (Oberst and Sontag, 2019). For nodes with two states, this is the common assumption that an intervention that makes the
      observed state more likely never changes it. For nodes with more states, the result depends on this choice of model.
    * Linear-Gaussian models are exact. Discrete and mixed models use sampling, see ``n_samples`` and ``seed``.


Independence in the graph (d-separation)
=========================================

``bn.inference.dsep`` tells whether two nodes are independent given other nodes, according to the graph. Only the edges
are used, so parameters are not needed and it works for each data type.

.. code-block:: python

    # Cloudy is a common cause of Sprinkler and Rain, so they are dependent
    bn.inference.dsep(sprinkler, 'Sprinkler', 'Rain')
    # False

    # Independent when Cloudy is known
    bn.inference.dsep(sprinkler, 'Sprinkler', 'Rain', evidence='Cloudy')
    # True

    # Dependent again when their common effect Wet_Grass is also known
    bn.inference.dsep(sprinkler, 'Sprinkler', 'Rain', evidence=['Cloudy', 'Wet_Grass'])
    # False

This is a property of the graph. To test the dependence in the data, use ``bn.independence_test``.




.. include:: add_bottom.add
