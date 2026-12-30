Causation
===================
Causation means that one (independent) variable causes the other (dependent) variable and is formulated by Reichenbach (1956) as follows:

*If two random variables X and Y are statistically dependent (X/Y), then either (a) X causes Y, (b) Y causes X, or (c ) there exists a third variable Z that causes both X and Y. Further, X and Y become independent given Z, i.e., X⊥Y∣Z.*

This definition is incorporated in Bayesian graphical models (a.k.a. Bayesian networks, Bayesian belief networks, Bayes Net, causal probabilistic networks, and Influence diagrams). A lot of names for the same technique. To determine causality, we can use Bayesian networks (BN). Let's start with the graph and visualize the statistical dependencies between the three variables described by Reichenbach (X, Y, Z) (see figure below).
Nodes correspond to variables (X, Y, Z) and the directed edges (arrows) indicate dependency relationships or conditional distributions.

**But how can we tell what causes what?**
The conceptual idea to determine the direction of causality, thus which node influences which node, is by holding a node constant and then observe the effect. As an example, let's take DAG (a) in Figure 2, which describes that Z is caused by X, and Y is caused by Z. If we now keep Z constant there should not be a change in Y if this model is true. Every Bayesian network can be described by these four graphs, and with probability theory (see the section below) we can glue the parts together.
It should be noted that a Bayesian network is a Directed Acyclic Graph (DAG) and DAGs are causal. This means that the edges in the graph are directed and there is no (feedback) loop (acyclic).

.. _fig-DAGs:

.. figure:: ../figs/DAGs.png

   DAGs encode conditional independencies. (a, b, c) are Equivalence classes. (a, b) Cascade, (c ) Common parent, and (d) is a special class with V-structure.

Probability theory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Probability theory, or more specific Bayes theorem or Bayes Rule, forms the fundament for Bayesian networks.
The Bayes rule is used to update model information, and stated mathematically as the underneath equation.

The equation consists of four parts; the posterior probability is the probability that Z occurs given X.
The conditional probability or likelihood is the probability of the evidence given that the hypothesis is true. This can be derived from the data.
Our prior belief is the probability of the hypothesis before observing the evidence. This can also be derived from the data or domain knowledge.
Finally, the marginal probability describes the probability of the new evidence under all possible hypotheses which needs to be computed.

.. _bayes_eq:

.. figure:: ../figs/bayes_eq.png

   Bayes' Theorem equation.

.. _structure-learning-main:

Structure learning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With structure learning, we want to determine the structure of the graph that best captures the causal dependencies between the variables in the data set.

**What is the DAG that best fits the data?**

A naïve manner to find the best DAG is simply creating all possible combinations of the graph,
i.e., by making tens, hundreds, or even thousands of different DAGs until all combinations are exhausted.
Each DAG can then be scored on the fit of the data. Finally, the best scoring DAG is returned.
In the case of variables X, Y, Z, one can make the graphs as shown below and a few more because it is not only X>Z>Y, but it can also be like Z>X>Y, etc.
The variables X, Y, Z can be boolean values (True or False), but can also have multiple states.

The search space of DAGs becomes so-called super-exponential in the number of variables that maximize the score.
This means that an exhaustive search is practically infeasible with a large number of nodes, and therefore,
various greedy strategies have been proposed to browse DAG space. With optimization-based search approaches, it is possible to browse a larger DAG space.
Such approaches require a scoring function and a search strategy. A common scoring function is the posterior probability of the structure given the training data, like the *BIC* or the *BDeu*.
Note that a local search strategy makes incremental changes aimed at improving the score of the structure. A global search algorithm like Markov chain Monte Carlo can avoid getting trapped in local minima but I will not discuss that here.


Approaches to search throughout the DAG space and find the best fitting graph for the data are implemented in ``bnlearn``, and can be categorized under:

    * Score-based structure learning
    * Constraint-based structure learning
    * Hybrid structure learning


For score-based approaches there are two main components; **1**. The search algorithm to optimize throughout the search space of all possible DAGs; such as ExhaustiveSearch, Hillclimbsearch, Chow-Liu.
**2**. The scoring function indicates how well the Bayesian network fits the data. Commonly used scoring functions are Bayesian Dirichlet scores such as BDeu or K2 and the Bayesian Information Criterion (BIC, also called MDL).
``bnlearn`` contains the following *Score-based structure learning* methods:

    * Exhaustivesearch
    * Hillclimbsearch
    * Tabu search
    * Chow-liu
    * Tree-augmented Naive Bayes (TAN)
    * NaiveBayes

The *hybrid* methods ``mmhc``, ``h2pc`` and ``rsmax2`` combine both approaches.

Each approach can be scored using the following scoretypes:

    * Discrete: ``bic``, ``k2``, ``bdeu``, ``bds``, ``aic``, ``ebic``, ``bdj``, ``fnml``, ``qnml``, ``bhd``
    * Continuous (Gaussian): ``loglik-g``, ``aic-g``, ``bic-g``, ``ebic-g``, ``bge``
    * Hybrid / Conditional Gaussian: ``loglik-cg``, ``aic-cg``, ``bic-cg``, ``ebic-cg``
    * ``auto`` — detect data type and select ``bic`` / ``bic-g`` / ``bic-cg``

Exhaustivesearch
===================

The *ExhaustiveSearch* approach scores every possible DAG and returns the best-scoring DAG.
This search approach is only attractable for very small networks and prohibits efficient local optimization algorithms to always find the optimal structure. Thus, identifying the ideal structure is often not tractable. Nevertheless, heuristic search strategies often yield good results if only a few nodes are involved (read: less than 5 or so).

Lets determine the best possible structure for the sprinkler dataset.

.. code-block:: python

    # Load library
    import bnlearn as bn
    from tabulate import tabulate

    # Load example
    df = bn.fetch('sprinkler', as_dataframe=True)
    # Structure learning
    model = bn.structure_learning.fit(df, methodtype='ex', scoretype='bic')
    # Compute edge strength using chi-square independence test and remove (prune) the not-signficant edges
    model = bn.independence_test(model, df, alpha=0.05, prune=True)

    # Examine the output of the chi-square test. All P values are significant. Nothing is removed.
    print(tabulate(model['independence_test'], tablefmt="grid", headers="keys"))
    #    source     target     stat_test        p_value    chi_square    dof
    #--  ---------  ---------  -----------  -----------  ------------  -----
    # 0  Cloudy     Rain       True         1.08061e-87       394.062      1
    # 1  Cloudy     Sprinkler  True         8.38371e-53       233.906      1
    # 2  Rain       Wet_Grass  True         3.88651e-64       285.902      1
    # 3  Sprinkler  Wet_Grass  True         1.19692e-23       100.478      1

    # Plot
    bn.plot(model, edge_label='p_value')


.. |exh1| image:: ../figs/exhaustivesearch_example.png

.. table:: Exhaustivesearch example
   :align: center

   +---------+
   | |exh1|  |
   +---------+


Hillclimbsearch
===================

*Hillclimbsearch* is a heuristic search approach that can be used if more nodes are used. HillClimbSearch implements a greedy local search that starts from the DAG "start" (default: disconnected DAG) and proceeds by iteratively performing single-edge manipulations that maximally increase the score. The search terminates once a local maximum is found.
With *Hillclimbsearch* we can determine the best DAG for multiple nodes.

Lets examine the results using the **alarm** example that contains 37 nodes.

.. code-block:: python

    # Load library
    import bnlearn as bn
    from tabulate import tabulate

    # Load example
    df = bn.fetch('alarm', as_dataframe=True)

    # Structure learning
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')

    # Plot detected DAG
    G = bn.plot(model, params_static={'figsize': (25, 15), 'dpi': 300, 'font_size': 18}, edge_label=None)

    # Create graphviz
    dot = bn.plot(model, output='graphviz')
    # Show dot file
    dot

    # Compute edge strength using chi-square independence test
    model_2 = bn.independence_test(model, df, alpha=0.05, prune=False)

    # Plot
    bn.plot(model_2, params_static={'figsize': (25, 15), 'dpi': 300, 'font_size': 18}, edge_label=None, pos=G['pos'])

    # Examine the output of the chi-square test. 53 edges are detected but not all P values are significant, i.e. those with stat_test=False
    print(tabulate(model_2['independence_test'], headers="keys"))

    #    source        target        stat_test         p_value    chi_square    dof
    #--  ------------  ------------  -----------  ------------  ------------  -----
    # 0  LVFAILURE     HISTORY       True         0               7179.51         1
    # 1  LVEDVOLUME    CVP           True         0              12510.3          4
    # 2  LVEDVOLUME    HYPOVOLEMIA   True         0               6421.13         2
    # 3  LVEDVOLUME    LVFAILURE     True         0               5240.09         2
    # 4  PCWP          LVEDVOLUME    True         0              15718.7          4
    # 5  STROKEVOLUME  PCWP          True         0               1683.67         4
    # 6  STROKEVOLUME  CO            True         0               6848.73         4
    # 7  STROKEVOLUME  LVFAILURE     True         0               2083.49         2
    # 8  STROKEVOLUME  HYPOVOLEMIA   True         0               1810.87         2
    # 9  STROKEVOLUME  LVEDVOLUME    True         0               2221.26         4
    #10  ERRLOWOUTPUT  HRBP          True         0               5828.4          2
    #11  HR            HREKG         True         0               8306.22         4
    #12  HR            CO            True         0               5444.03         4
    #13  HR            HRSAT         True         0               8450.71         4
    #14  HR            HRBP          True         0               9205.59         4
    #15  ERRCAUTER     HREKG         True         0               7081.32         2
    #16  ERRCAUTER     HRSAT         True         0               7126.75         2
    #17  HREKG         HRSAT         True         0              14283.5          4
    #18  TPR           BP            True         0               5639.01         4
    #19  TPR           ANAPHYLAXIS   True         2.06818e-54      247.226        2
    #20  ARTCO2        EXPCO2        True         2.02465e-308    1441.92         6
    #21  ARTCO2        CATECHOL      True         1.6471e-265     1219.37         2
    #22  ARTCO2        TPR           False        0.71824            2.09528      4
    #23  VENTLUNG      EXPCO2        True         0               9159.91         9
    #24  VENTLUNG      MINVOL        True         0              10273.7          9
    #25  VENTLUNG      KINKEDTUBE    True         1.75631e-26      122.985        3
    #26  INTUBATION    SHUNT         True         0               4154.53         2
    #27  INTUBATION    VENTLUNG      True         4.45141e-71      343.198        6
    #28  INTUBATION    PRESS         True         2.65747e-161     761.872        6
    #29  INTUBATION    MINVOL        True         0               4453.48         6
    #30  FIO2          PVSAT         True         6.37291e-152     696.282        2
    #31  PVSAT         VENTALV       True         0               9573.62         6
    #32  PVSAT         SAO2          True         0              12841.4          4
    #33  VENTALV       ARTCO2        True         0              14150.2          6
    #34  VENTALV       MINVOL        True         0              15664            9
    #35  VENTALV       VENTLUNG      True         0              12209.5          9
    #36  VENTALV       INTUBATION    True         0               5476.61         6
    #37  SHUNT         SAO2          True         6.09174e-48      217.434        2
    #38  PULMEMBOLUS   SHUNT         True         8.36791e-157     711.741        1
    #39  PULMEMBOLUS   PAP           True         1.07736e-243    1118.91         2
    #40  PULMEMBOLUS   ERRLOWOUTPUT  True         0.0345358          4.46798      1
    #41  KINKEDTUBE    PRESS         True         5.55643e-211     974.694        3
    #42  VENTTUBE      PVSAT         True         0               4643.05         6
    #43  VENTTUBE      PRESS         True         0               2834.42         9
    #44  VENTTUBE      VENTALV       True         0               6157.26         9
    #45  VENTTUBE      INTUBATION    False        0.548197           4.96588      6
    #46  VENTTUBE      KINKEDTUBE    False        0.476625           2.49263      3
    #47  MINVOLSET     VENTMACH      True         0              15374.5          6
    #48  VENTMACH      VENTTUBE      True         0              12278.4          9
    #49  DISCONNECT    VENTTUBE      True         0               3926.11         3
    #50  CATECHOL      TPR           True         0               1813.11         2
    #51  CATECHOL      HR            True         0               4253.1          2
    #52  CO            BP            True         0               2246.32         4

    # Compute edge strength using chi-square independence test and remove (prune) the not-signficant edges
    model3 = bn.independence_test(model, df, alpha=0.05, prune=True)
    # plot
    bn.plot(model3, params_static={'figsize': (25, 15), 'dpi': 300, 'font_size': 18}, edge_label=None, pos=G['pos'])


.. |hill0| image:: ../figs/Hillclimbsearch1_graphviz.png

.. |hill1| image:: ../figs/Hillclimbsearch1.png

.. |hill2| image:: ../figs/Hillclimbsearch2.png

.. |hill3| image:: ../figs/Hillclimbsearch3.png

.. table:: Hillclimbsearch. (A) Detected DAG. (B) DAG with significance. (C) DAG pruned.
   :align: center

   +---------+
   | |hill0| |
   +---------+
   | |hill1| |
   +---------+
   | |hill2| |
   +---------+
   | |hill3| |
   +---------+


Hillclimbsearch with DAG
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^


When you already have a DAG, you can also start with that.

.. code-block:: python

    import bnlearn as bn

    # Define the causal dependencies based on your expert/domain knowledge.
    edges = [('Cloudy', 'Sprinkler'),
             ('Cloudy', 'Rain'),
             ('Sprinkler', 'Wet_Grass'),
             ('Rain', 'Wet_Grass')]

    # Create the DAG
    DAG = bn.make_DAG(edges, methodtype='bayes')
    bn.plot(DAG)

    # Generate example data with the same number of nodes as the predefined DAG
    df = bn.sampling(DAG, n=100, methodtype='gibbs')

    # Structure learning with the DAG as starting point
    model = bn.structure_learning.fit(df, start_dag=DAG)

    # Plot
    bn.plot(model)

    # make comparison.
    bn.compare(DAG, model)



Chow-liu
===================

The *Chow-Liu* Algorithm is a Tree search based approach which finds the maximum-likelihood tree structure where each node has at most one parent.
The complexity can be limited by restricting to tree structures which makes this approach very fast to determine the DAG using large datasets (aka with many variables) but requires setting a **root node**.

The Chow-Liu algorithm has three steps:

	1. Compute the mutual information for all pairs of variables X,U. This function measures how much information U provides about X
	2. Find the maximum weight spanning tree: the maximal-weight tree that connects all vertices in a graph. This can be found using Kruskal or Prim Algorithms
	3. Pick any node to be the root variable, and assign directions radiating outward from this node (arrows go away from it). This step transforms the resulting undirected tree to a directed one.


Lets determine the best possible structure for the *titanic* dataset.

.. code-block:: python

    # Load library
    import bnlearn as bn
    from tabulate import tabulate

    # Load example
    df_raw = bn.fetch(name='titanic', as_dataframe=True)
    # Preprocessing raw dataset
    dfhot, dfnum = bn.df2onehot(df_raw)

    # Structure learning
    model = bn.structure_learning.fit(dfnum, methodtype='cl', black_list=['Embarked','Parch','Name'], root_node='Survived', bw_list_method='nodes')
    # Plot detected DAG
    G = bn.plot(model)

    # Compute edge strength using chi-square independence test and remove (prune) the not-signficant edges
    model_2 = bn.independence_test(model, dfnum, alpha=0.05, prune=True)
    # [bnlearn] >Edge [Ticket <-> Sex] [P=0.714624] is excluded because it was not significant (P<0.05) with [chi_square]

    # Plot
    bn.plot(model_2, pos=G['pos'])



.. |chow1| image:: ../figs/Chow1.png

.. |chow2| image:: ../figs/Chow2.png


.. table:: Chow-Liu. (A) Detected DAG. (B) DAG pruned on significance.
   :align: center

   +---------+---------+
   | |chow1| | |chow2| |
   +---------+---------+



Tree-augmented Naive Bayes (TAN)
======================================
Tree-augmented Naive Bayes (TAN) algorithm is also a tree-based approach that can be used to model huge datasets involving lots of uncertainties among its various interdependent feature sets.
It relaxes the naive Bayes attribute independence assumption by employing a tree structure, in which each attribute only depends on the class and one other attribute.
A maximum weighted spanning tree that maximizes the likelihood of the training data is used to perform classification.

TAN has three steps:

	1. Approximate the dependencies among features with a tree Bayes net.
	2. Tree induction algorithm
		* Optimality: Maximum likelihood tree
		* Efficiency: Polynomial algorithm
	3. Robust parameter estimation


Lets determine the best possible structure for the *asia* dataset.

.. code-block:: python

    # Load library
    import bnlearn as bn
    from tabulate import tabulate

    # Load example
    df = bn.fetch('asia', as_dataframe=True)

    # Structure learning
    model = bn.structure_learning.fit(df, methodtype='tan', class_node='lung')
    # Plot detected DAG
    G = bn.plot(model)

    # Compute edge strength using chi-square independence test
    model_2 = bn.independence_test(model, df, alpha=0.05, prune=False)
    bn.plot(model_2, pos=G['pos'])

    # Examine the output of the chi-square test. 13 edges are detected but not all P values are significant, i.e. those with stat_test=False
    print(tabulate(model_2['independence_test'], headers="keys"))
    #    source    target    stat_test         p_value    chi_square    dof
    #--  --------  --------  -----------  ------------  ------------  -----
    # 0  either    xray      True         0               5589.38         1
    # 1  either    tub       True         5.36195e-294    1342.91         1
    # 2  either    dysp      True         2.82344e-85      382.959        1
    # 3  tub       asia      False        0.104413           2.63681      1
    # 4  dysp      bronc     True         0               4737.06         1
    # 5  bronc     smoke     True         1.0335e-211      964.3          1
    # 6  lung      asia      False        1                  0            1
    # 7  lung      tub       False        0.125939           2.34186      1
    # 8  lung      smoke     True         3.70391e-91      409.979        1
    # 9  lung      bronc     True         1.90616e-09       36.0673       1
    #10  lung      either    True         0               8604.76         1
    #11  lung      xray      True         0               4800.25         1
    #12  lung      dysp      True         1.34994e-76      343.097        1

    # Compute edge strength using chi-square independence test and remove (prune) the not-signficant edges
    model2 = bn.independence_test(model, df, alpha=0.05, prune=True)
    # [bnlearn] >Edge [tub <-> asia] [P=0.104413] is excluded because it was not significant (P<0.05) with [chi_square]
    # [bnlearn] >Edge [lung <-> asia] [P=1] is excluded because it was not significant (P<0.05) with [chi_square]
    # [bnlearn] >Edge [lung <-> tub] [P=0.125939] is excluded because it was not significant (P<0.05) with [chi_square]
    bn.plot(model2, pos=G['pos'])


.. |tan0| image:: ../figs/tan0.png

.. |tan1| image:: ../figs/tan1.png

.. |tan2| image:: ../figs/tan2.png

.. |tan3| image:: ../figs/tan3.png

.. table:: Tree-augmented Naive Bayes. (A) Detected DAG. (B) DAG depicting significance. (C) DAG pruned.
   :align: center

   +---------+
   | |tan0|  |
   +---------+
   | |tan1|  |
   +---------+
   | |tan2|  |
   +---------+
   | |tan3|  |
   +---------+


NaiveBayes
===================
Naive Bayes is a special case of Bayesian Model where the only edges in the model are from the feature variables to the dependent variable.

The method requires specifying:

    1. The root node.
    2. Edges should start from the root node.
    3. MaximumLikelihood estimator is the default.


Example to design a DAG with the naivebayes model:

.. code-block:: python

    # Load library
    from pgmpy.factors.discrete import TabularCPD
    from tabulate import tabulate
    import bnlearn as bn

    # Create some edges, all starting from the same root node: A
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    DAG = bn.make_DAG(edges, methodtype='naivebayes')

    # Set CPDs
    cpd_A = TabularCPD(variable='A', variable_card=3, values=[[0.3], [0.5], [0.2]])
    cpd_B = TabularCPD(variable='B', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
    cpd_C = TabularCPD(variable='C', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
    cpd_D = TabularCPD(variable='D', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])

    # Make the DAG
    DAG = bn.make_DAG(DAG, CPD=[cpd_A, cpd_B, cpd_C, cpd_D], checkmodel=True)
    # Plot the CPDs as a sanity check
    bn.print_CPD(DAG, checkmodel=True)
    # Plot the DAG
    bn.plot(DAG)


.. _fig-naivebayes_1:

.. figure:: ../figs/naivebayes_example1.png


Example for structure learning with the naivebayes model:

.. code-block:: python

    # Load library
    import bnlearn as bn

    # Load example
    df = bn.fetch('random_discrete', as_dataframe=True)
    # Structure learning
    model = bn.structure_learning.fit(df, methodtype='naivebayes', root_node="B")
    # Compute edge strength using chi-square independence test
    model = bn.independence_test(model, df, prune=False)
    # Plot
    bn.plot(model)

    # Prune using the chi-square independence test
    model = bn.independence_test(model, df, prune=True)
    # [bnlearn] >Compute edge strength with [chi_square]
    # [bnlearn] >Edge [B <-> A] [P=0.240783] is excluded because it was not significant (P<0.05) with [chi_square]
    # [bnlearn] >Edge [B <-> C] [P=0.766384] is excluded because it was not significant (P<0.05) with [chi_square]
    # [bnlearn] >Edge [B <-> D] [P=0.382504] is excluded because it was not significant (P<0.05) with [chi_square]
    # Plot
    bn.plot(model)



.. |logo1| image:: ../figs/naivebayes_example2.png

.. |logo2| image:: ../figs/naivebayes_example21.png

.. table:: Naivebayes Example without and with pruning using chi2 test
   :align: center

   +---------+---------+
   | |logo1| | |logo2| |
   +---------+---------+


Constraint-based
===================

A different, but quite straightforward approach to build a DAG from data is to identify independencies in the data set using hypothesis tests, such as chi2 test statistic. The p_value of the test, and a heuristig flag that indicates if the sample size was sufficient. The p_value is the probability of observing the computed chi2 statistic (or an even higher chi2 value), given the null hypothesis that X and Y are independent given Zs. This can be used to make independence judgements, at a given level of significance.

  1. Hypothesis tests
  2. Construct DAG (pattern) according to identified independencies (Conditional) Independence Tests
  3. Independencies in the data can be identified using chi2 conditional independence tests.


Lets determine the best possible structure for the *water* dataset.

.. code-block:: python

    # Load library
    import bnlearn as bn
    # Load example
    df = bn.fetch('water', as_dataframe=True)

    # Structure learning
    model = bn.structure_learning.fit(df, methodtype='cs')
    # Plot detected DAG
    G = bn.plot(model)

    # Compute edge strength using chi-square independence test
    model = bn.independence_test(model, df, alpha=0.05, prune=True)
    bn.plot(model, pos=G['pos'])


.. |const0| image:: ../figs/const0.png

.. |const1| image:: ../figs/const1.png

.. |const2| image:: ../figs/const2.png


.. table:: Constraint-based. (A) Detected DAG. (B) DAG depicting significance.
   :align: center

   +---------+
   | |const0||
   +---------+
   | |const1||
   +---------+
   | |const2||
   +---------+



**References**

    1. https://ermongroup.github.io/cs228-notes/learning/structure/
    2. https://doi.org/10.1007/978-0-387-30164-8_850



PC on mixed data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the data has both discrete and continuous columns, PC uses the ``mixed`` test. No discretizing is required.

.. code-block:: python

    model = bn.structure_learning.fit(df, methodtype='pc', params_pc={'alpha': 0.01})

The test compares a regression model with and without the tested variable, and depends on the types of the variables:

* X, Y and Z are all discrete: ``chi_square``. All continuous: ``pearsonr``.
* X or Y is continuous: linear regression (F-test).
* X and Y are discrete, and Z has a continuous variable: multinomial logistic regression (likelihood-ratio test).

Effects are assumed to be linear and additive. A relation in which only the variance differs between groups is not detected.
The method is based on `Tsagris et al. (2018) <https://doi.org/10.1007/s41060-018-0097-y>`_.



Tabu search
=========================================

Hill climbing stops at the first network that can not be improved by adding, removing or reversing a single edge. A better network can exist a few steps further. Tabu search starts with the result of hill climbing and continues: it takes the best step, even if the score decreases, and does not return to the networks that were recently visited. The best network of the entire search is returned, and its score is therefore never lower than that of hill climbing.

.. code-block:: python

    import bnlearn as bn
    df = bn.fetch('sprinkler', as_dataframe=True)

    model = bn.structure_learning.fit(df, methodtype='tabu')

    # Search longer
    model = bn.structure_learning.fit(df, methodtype='tabu', tabu_length=200)

``tabu_length`` is the number of recent networks that can not be visited again. The search stops after the same number of steps without a better network. All parameters of hill climbing can be used, such as ``scoretype``, ``black_list``, ``fixed_edges``, ``max_indegree``, ``prior`` and ``skeleton``.

In our simulations with 10 to 37 discrete variables, tabu search returned fewer wrong edges than hill climbing in most data sets, and took about twice as long. A higher score is not a guarantee for a better network, in particular for small data sets.

**References**

    1. Glover, Tabu Search - Part I, ORSA Journal on Computing, 1989



Random restarts
=========================================

Another way to continue after a local optimum is to change the network that is found at random, and to repeat the search from there. ``restart`` is the number of times that this is done, and the network with the highest score is returned. The score is therefore never lower than without restarts.

.. code-block:: python

    model = bn.structure_learning.fit(df, methodtype='hc', restart=10, seed=42)

It can be used with ``hc``, ``tabu``, and the hybrid methods. All constraints, such as ``black_list`` and ``fixed_edges``, are kept.

**Restarts or tabu search?** Try tabu search first. In 40 simulated networks with 12 discrete variables, tabu search found a higher score than 8 restarts in 17 networks, and a lower score in 1. In a small test with four networks of 20 variables it was the other way around. Use both if the score matters: ``methodtype='tabu', restart=10``.



Hybrid: MMHC, H2PC and RSMAX2
=========================================

Hybrid methods combine both approaches. First, conditional independence tests determine which variables *can* be connected (the skeleton). Next, hill climbing selects the edges and directions within the skeleton, using a score. The search space is smaller, and the result has in general fewer false edges than hill climbing alone. This is most useful for data sets with many variables.

* ``mmhc``: Max-Min Hill Climbing. The skeleton is learned with Max-Min Parents and Children (``mmpc``).
* ``h2pc``: the skeleton is learned with Hybrid Parents and Children (``hpc``). It is designed to miss fewer edges than ``mmhc``, but requires more tests and can be much slower.
* ``rsmax2``: choose the skeleton with ``skeleton='pc'`` (default), ``'mmpc'``, ``'hpc'`` or ``'hnet'``.

.. code-block:: python

    import bnlearn as bn
    df = bn.fetch('sprinkler', as_dataframe=True)

    model = bn.structure_learning.fit(df, methodtype='mmhc')
    model = bn.structure_learning.fit(df, methodtype='h2pc', scoretype='bdeu', params_pc={'alpha': 0.01})
    model = bn.structure_learning.fit(df, methodtype='rsmax2', skeleton='pc')

    # The undirected skeleton
    print(model['skeleton']['edges'])

These methods work for discrete, continuous and mixed data. The test and significance level are set with ``params_pc``. The parameters of hill climbing, such as ``black_list``, ``fixed_edges`` and ``max_indegree``, can be used as well. For a skeleton based on marginal associations, see :doc:`hnet_skeleton`.

**References**

    1. Tsamardinos, Brown and Aliferis, The max-min hill-climbing Bayesian network structure learning algorithm, Machine Learning, 2006
    2. Gasse, Aussem and Elghazel, A hybrid algorithm for Bayesian network structure learning with application to multi-label learning, Expert Systems with Applications, 2014



More scores for discrete data
=========================================

* ``qnml`` and ``fnml``: normalized maximum likelihood scores. These have no hyperparameters to tune, in contrast to ``bdeu`` where the equivalent sample size can change the network. ``qnml`` gives the same score to networks that can not be distinguished (score equivalent), ``fnml`` does not.
* ``ebic``: the BIC with an additional penalty for each edge that increases with the number of variables. Use it for data sets with many variables, where ``bic`` returns too many edges. The variants are ``ebic-g`` for continuous data, and ``ebic-cg`` for mixed data.
* ``bdj``: Bayesian Dirichlet score with the Jeffreys prior (pseudo count of 1/2). It is not score equivalent.
* ``bhd``: Bayesian Hierarchical Dirichlet score, to learn one network from related data sets such as hospitals. See :doc:`Related data sets`.

.. code-block:: python

    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='qnml')

    # Compare scores of a network. The gamma of ebic is 0.5 by default, and 0 is the same as bic.
    bn.structure_scores(model, df, scoring_method=['bic', 'qnml', 'ebic'])

Scores that are not score equivalent (``k2``, ``bds``, ``fnml``, ``bdj``) can lead hill climbing into a local optimum with additional edges.

**References**

    1. Silander et al, Factorized Normalized Maximum Likelihood Criterion for Learning Bayesian Network Structures, PGM, 2008
    2. Silander et al, Quotient Normalized Maximum Likelihood Criterion for Learning Bayesian Network Structures, AISTATS, 2018
    3. Chen and Chen, Extended Bayesian information criteria for model selection with large model spaces, Biometrika, 2008
    4. Suzuki, A theoretical analysis of the BDeu scores in Bayesian network structure learning, Behaviormetrika, 2017



Continuous and hybrid structure scores
=========================================

When variables are continuous, use the Gaussian scores with score-based search
(Hill Climbing or Exhaustive Search):

* ``loglik-g`` — multivariate Gaussian log-likelihood
* ``aic-g`` — AIC for linear-Gaussian networks
* ``bic-g`` — BIC for linear-Gaussian networks (recommended default for continuous data)
* ``ebic-g`` — extended BIC for linear-Gaussian networks with many variables
* ``bge`` — Bayesian Gaussian score, the continuous counterpart of ``bdeu``. The parameters are averaged out instead of estimated. It gives the same score to equivalent networks, and does not depend on the units of the variables.

When the data mix discrete and continuous columns, use the Conditional Gaussian scores:

* ``loglik-cg``, ``aic-cg``, ``bic-cg``
* ``ebic-cg`` — extended BIC for data with many variables

Setting ``scoretype='auto'`` runs a simple type detector and picks ``bic``, ``bic-g``,
or ``bic-cg``. For the constraint-based PC algorithm, the default CI test switches
from ``chi_square`` to ``pearsonr`` on continuous data, and to ``mixed`` on mixed data, when left at the default.

.. code-block:: python

    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # Continuous example
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    y = 0.8 * x + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({'X': x, 'Y': y})

    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
    # model = bn.structure_learning.fit(df, methodtype='hc', scoretype='auto')

    # Mixed (hybrid) example
    fail = rng.integers(0, 2, size=n)
    torque = rng.normal(size=n) + fail * 1.5
    df_mix = pd.DataFrame({'fail': fail, 'torque': torque})
    model_mix = bn.structure_learning.fit(df_mix, methodtype='hc', scoretype='bic-cg')

More background and full continuous workflows are described in :doc:`Continuous Data`.




.. include:: add_bottom.add
