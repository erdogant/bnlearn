.. _documentation-discretizing:

Discretizing
=========================================


.. _discretizing-structure-learning:


In ``bnlearn``, the following options are available to work with continuous datasets:

* 1. Discretize continuous datasets manually using domain knowledge
* 2. Discretize continuous datasets using probability density fitting
* 3. Discretize continuous datasets using a principled Bayesian discretization method
* 4. Model continuous and hybrid datasets in a semi-parametric approach that assumes linear relationships (Linear-Gaussian or Conditional Gaussian)
* 5. Discretize with quantiles, equal intervals or the method of Hartemink. No network is required

**When discretization is the right tool for mixed data.** Conditional Gaussian (CG)
networks handle mixed data without discretizing, including queries such as
``P(Machine failure | Torque = 40)``. They assume linear relationships with Gaussian noise. Discretize the continuous
columns when these assumptions do not hold, or when fixed thresholds are easier to explain.
See :doc:`Continuous Data` and :doc:`Inference`.

Manual Discretization
=========================================

Discretizing continuous datasets manually using domain knowledge involves dividing a continuous variable into a set of discrete intervals based on an understanding of the data's context and the relationships between variables. This method allows for meaningful groupings of data points, which can simplify analysis and improve interpretability in models.

By leveraging expertise in the subject matter, the intervals or thresholds can be chosen to reflect real-world significance, such as categorizing weather conditions into meaningful ranges (e.g., "freezing," "warm," "hot"). This approach contrasts with automatic binning methods (as depicted in approach 2), such as equal-width or equal-frequency binning, where intervals may not correspond to meaningful domain-specific boundaries.

For instance, let's load the auto mpg dataset and, based on automotive standards, define horsepower categories:

* Low: Cars with horsepower less than 100 (typically small, fuel-efficient cars)
* Medium: Cars with horsepower between 100 and 150 (moderate performance cars)
* High: Cars with horsepower above 150 (high-performance vehicles)

After all continuous variables are categorized, the normal structure learning procedure can be applied.

.. code-block:: python

    # Import libraries
    import bnlearn as bn
    import pandas as pd

    # Load dataset
    df = bn.fetch(name='auto_mpg', as_dataframe=True)

    # Print dataset overview
    print(df)
    #       mpg  cylinders  displacement  ...  acceleration  model_year  origin
    # 0    18.0          8         307.0  ...          12.0          70       1
    # 1    15.0          8         350.0  ...          11.5          70       1
    # 2    18.0          8         318.0  ...          11.0          70       1
    # 3    16.0          8         304.0  ...          12.0          70       1
    # 4    17.0          8         302.0  ...          10.5          70       1
    # ..    ...        ...           ...  ...           ...         ...     ...
    # 387  27.0          4         140.0  ...          15.6          82       1
    # 388  44.0          4          97.0  ...          24.6          82       2
    # 389  32.0          4         135.0  ...          11.6          82       1
    # 390  28.0          4         120.0  ...          18.6          82       1
    # 391  31.0          4         119.0  ...          19.4          82       1
    #
    # [392 rows x 8 columns]

    # Define horsepower bins based on domain knowledge
    bins = [0, 100, 150, df['horsepower'].max()]
    labels = ['low', 'medium', 'high']

    # Discretize horsepower using the defined bins
    df['horsepower_category'] = pd.cut(df['horsepower'], bins=bins, labels=labels, include_lowest=True)

    # Print the results
    print(df[['horsepower', 'horsepower_category']].head())
    #    horsepower horsepower_category
    # 0       130.0              medium
    # 1       165.0                high
    # 2       150.0              medium
    # 3       150.0              medium
    # 4       140.0              medium


Automatic Discretization: Probability Density
=============================================

In contrast to manual discretization, we can also automatically determine the best binning per variable. However, such approaches require extra attention compared to manual binning methods, where intervals may not correspond to meaningful domain-specific boundaries. To automatically create more meaningful bins than simple equal-width or equal-frequency binning, we can determine the distribution that best fits the signal and then use the 95% confidence interval to create low, medium, and high categories.

It is always wise to have a visual inspection of the distribution plots with the thresholds determined for the binning. This way, you can decide whether the low-end, medium, and high-end thresholds are meaningful. For example, if we take acceleration and perform this approach, we find a low-end of 8 seconds to ~11 seconds which represents the fast cars. On the high end are the slow cars with an acceleration of 20 seconds to 24 seconds. The remaining cars fall in the category "normal." This seems very plausible, so we can continue with these categories. See the code block below.

.. code-block:: python

    # Import required libraries
    from distfit import distfit
    import matplotlib.pyplot as plt

    # Initialize and set 95% confidence interval
    dist = distfit(alpha=0.05)

    # Fit and transform the data
    dist.fit_transform(df['acceleration'])

    # Create visualization
    dist.plot()
    plt.show()

    # Define bins based on distribution
    bins = [df['acceleration'].min(),
            dist.model['CII_min_alpha'],
            dist.model['CII_max_alpha'],
            df['acceleration'].max()]

    # Discretize acceleration using the defined bins
    df['acceleration_category'] = pd.cut(df['acceleration'],
                                       bins=bins,
                                       labels=['fast', 'normal', 'slow'],
                                       include_lowest=True)
    del df['acceleration']

.. |figd1a| image:: ../figs/dist1.png

.. table::
   :align: center

   +-----------+
   | |figd1a|  |
   +-----------+

For multiple continuous variables, we can automate the distribution fitting:

.. code-block:: python

    # Process all remaining columns
    cols = ['mpg', 'displacement', 'weight']

    # Apply distribution fitting to each variable
    for col in cols:
        # Initialize and set 95% confidence interval
        dist = distfit(alpha=0.05)
        dist.fit_transform(df[col])

        # Create visualization
        dist.plot()
        plt.show()

        # Define bins based on distribution
        bins = [df[col].min(),
                dist.model['CII_min_alpha'],
                dist.model['CII_max_alpha'],
                df[col].max()]

        # Discretize using the defined bins
        df[col + '_category'] = pd.cut(df[col],
                                     bins=bins,
                                     labels=['low', 'medium', 'high'],
                                     include_lowest=True)
        del df[col]

After all continuous variables are categorized, the causal discovery approach for structure learning can be applied.

.. code-block:: python

    # Perform structure learning
    model = bn.structure_learning.fit(df, methodtype='hc')

    # Compute edge strength
    model = bn.independence_test(model, df)

    # Create visualizations
    fig =      bn.plot(model, edge_label='logp', output='static')
    html =     bn.plot(model, edge_label='logp', output='interactive', params_interactive={'filepath': r'c:\temp\auto_mpg_distfit.html'})
    mermaid =  bn.plot(model, edge_label='logp', output='mermaid')
    dotgraph = bn.plot(model, edge_label='logp', output='graphviz')
    dotgraph

.. |figd2a| image:: ../figs/auto_mpg_distfit.png

.. table::
   :align: center

   +-----------+
   | |figd2a|  |
   +-----------+


.. raw:: html

        <iframe
            src="https://raw.githack.com/erdogant/bnlearn/master/docs/figs/auto_mpg_distfit.html"
            width="850"
            height="600"
            frameborder="0"
            style="border: none;">
        </iframe>


Automatic Discretization: Principled Bayesian
=============================================

Automatic discretization of datasets can be accomplished using a principled Bayesian discretization method. This method was created by Yi-Chun Chen et al. [1]_ in Julia [2]_. The code has been ported to Python and is now part of ``bnlearn``. Yi-Chun Chen demonstrates that this proposed method is superior to the established minimum description length algorithm.

A limitation of this approach is that you need to pre-define the edges before applying the discretization method. The underlying idea is that after applying this discretization method, structure learning approaches can then be applied. To demonstrate the usage of automatic discretization for continuous data, let's use the **auto mpg** dataset again.

.. code-block:: python

    # Import libraries
    import bnlearn as bn

    # Load dataset
    df = bn.fetch(name='auto_mpg', as_dataframe=True)

    # Print dataset overview
    print(df)
    #       mpg  cylinders  displacement  ...  acceleration  model_year  origin
    # 0    18.0          8         307.0  ...          12.0          70       1
    # 1    15.0          8         350.0  ...          11.5          70       1
    # 2    18.0          8         318.0  ...          11.0          70       1
    # 3    16.0          8         304.0  ...          12.0          70       1
    # 4    17.0          8         302.0  ...          10.5          70       1
    # ..    ...        ...           ...  ...           ...         ...     ...
    # 387  27.0          4         140.0  ...          15.6          82       1
    # 388  44.0          4          97.0  ...          24.6          82       2
    # 389  32.0          4         135.0  ...          11.6          82       1
    # 390  28.0          4         120.0  ...          18.6          82       1
    # 391  31.0          4         119.0  ...          19.4          82       1
    #
    # [392 rows x 8 columns]

    # Define the edges
    edges = [
        ("cylinders", "displacement"),
        ("displacement", "model_year"),
        ("displacement", "weight"),
        ("displacement", "horsepower"),
        ("weight", "model_year"),
        ("weight", "mpg"),
        ("horsepower", "acceleration"),
        ("mpg", "model_year"),
    ]

    # Create DAG based on edges
    DAG = bn.make_DAG(edges)

    # Create visualizations
    bn.plot(DAG, output='static')
    bn.plot(DAG, output='graphviz')

.. _fig_auto_mpg_DAG_edges:

.. figure:: ../figs/auto_mpg_DAG_edges.png

We can now discretize the continuous columns as follows:

.. code-block:: python

    # Set continuous columns as float
    continuous_columns = ["mpg", "displacement", "horsepower", "weight", "acceleration"]

    # Discretize the continuous columns
    df_discrete = bn.discretize(df, edges, continuous_columns, max_iterations=1)

    # Print results
    print(df_discrete)
    #                 mpg  cylinders  ... model_year origin
    # 0     (17.65, 21.3]          8  ...         70      1
    # 1    (8.624, 15.25]          8  ...         70      1
    # 2     (17.65, 21.3]          8  ...         70      1
    # 3    (15.25, 17.65]          8  ...         70      1
    # 4    (15.25, 17.65]          8  ...         70      1
    # ..              ...        ...  ...        ...    ...
    # 387   (25.65, 28.9]          4  ...         82      1
    # 388    (28.9, 46.6]          4  ...         82      2
    # 389    (28.9, 46.6]          4  ...         82      1
    # 390   (25.65, 28.9]          4  ...         82      1
    # 391    (28.9, 46.6]          4  ...         82      1
    #
    # [392 rows x 8 columns]

At this point, the dataset is no different from any other discrete dataset. We can specify the DAG together with the discrete dataframe and fit a model using ``bnlearn``.

Structure Learning (discretized data)
**************************************

We will learn the structure on the discretized continuous data. Note that the data is also discretized on a set of edges, which may introduce a bias in the learned structure.

.. code-block:: python

    # Learn the structure
    model = bn.structure_learning.fit(df_discrete, methodtype='hc', scoretype='bic')

    # Learn the parameters
    model = bn.parameter_learning.fit(model, df_discrete)

    # Perform independence test
    model = bn.independence_test(model, df_discrete, prune=True)
    # [bnlearn] >Compute edge strength with [chi_square]
    # [bnlearn] >Edge [weight <-> mpg] [P=0.999112] is excluded because it was not significant (P<0.05) with [chi_square]

    # Create 3 types of visualizations
    bn.plot(model, edge_label='logp', output='static')
    bn.plot(model, edge_label='logp', output='graphviz')
    bn.plot(model, edge_label='logp', output='interactive', params_interactive={'filepath': r'c:\auto_mpg.html'})

.. |fig2b| image:: ../figs/fig2b.png

.. table::
   :align: center

   +----------+
   | |fig2b|  |
   +----------+

.. raw:: html

        <iframe
            src="https://raw.githack.com/erdogant/bnlearn/master/docs/figs/fig2b.html"
            width="850"
            height="600"
            frameborder="0"
            style="border: none;">
        </iframe>



Parameter Learning (discretized data)
*************************************

Let's continue with parameter learning on the continuous dataset and see whether we can estimate the CPDs.

.. code-block:: python

    # Fit model based on DAG and discretized continuous columns
    model = bn.parameter_learning.fit(DAG, df_discrete)

    # Alternative: Use MLE method
    # model_mle = bn.parameter_learning.fit(DAG, df_discrete, methodtype="maximumlikelihood")

After fitting the model on the DAG and dataframe, we can perform the independence test to remove any spurious edges and create a plot. In this case, the tooltips will contain the CPDs as these are computed with parameter learning.

.. code-block:: python

    # Perform independence test
    model = bn.independence_test(model, df, prune=True)

    # Create visualizations
    bn.plot(model, output='static', edge_label='p_value')
    bn.plot(model, output='graphviz', edge_label='p_value')
    bn.plot(model, output='interactive')

.. |fig3b| image:: ../figs/fig_cont_1b.png

.. table::
   :align: center

   +----------+
   | |fig3b|  |
   +----------+


There are various ways to investigate the results further, such as examining the CPDs.

.. code-block:: python

    # Print CPDs
    print(model["model"].get_cpds("mpg"))

.. table::

    +---------------------+-----+--------------------------+
    | weight              | ... | weight((3657.5, 5140.0]) |
    +---------------------+-----+--------------------------+
    | mpg((8.624, 15.25]) | ... | 0.29931972789115646      |
    +---------------------+-----+--------------------------+
    | mpg((15.25, 17.65]) | ... | 0.19727891156462582      |
    +---------------------+-----+--------------------------+
    | mpg((17.65, 21.3])  | ... | 0.13313896987366375      |
    +---------------------+-----+--------------------------+
    | mpg((21.3, 25.65])  | ... | 0.12439261418853255      |
    +---------------------+-----+--------------------------+
    | mpg((25.65, 28.9])  | ... | 0.12439261418853255      |
    +---------------------+-----+--------------------------+
    | mpg((28.9, 46.6])   | ... | 0.12147716229348882      |
    +---------------------+-----+--------------------------+

.. code-block:: python

    # Print weight categories
    print("Weight categories: ", df_disc["weight"].dtype.categories)
    # Weight categories:  IntervalIndex([(1577.73, 2217.0], (2217.0, 2959.5], (2959.5, 3657.5], (3657.5, 5140.0]], dtype='interval[float64, right]')

Making Inferences
*****************

Making inferences can be performed using the fitted model. Note that the evidence should be discretized, for which we can use the ``discretize_value`` function.

.. code-block:: python

    # Discretize evidence
    evidence = {"weight": bn.discretize_value(df_discrete["weight"], 3000.0)}
    print(evidence)
    # {'weight': Interval(2959.5, 3657.5, closed='right')}

    # Perform inference
    print(bn.inference.fit(model, variables=["mpg"], evidence=evidence))

.. table::

    +---------------------+------------+
    | mpg                 |   phi(mpg) |
    +=====================+============+
    | mpg((8.624, 15.25]) |     0.1510 |
    +---------------------+------------+
    | mpg((15.25, 17.65]) |     0.1601 |
    +---------------------+------------+
    | mpg((17.65, 21.3])  |     0.2665 |
    +---------------------+------------+
    | mpg((21.3, 25.65])  |     0.1540 |
    +---------------------+------------+
    | mpg((25.65, 28.9])  |     0.1327 |
    +---------------------+------------+
    | mpg((28.9, 46.6])   |     0.1358 |
    +---------------------+------------+

Quantiles, intervals and Hartemink
=========================================

The Bayesian method above needs the edges of the network. The following methods only need the data, and can therefore be used before structure learning. Columns that are not continuous remain the same.

* ``quantile``: every bin has the same number of rows. This is the best choice for skewed variables.
* ``interval``: every bin has the same width. With outliers, most rows can end up in one bin.
* ``hartemink``: starts with many small bins (``initial_bins``), and merges neighbouring bins until ``bins`` are left. Each time, the two bins are merged for which the least information about the other variables is lost [3]_.

.. code-block:: python

    # Import libraries
    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # y is high if x is smaller than -2 or larger than 2
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, 2000)
    df = pd.DataFrame({'x': x, 'y': (np.abs(x) > 2) * 3.0 + rng.normal(0, 0.5, 2000)})

    # Three bins with the same number of rows
    df_quantile = bn.discretize(df, method='quantile', bins=3)
    print(df_quantile['x'].cat.categories)
    # Rounded: [(-3.06, -1.01], (-1.01, 1.03], (1.03, 3.00]]

    # Three bins that keep the relation between x and y
    df_hartemink = bn.discretize(df, method='hartemink', bins=3)
    print(df_hartemink['x'].cat.categories)
    # Rounded: [(-3.06, -2.12], (-2.12, 1.83], (1.83, 3.00]]

    # Learn the structure on the discretized data
    model = bn.structure_learning.fit(df_hartemink, methodtype='hc')

The bins of Hartemink are close to -2 and 2, where the value of y changes. The quantiles are at -1 and 1, because these are not aware of the other variable. Hartemink is therefore a good choice if the relations between the variables matter. It looks at pairs of variables, and needs at least two of them.


References
=========================================

.. [1] Chen, Y.-C., Wheeler, T. A., & Kochenderfer, M. J. (2015). Learning discrete Bayesian networks from continuous data. arXiv. https://arxiv.org/abs/1512.02406

.. [2] Julia 0.4 implementation. (n.d.). LearnDiscreteBayesNets.jl. https://github.com/sisl/LearnDiscreteBayesNets.jl

.. [3] Hartemink, A. J. (2001). Principled computational methods for the validation and discovery of genetic regulatory networks. PhD thesis, Massachusetts Institute of Technology.

.. include:: add_bottom.add
