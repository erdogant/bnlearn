Impute
=========================================

The ``bnlearn`` library provides three imputation methods for handling missing data:

* ``bn.impute.network`` uses a learned Bayesian network. It can be used for discrete, continuous and mixed data.
* ``bn.impute.knn`` and ``bn.impute.mice`` do not require a network.

In the KNN and MICE methods, categorical columns are excluded first, and missing numerical values are imputed using either the KNN or MICE approach. Once the numerical values are imputed, the resulting DataFrame is used to build a Nearest Neighbors (NN) model. Finally, missing categorical values are imputed using the 1-NN model based on the imputed numerical data.

KNN Imputer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Impute missing values in a DataFrame using K-Nearest Neighbors (KNN) imputation. This method finds the k-nearest neighbors for each missing value and imputes the value based on the neighbors' values.

Let's load a dataframe with missing values and perform the imputation:

.. code-block:: python

    # Initialize libraries
    import bnlearn as bn
    import pandas as pd

    # Load the dataset
    df = pd.read_csv('http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data-original', 
                     delim_whitespace=True, 
                     header=None, 
                     names=['mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 
                            'acceleration', 'model year', 'origin', 'car name'])

    # Create some identical rows as test-case
    df.loc[1] = df.loc[0]
    df.loc[11] = df.loc[10]
    df.loc[50] = df.loc[20]

    # Set few rows to None
    index_nan = [0, 10, 20]
    carnames = df['car name'].loc[index_nan]
    df['car name'].loc[index_nan] = None
    df.isna().sum()

    # KNN imputer
    dfnew = bn.impute.knn(df, n_neighbors=3, weights='distance', string_columns=['car name'])
    # Results
    np.all(dfnew['car name'].loc[index_nan].values == carnames.values)

MICE Imputer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Impute missing values in a DataFrame using Multiple Imputation by Chained Equations (MICE). This method performs multiple imputations by iteratively modeling each variable with missing values as a function of other variables.

Key features include:

* Supports MICE imputation for numeric columns
* String/categorical columns are encoded before imputation and restored post-imputation
* Includes options to specify the imputation estimator, number of iterations (max_iter), and verbosity level for logging
* Numeric columns are auto-identified and converted for imputation where necessary
* This enhancement improves missing data handling and supports mixed-type datasets

Let's load a dataframe with missing values and perform the imputation:

.. code-block:: python

    # Initialize libraries
    import bnlearn as bn
    import pandas as pd

    # Load the dataset
    df = pd.read_csv('http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data-original', 
                     delim_whitespace=True, 
                     header=None, 
                     names=['mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 
                            'acceleration', 'model year', 'origin', 'car name'])

    # Create some identical rows as test-case
    df.loc[1] = df.loc[0]
    df.loc[11] = df.loc[10]
    df.loc[50] = df.loc[20]

    # Set few rows to None
    index_nan = [0, 10, 20]
    carnames = df['car name'].loc[index_nan]
    df['car name'].loc[index_nan] = None
    df.isna().sum()

    # MICE imputer
    dfnew = bn.impute.mice(df, max_iter=5, string_columns='car name')
    # Results
    np.all(dfnew['car name'].loc[index_nan].values == carnames.values)


Impute with the network
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Bayesian network describes how the variables depend on each other, and can therefore tell what a missing value most likely was. ``bn.impute.network`` replaces every missing value by its most likely state (discrete) or its expected value (continuous), given all values that are observed in the same row. A row can have any number of missing values.

Structure learning requires complete data. The network is therefore learned on the complete rows first, and is then used to impute the other rows.

.. code-block:: python

    # Initialize libraries
    import bnlearn as bn
    import numpy as np
    import pandas as pd

    # Machines of three types. The temperature depends on the type, the wear on both, and the failure on the temperature.
    rng = np.random.default_rng(42)
    n = 2000
    kind = rng.choice(['L', 'M', 'H'], n, p=[0.5, 0.3, 0.2])
    temp = 60 + 10 * (kind == 'M') + 20 * (kind == 'H') + rng.normal(0, 4, n)
    wear = np.where(kind == 'H', 2.0, 1.0) * temp + rng.normal(0, 5, n)
    failure = np.where(rng.random(n) < 1 / (1 + np.exp(-(temp - 75) / 3)), 'yes', 'no')
    df = pd.DataFrame({'type': kind, 'temp': temp, 'wear': wear, 'failure': failure})

    # Remove 10% of the values
    df_missing = df.mask(rng.random(df.shape) < 0.1)

    # Learn the network on the complete rows
    complete = df_missing.dropna()
    model = bn.structure_learning.fit(complete, methodtype='hc')
    model = bn.parameter_learning.fit(model, complete)

    # Impute with the network
    df_imputed = bn.impute.network(df_missing, model, seed=42)

    # Compare with the values that were removed
    missing = df_missing.isna()
    print((df_imputed['type'] == df['type'])[missing['type']].mean())
    # 0.92
    print((df_imputed['temp'] - df['temp'])[missing['temp']].abs().mean())
    # 2.2

The type of the machine is correct in 92% of the cases, while always choosing the most common type would be correct in 50%. The temperature is on average 2.2 degrees off.

.. note::
    Pandas stores whole numbers as decimals if values are missing. States such as 0 and 1 then become 0.0 and 1.0, and are seen as continuous. Convert these back after removing the incomplete rows: ``complete = df_missing.dropna().astype({'column': int})``.

**Comparison with KNN and MICE**

The table shows the averages on simulated data with 2000 rows, of which 10% of the values were removed (2% for the alarm network, which has 37 variables). The network was learned on the complete rows with hill climbing. For discrete variables, higher is better (fraction of correct values). For continuous variables, lower is better (root mean squared error, divided by the standard deviation of the variable).

.. table::

    +------------------------------------------+-----------+-------+-------+
    | Data                                     | network   | KNN   | MICE  |
    +==========================================+===========+=======+=======+
    | Mixed, discrete variables (correct)      | 0.88      | 0.78  | 0.79  |
    +------------------------------------------+-----------+-------+-------+
    | Mixed, continuous variables (error)      | 0.28      | 0.68  | 0.93  |
    +------------------------------------------+-----------+-------+-------+
    | Discrete, alarm network (correct)        | 0.95      | 0.91  | 0.91  |
    +------------------------------------------+-----------+-------+-------+
    | Continuous (error)                       | 0.49      | 0.67  | 0.49  |
    +------------------------------------------+-----------+-------+-------+

The difference is large for mixed data, because KNN and MICE do not use the categories to impute the numbers. For continuous data with linear relations, MICE is just as good. These data sets are sampled from a Bayesian network, which is favorable for the network method.

**When to be careful**

* The network is learned on complete rows only. If many rows are incomplete, or if the incomplete rows are different from the others, then the network does not represent all data. Use :doc:`Structural EM` in that case.
* Every missing value gets the best single estimate. The imputed values vary less than real values, and relations between variables look stronger than they are. Avoid conclusions about the uncertainty that are based on imputed data. With ``method='sample'``, the missing values are drawn from their distribution instead: single values are then further off, but the variation and the relations between the variables are kept.
* A value remains missing, with a warning, if the observed values in the row are not possible according to the model. An example is a state that does not occur in the training data.
* The result is exact, except for a missing continuous value with a discrete child. This is computed with samples: use ``n_samples`` for the number of samples and ``seed`` for the same result every time.


.. include:: add_bottom.add