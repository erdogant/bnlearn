Black and white lists
========================

Input variablescan be black or white listed in the model.
When variables are black listed, they are excluded from the search and the resulting model will not contain any of those edges. If variables are white listed, the search is limited to only those edges. The resulting model will then only contain edges that are in white_list.

**White list example**

.. code-block:: python

    import bnlearn
    # Load example mixed dataset
    df_raw = bnlearn.fetch(name='titanic', as_dataframe=True)

    # Convert to onehot
    dfhot, dfnum = bnlearn.df2onehot(df_raw)

    # Structure learning by including only 'Survived','Pclass','Sex','Embarked','Parch'.
    DAG_nodes = bnlearn.structure_learning.fit(dfnum, methodtype='hc', bw_list_method='nodes', white_list=['Survived','Pclass','Sex','Embarked','Parch'])

    # Structure learning by enforcing variables 'Survived','Pclass','Sex','Embarked','Parch'.
    DAG_edges = bnlearn.structure_learning.fit(dfnum, methodtype='hc', bw_list_method='edges', white_list=['Survived','Pclass','Sex','Embarked','Parch'])

    # Plot
    Gf = bnlearn.plot(DAG_nodes)
    Ge = bnlearn.plot(DAG_edges)



**Black list example**

.. code-block:: python

    import bnlearn
    # Load example mixed dataset
    df_raw = bnlearn.fetch(name='titanic', as_dataframe=True)

    # Convert to onehot
    dfhot, dfnum = bnlearn.df2onehot(df_raw)

    # Structure learning after removing 'Survived','Pclass','Sex','Embarked','Parch'.
    DAG_nodes = bnlearn.structure_learning.fit(dfnum, methodtype='hc', bw_list_method='nodes', black_list=['Survived','Pclass','Sex','Embarked','Parch'])

    # Structure learning by enforcing variables 'Survived','Pclass','Sex','Embarked','Parch'.
    DAG_edges = bnlearn.structure_learning.fit(dfnum, methodtype='hc', bw_list_method='edges', black_list=['Survived','Pclass','Sex','Embarked','Parch'])

    # Plot
    Gf = bnlearn.plot(DAG_nodes)
    Ge = bnlearn.plot(DAG_edges)


**Black list from the order in time**

Often it is known that some variables come before others: age can influence smoking, but smoking can not influence age. ``bn.tiers2blacklist`` creates the black list from such an order. Edges from a later to an earlier tier are black listed, and edges within a tier are allowed in both directions.

.. code-block:: python

    import bnlearn as bn
    df = bn.fetch('sprinkler', as_dataframe=True)

    # From early to late, with one or more variables per tier
    black_list = bn.tiers2blacklist([['Cloudy'], ['Rain', 'Sprinkler'], ['Wet_Grass']])

    # Or a complete order: bn.tiers2blacklist(['Cloudy', 'Rain', 'Sprinkler', 'Wet_Grass'])

    model = bn.structure_learning.fit(df, methodtype='hc', black_list=black_list, bw_list_method='edges')



.. include:: add_bottom.add
