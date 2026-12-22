Saving and Loading
========================

All models can be saved and loading using the :func:`bnlearn.bnlearn.save` and :func:`bnlearn.bnlearn.load` functionality.

**Example of saving and loading models**

.. code-block:: python

	# Load data
	df = bn.fetch(name='asia', as_dataframe=True)

	# Learn structure
	model = bn.structure_learning.fit(df, methodtype='tan', class_node='lung')

	# Save model
	bn.save(model, filepath='bnlearn_model', overwrite=True)

	# Load model
	model = bn.load(filepath='bnlearn_model')


Export to other programs (BIF and NET)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A saved model can only be used in Python. With :func:`bnlearn.export.export_model`, a discrete network and its probability tables are written to a text file that other programs can read. The extension sets the format:

* ``.bif``: Interchange format for Bayesian networks. Used by the R package bnlearn, among others.
* ``.net``: Hugin format. Used by Hugin and GeNIe, among others.

.. code-block:: python

	# Learn a discrete network with probability tables
	df = bn.fetch('sprinkler', as_dataframe=True)
	model = bn.structure_learning.fit(df)
	model = bn.parameter_learning.fit(model, df)

	# Write to file
	bn.export_model(model, 'sprinkler.bif')
	bn.export_model(model, 'sprinkler.net')

	# A BIF file can be loaded again
	model = bn.fetch('sprinkler.bif')

Characters that have a meaning in these formats, such as spaces, commas and brackets, are replaced by an underscore with a warning. For example, the state ``(1.5, 3.0]`` becomes ``1.5_3.0``.

.. note::
	``bn.fetch`` numbers the states of a BIF file (0, 1, 2, ...) in the order of the file, and does not keep their names. NET files can not be loaded with ``bn.fetch``. Use ``bn.save`` to continue with a model in Python.



.. include:: add_bottom.add
