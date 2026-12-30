BNLearn's Documentation
=======================

|python| |pypi| |docs| |LOC| |downloads_month| |downloads_total| |license| |forks| |open issues| |project status| |medium| |colab| |DOI| |donate|


-----------------------------------

.. |landscape| image:: ../figs/Landscape_Causal_Discovery_Bnlearn_for_python.png

.. table::
   :align: center

   +---------------+
   | |landscape|   |
   +---------------+

-----------------------------------

*Bnlearn* is for causal discovery using in Python!

* Contains the most-wanted Bayesian pipelines for Causal Discovery
* Simple and intuitive
* Focus on structure learning, parameter learning and inference
* Supports discrete, continuous (linear-Gaussian), and hybrid Conditional Gaussian networks


-----------------------------------

Support BNLearn
----------------
Yes! This library is entirely free but it runs on `coffee <https://buymeacoffee.com/erdogant>`_! :)

.. raw:: html

    <iframe
        srcdoc='<a href="https://www.buymeacoffee.com/erdogant" target="_blank"><img src="https://img.buymeacoffee.com/button-api/?text=Buy me a coffee&amp;emoji=&amp;slug=erdogant&amp;button_colour=FFDD00&amp;font_colour=000000&amp;font_family=Cookie&amp;outline_colour=000000&amp;coffee_colour=ffffff" /></a>'
        style="border:none; width:250px; height:80px;">
    </iframe>


-----------------------------------

.. tip::
	* `The Complete Starter Guide For Causal Discovery Using Bayesian Modeling. <https://medium.com/data-science-collective/the-complete-starter-guide-for-causal-discovery-using-bayesian-modeling-8853eb860d02>`_
	* `The Starters Guide to Causal Structure Learning with Bayesian Methods in Python. <https://medium.com/data-science-collective/the-starters-guide-to-causal-structure-learning-with-bayesian-methods-in-python-e3b90f49c99c>`_
	* `Chat with Your Dataset using Bayesian Inferences. <https://medium.com/data-science-collective/chat-with-your-dataset-using-bayesian-inferences-1afdbfd4bada>`_
	* `Human-Machine Collaboration with Bayesian Modeling: Learn To Combine Knowledge With Data. <https://medium.com/data-science-collective/human-machine-collaboration-with-bayesian-modeling-learn-to-combine-knowledge-with-data-1ee9bcd67745>`_
	* `Synthetic Data: The Essentials Of Data Generation Using Bayesian Sampling. <https://medium.com/data-science-collective/synthetic-data-the-essentials-of-data-generation-using-bayesian-sampling-6d072e97e09d>`_
	* `Can LLMs Discover Cause and Effect? A Benchmark Against Bayesian Models. <https://medium.com/data-science-collective/can-llms-discover-cause-and-effect-a-benchmark-against-bayesian-models-33ed35a26028>`_
	* `Six Causal Libraries Compared: Which Bayesian Approach Finds Hidden Causes in Your Data? <https://medium.com/data-science-collective/six-causal-libraries-compared-which-bayesian-approach-finds-hidden-causes-in-your-data-9fa66fd02825>`_
	* `Why Prediction Isn’t Enough: Using Bayesian Models to Change the Outcome. <https://medium.com/data-science-collective/why-prediction-isnt-enough-using-bayesian-models-to-change-the-outcome-5c9cf9f65a75>`_
	* `Do-Calculus and Causal Interventions: A Practical Guide to Asking “What If” Questions. <https://medium.com/data-science-collective/do-calculus-and-causal-interventions-a-practical-guide-to-asking-what-if-questions-f6783bbfb28d>`_


-----------------------------------

.. raw:: html

        <iframe
            src="https://raw.githack.com/erdogant/bnlearn/master/docs/figs/sprinkler.html"
            width="850"
            height="600"
            frameborder="0"
            style="border: none;">
        </iframe>


-----------------------------------

.. note::
	**Your ❤️ is important to keep maintaining this package.** You can `support <https://erdogant.github.io/bnlearn/pages/html/Documentation.html>`_ in various ways, have a look at the `sponser page <https://github.com/sponsors/erdogant>`_.
	Report bugs, issues and feature extensions at `github <https://github.com/erdogant/bnlearn/>`_ page.

	.. code-block:: console

	   pip install bnlearn

-----------------------------------


Contents
========

.. toctree::
   :maxdepth: 2
   :caption: Quickstart

   Introduction
   Quickstart


.. toctree::
   :maxdepth: 2
   :caption: Installation

   Installation

.. toctree::
  :maxdepth: 2
  :caption: Discretizing

  Discretizing

.. toctree::
  :maxdepth: 2
  :caption: Structure learning

  Structure learning
  hnet_skeleton
  Edge strength
  Prior beliefs
  Structural EM
  Related data sets
  Cross validation
  Compare networks


.. toctree::
  :maxdepth: 2
  :caption: Parameter learning

  Parameter learning


.. toctree::
  :maxdepth: 2
  :caption: Inference

  Inference


.. toctree::
  :maxdepth: 2
  :caption: Continuous Data

  Continuous Data


.. toctree::
  :maxdepth: 2
  :caption: Mixed Data

  Mixed data


.. toctree::
  :maxdepth: 2
  :caption:   Predict

  Predict

.. toctree::
  :maxdepth: 2
  :caption: Synthetic Data

  Sampling


.. toctree::
  :maxdepth: 2
  :caption: Plot

  Plot


.. toctree::
  :maxdepth: 2
  :caption: Other functionalities

  independence_test
  Create DAG
  impute
  Example Datasets
  whitelist_blacklist
  topological_sort
  dataframe conversions
  Structure_scores
  saving and loading


.. toctree::
  :maxdepth: 2
  :caption: Examples

  Examples

.. toctree::
  :maxdepth: 2
  :caption: Use Cases

  UseCases


.. toctree::
  :maxdepth: 2
  :caption: Parameters and attributes

  bnlearn.structure_learning
  bnlearn.parameter_learning
  bnlearn.inference
  bnlearn.strength
  bnlearn.crossval
  bnlearn.network
  bnlearn.export
  bnlearn.impute
  bnlearn.structural_em
  bnlearn.bnlearn


.. toctree::
  :maxdepth: 2
  :caption: Notebook Examples

  notebook


.. toctree::
  :maxdepth: 1
  :caption: Documentation

  Documentation




Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`




.. |python| image:: https://img.shields.io/pypi/pyversions/bnlearn.svg
    :alt: |Python
    :target: https://erdogant.github.io/bnlearn/

.. |pypi| image:: https://img.shields.io/pypi/v/bnlearn.svg
    :alt: |Python Version
    :target: https://pypi.org/project/bnlearn/

.. |docs| image:: https://img.shields.io/badge/Sphinx-Docs-blue.svg
    :alt: Sphinx documentation
    :target: https://erdogant.github.io/bnlearn/

.. |LOC| image:: https://sloc.xyz/github/erdogant/bnlearn/?category=code
    :alt: lines of code
    :target: https://github.com/erdogant/bnlearn

.. |downloads_month| image:: https://static.pepy.tech/personalized-badge/bnlearn?period=month&units=international_system&left_color=grey&right_color=brightgreen&left_text=PyPI%20downloads/month
    :alt: Downloads per month
    :target: https://pepy.tech/project/bnlearn

.. |downloads_total| image:: https://static.pepy.tech/personalized-badge/bnlearn?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=Downloads
    :alt: Downloads in total
    :target: https://pepy.tech/project/bnlearn

.. |license| image:: https://img.shields.io/badge/license-MIT-green.svg
    :alt: License
    :target: https://github.com/erdogant/bnlearn/blob/master/LICENSE

.. |forks| image:: https://img.shields.io/github/forks/erdogant/bnlearn.svg
    :alt: Github Forks
    :target: https://github.com/erdogant/bnlearn/network

.. |open issues| image:: https://img.shields.io/github/issues/erdogant/bnlearn?style=flat-square
    :alt: Open Issues
    :target: https://github.com/erdogant/bnlearn/issues

.. |project status| image:: http://www.repostatus.org/badges/latest/active.svg
    :alt: Project Status
    :target: http://www.repostatus.org/#active

.. |medium| image:: https://img.shields.io/badge/Medium-Blog-green.svg
    :alt: Medium Blog
    :target: https://erdogant.github.io/bnlearn/pages/html/Documentation.html#medium-blog

.. |donate| image:: https://img.shields.io/badge/Support%20this%20project-grey.svg?logo=github%20sponsors
    :alt: donate
    :target: https://erdogant.github.io/bnlearn/pages/html/Documentation.html#

.. |colab| image:: https://colab.research.google.com/assets/colab-badge.svg
    :alt: Colab example
    :target: https://erdogant.github.io/bnlearn/pages/html/Documentation.html#colab-notebook

.. |DOI| image:: https://zenodo.org/badge/231263493.svg
    :alt: Cite
    :target: https://zenodo.org/badge/latestdoi/231263493


.. include:: add_bottom.add
