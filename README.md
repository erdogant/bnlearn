<div align="center">

<a href="https://github.com/erdogant/bnlearn">
  <img src="https://raw.githubusercontent.com/erdogant/bnlearn/master/docs/figs/logo.png" alt="bnlearn logo" width="240">
</a>

### Learn cause and effect from your data, and ask it "what if?"

[![Project Status](http://www.repostatus.org/badges/latest/active.svg)](http://www.repostatus.org/#active)
[![Python](https://img.shields.io/pypi/pyversions/bnlearn)](https://pypi.org/project/bnlearn/)
[![PyPI Version](https://img.shields.io/pypi/v/bnlearn)](https://pypi.org/project/bnlearn/)
[![Downloads](https://pepy.tech/badge/bnlearn/month)](https://pepy.tech/project/bnlearn)
[![Downloads](https://pepy.tech/badge/bnlearn)](https://pepy.tech/project/bnlearn)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/erdogant/bnlearn/blob/master/LICENSE)

[![Docs](https://img.shields.io/badge/Sphinx-Docs-Green)](https://erdogant.github.io/bnlearn/)
[![Medium](https://img.shields.io/badge/Medium-Blog-black)](https://erdogant.github.io/bnlearn/pages/html/Documentation.html#blog-posts)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://erdogant.github.io/bnlearn/pages/html/Documentation.html#google-colab-notebooks)
[![skills.sh](https://skills.sh/b/erdogant/bnlearn)](https://skills.sh/erdogant/bnlearn)

[![Forks](https://img.shields.io/github/forks/erdogant/bnlearn.svg)](https://github.com/erdogant/bnlearn/network)
![GitHub Repo stars](https://img.shields.io/github/stars/erdogant/bnlearn)
[![Donate](https://img.shields.io/badge/Support%20this%20project-grey.svg?logo=github%20sponsors)](https://erdogant.github.io/bnlearn/pages/html/Documentation.html#)

[Documentation](https://erdogant.github.io/bnlearn/) •
[Quick start](#quick-start) •
[Notebooks](https://erdogant.github.io/bnlearn/pages/html/Documentation.html#google-colab-notebooks) •
[Blogs](#learn-more) •
[Issues](https://github.com/erdogant/bnlearn/issues)

</div>

``bnlearn`` is a Python package for causal discovery with Bayesian networks. It learns which variables influence each other, estimates how strongly, and uses the network to answer questions, predict outcomes and generate data. It works with **discrete, continuous and mixed data**, and detects the type automatically.

```bash
pip install bnlearn
```

## What can it do?

| Your data | [Structure<br>learning][sl] | [Parameter<br>learning][pl] | [Inference][inf] | [Do-calculus<br>(what if)][do] | [Predict][pred] | [Synthetic<br>data][sam] | [Missing<br>values][imp] |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **Discrete** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **[Continuous][con]** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **[Mixed][mix]** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

Also included: [counterfactuals][cf], [edge strength][edge], [cross-validation][cv], [network comparison](https://erdogant.github.io/bnlearn/pages/html/Compare%20networks.html) and [interactive plots](https://erdogant.github.io/bnlearn/pages/html/Plot.html).

<details>
<summary><b>Which methods are available for which data?</b></summary>

| | Discrete | Continuous | Mixed |
|:--|:--|:--|:--|
| **Example** | Yes/no, categories | Measurements | Both combined |
| **Score-based search**<br>hill climbing, tabu, exhaustive | ✅ | ✅ | ✅ |
| **Constraint-based search**<br>PC | ✅ | ✅ | ✅ |
| **Hybrid search**<br>MMHC, H2PC, RSMAX2 | ✅ | ✅ | ✅ |
| **Tree-based**<br>Chow-Liu, TAN, naive Bayes | ✅ | ❌ | ❌ |
| **LiNGAM**<br>Direct, ICA | ❌ | ✅ | Categories as numbers |
| **Model** | Probability tables | Linear Gaussian | Conditional Gaussian |
| **Inference** | Exact | Exact | Exact or sampling |
| **[Counterfactuals][cf]**<br>what would have happened | ✅ | ✅ | ✅ |
| **[Edge strength][edge]**<br>tests and bootstrap | ✅ | ✅ | ✅ |
| **[Cross-validation][cv]**<br>compare networks and methods | ✅ | ✅ | ✅ |
| **Export to BIF/NET**<br>for R, Hugin, GeNIe | ✅ | ❌ | ❌ |

</details>

## Quick start

```python
import bnlearn as bn

# Example data: Cloudy, Sprinkler, Rain, Wet_Grass
df = bn.fetch('sprinkler', as_dataframe=True)

# 1. Learn which variables influence each other
model = bn.structure_learning.fit(df)

# 2. Learn the probabilities
model = bn.parameter_learning.fit(model, df)

# 3. Ask questions
bn.inference.fit(model, variables=['Rain'], evidence={'Wet_Grass': 1})

# 4. Plot the network
bn.plot(model)
```

### Seeing is not doing

Predictions tell you what goes together. Decisions need to know what happens if you *change* something. If you **see** that the sprinkler is on, it is probably not cloudy. If you **turn it on yourself**, the weather does not change. A causal network knows the difference:

```python
model = bn.fetch('sprinkler')

# Seeing: P(Cloudy=1 | Sprinkler=1) = 0.17
bn.inference.fit(model, variables=['Cloudy'], evidence={'Sprinkler': 1})

# Doing: P(Cloudy=1 | do(Sprinkler=1)) = 0.50
bn.inference.fit(model, variables=['Cloudy'], do={'Sprinkler': 1})
```

<p align="center">
  <img src="https://raw.githubusercontent.com/erdogant/bnlearn/master/docs/figs/readme_seeing_vs_doing.png" alt="Seeing that the sprinkler is on gives a probability of 17 percent for cloudy. Turning it on gives 50 percent, because the edge from cloudy to sprinkler is removed." width="760">
</p>

### Mixed data, without discretizing

Combine categories and measurements in one network, and add what you already know. Here, a variable can not be caused by one that comes later in the order:

```python
df = bn.fetch('titanic', as_dataframe=True)
order = ['Sex', 'Age', 'Pclass', 'Fare', 'Survived']
df = df[order].dropna()

black_list = [(later, earlier) for i, later in enumerate(order) for earlier in order[:i]]
model = bn.structure_learning.fit(df, black_list=black_list, bw_list_method='edges')
model = bn.parameter_learning.fit(model, df)

# Probability of survival at the age of 30: 0.76 for a woman, 0.19 for a man
bn.inference.fit(model, variables=['Survived'], evidence={'Sex': 'female', 'Age': 30}, seed=42)
bn.inference.fit(model, variables=['Survived'], evidence={'Sex': 'male', 'Age': 30}, seed=42)
```

> [!TIP]
> A learned network is not proof of causality. Add [what you know](https://erdogant.github.io/bnlearn/pages/html/whitelist_blacklist.html) about the variables, and check how stable the edges are with [`bn.boot_strength`](https://erdogant.github.io/bnlearn/pages/html/Edge%20strength.html).

<details>
<summary><b>Overview of the main functions</b></summary>

| Task | Functions |
|:--|:--|
| [Learn the structure][sl] | `structure_learning.fit` `structural_em` `tiers2blacklist` |
| [Learn the parameters][pl] | `parameter_learning.fit` `check_parameters` `print_CPD` |
| [Ask questions][inf] | `inference.fit` `inference.probability` `inference.counterfactual` `inference.dsep` |
| [Predict][pred] and [generate data][sam] | `predict` `sampling` |
| [Create a network by hand](https://erdogant.github.io/bnlearn/pages/html/Create%20DAG.html) | `make_DAG` `generate_cpt` `build_cpts_from_structure` `check_model` |
| Prepare data: [missing values][imp], [discretize](https://erdogant.github.io/bnlearn/pages/html/Discretizing.html) | `impute.knn` `impute.mice` `impute.network` `discretize` `df2onehot` `dedup` |
| [Edge strength][edge] and [scores](https://erdogant.github.io/bnlearn/pages/html/Structure_scores.html) | `independence_test` `arc_strength` `boot_strength` `averaged_network` `structure_scores` `cross_validate` |
| [Compare networks](https://erdogant.github.io/bnlearn/pages/html/Compare%20networks.html) | `compare` `shd` `sid` `edge_metrics` `cpdag` |
| [Plot](https://erdogant.github.io/bnlearn/pages/html/Plot.html) | `plot` `plot_graphviz` `plot_stability` `get_node_properties` `get_edge_properties` |
| [Convert](https://erdogant.github.io/bnlearn/pages/html/dataframe%20conversions.html) | `dag2adjmat` `adjmat2vec` `adjmat2dict` `vec2adjmat` `vec2df` `query2df` `to_undirected` `topological_sort` `get_parents` |
| [Load and save](https://erdogant.github.io/bnlearn/pages/html/saving%20and%20loading.html) | `fetch` `import_DAG` `save` `load` `export_model` |

All functions start with `bn.`, and are described in the [API documentation](https://erdogant.github.io/bnlearn/pages/html/bnlearn.bnlearn.html).

</details>

## Learn more

| Topic | Read | Listen |
|:--|:-:|:-:|
| Causal discovery: overview and starters guide | [Blog](https://medium.com/data-science-collective/the-starters-guide-to-causal-structure-learning-with-bayesian-methods-in-python-e3b90f49c99c) | |
| Structure learning, from data or with expert knowledge | [Blog](https://medium.com/data-science-collective/the-complete-starter-guide-for-causal-discovery-using-bayesian-modeling-8853eb860d02) | [Podcast](https://www.gumlet.com/learn/the-starters-guide-to-causal-structure-learning-with-bayesian-methods-in-python/) |
| Parameter learning: combine knowledge with data | [Blog](https://medium.com/data-science-collective/human-machine-collaboration-with-bayesian-modeling-learn-to-combine-knowledge-with-data-1ee9bcd67745) | [Podcast](https://www.gumlet.com/learn/parameter-learning-estimating-conditional-probabilities-in-bayesian-networks-with-python/) |
| Inference: chat with your dataset | [Blog](https://medium.com/data-science-collective/chat-with-your-dataset-using-bayesian-inferences-1afdbfd4bada) | [Podcast](https://www.gumlet.com/learn/causal-inference-simplified-with-bayesian-networks-in-python/) |
| Do-calculus: ask "what if" questions | [Blog](https://medium.com/data-science-collective/do-calculus-and-causal-interventions-a-practical-guide-to-asking-what-if-questions-f6783bbfb28d) | |
| From prediction to changing the outcome | [Blog](https://medium.com/data-science-collective/why-prediction-isnt-enough-using-bayesian-models-to-change-the-outcome-5c9cf9f65a75) | |
| Generate synthetic data | [Blog](https://medium.com/data-science-collective/synthetic-data-the-essentials-of-data-generation-using-bayesian-sampling-6d072e97e09d) | [Podcast](https://www.gumlet.com/learn/generating-synthetic-data-with-bayesian-networks-in-python/) |
| Six causal libraries compared | [Blog](https://medium.com/data-science-collective/six-causal-libraries-compared-which-bayesian-approach-finds-hidden-causes-in-your-data-9fa66fd02825) | [Podcast](https://www.gumlet.com/learn/6-causal-libraries-for-beginners-and-experts/) |
| Can LLMs discover cause and effect? | [Blog](https://medium.com/data-science-collective/can-llms-discover-cause-and-effect-a-benchmark-against-bayesian-models-33ed35a26028) | |

## Installation

Python 3.12 or newer is required.

```bash
pip install bnlearn                                         # latest release
pip install "bnlearn[d3blocks]"                             # with interactive plots
pip install git+https://github.com/erdogant/bnlearn         # latest version from GitHub
```

<details>
<summary><b>Other options: uv, conda, development and tests</b></summary>

**uv**
```bash
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install bnlearn
```

**conda**
```bash
conda create -n env_bnlearn python=3.12
conda activate env_bnlearn
pip install bnlearn
```

**Development version, with tests**
```bash
git clone https://github.com/erdogant/bnlearn.git
cd bnlearn
pip install -e ".[dev]"          # or: uv pip install -e ".[dev]"
pytest -v                        # or: uv run pytest
```

</details>

**Using an AI assistant?** Install the bnlearn skill, so it knows how to use the package: [![skills.sh](https://skills.sh/b/erdogant/bnlearn)](https://skills.sh/erdogant/bnlearn)

```bash
npx skills add erdogant/bnlearn --skill bnlearn
```

---

**⭐️ Star it if you like it ⭐️**

### Star history

[![Star History Chart](https://star-history.dera.page/svg?repos=erdogant/bnlearn&type=Date)](https://star-history.dera.page/#erdogant/bnlearn&Date)

### Contributors
Thank the contributors!

<p align="left">
  <a href="https://github.com/erdogant/bnlearn/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=erdogant/bnlearn" />
  </a>
</p>

### Maintainer
* Erdogan Taskesen, github: [erdogant](https://github.com/erdogant)
* Contributions are welcome.
* Yes! This library is entirely **free** but it runs on coffee! :) Feel free to support with a <a href="https://erdogant.github.io/donate/?currency=USD&amount=5">Coffee</a>.

[![Buy me a coffee](https://img.buymeacoffee.com/button-api/?text=Buy+me+a+coffee&emoji=&slug=erdogant&button_colour=FFDD00&font_colour=000000&font_family=Cookie&outline_colour=000000&coffee_colour=ffffff)](https://www.buymeacoffee.com/erdogant)

[sl]: https://erdogant.github.io/bnlearn/pages/html/Structure%20learning.html
[pl]: https://erdogant.github.io/bnlearn/pages/html/Parameter%20learning.html
[inf]: https://erdogant.github.io/bnlearn/pages/html/Inference.html
[do]: https://erdogant.github.io/bnlearn/pages/html/Inference.html#do-calculus-intervention
[cf]: https://erdogant.github.io/bnlearn/pages/html/Inference.html#counterfactuals
[pred]: https://erdogant.github.io/bnlearn/pages/html/Predict.html
[sam]: https://erdogant.github.io/bnlearn/pages/html/Sampling.html
[imp]: https://erdogant.github.io/bnlearn/pages/html/impute.html
[edge]: https://erdogant.github.io/bnlearn/pages/html/Edge%20strength.html
[cv]: https://erdogant.github.io/bnlearn/pages/html/Cross%20validation.html
[con]: https://erdogant.github.io/bnlearn/pages/html/Continuous%20Data.html
[mix]: https://erdogant.github.io/bnlearn/pages/html/Mixed%20data.html
