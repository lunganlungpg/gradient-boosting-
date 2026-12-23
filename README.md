# Learn gradient boosting

[![tests](https://github.com/lunganlungpg/gradient-boosting-/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/gradient-boosting-/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lunganlungpg/gradient-boosting-/blob/main/notebooks/gradient_boosting_tutorial.ipynb)

A short course on the models behind XGBoost, LightGBM and CatBoost: eight lessons, a boosting library of about 300 lines to read, an interactive page, a notebook, and four worked examples with honest results.

![A boosted model after 0, 1, 5 and 40 trees, and the errors that remain](figures/stages.svg)

*Boosting adds small trees one after another. Each tree (black, bottom row) is fitted to what the model (blue, top row) still gets wrong.*

## Start here

| you want to | go to |
| --- | --- |
| see it move | [Interactive page](https://lunganlungpg.github.io/gradient-boosting-/) with three experiments and a quiz |
| write it yourself | [Notebook](notebooks/gradient_boosting_tutorial.ipynb), about 30 minutes, runs on Colab |
| understand it properly | [Lessons](#lessons) 1 to 4 |
| choose a library | [Lesson 5](docs/lessons/05_the_libraries.md) |
| solve a problem like yours | [Four worked examples](docs/lessons/06_worked_examples.md) |

You need basic Python and the idea of a mean and a derivative.

## Lessons

1. [The idea](docs/lessons/01_the_idea.md): boosting by hand with four numbers
2. [The mathematics](docs/lessons/02_the_mathematics.md): gradients, leaf values, gain
3. [Trees and splits](docs/lessons/03_trees_and_splits.md): exact and histogram search, missing values, growth
4. [Tuning](docs/lessons/04_tuning.md): what matters, in which order, and honest validation
5. [XGBoost, LightGBM, CatBoost](docs/lessons/05_the_libraries.md): differences, and common claims checked
6. [Four worked examples](docs/lessons/06_worked_examples.md)
7. [Reading a model](docs/lessons/07_interpretation.md): importance, SHAP, and what they do not show
8. [Pitfalls and checklist](docs/lessons/08_pitfalls.md)

Lessons 1 to 4 end with exercises and answers.

## Which model for which problem

| model | example | why it fits | what the example showed |
| --- | --- | --- | --- |
| **XGBoost** | Credit default from income, credit history and transactions | Handles missing values, L1 and L2 penalties, accepts custom losses | Moving the cut-off to 1/11 costs as little as a custom asymmetric loss (346 and 352 per 1000 applicants; 510 with the cut-off 0.5) |
| **GBM, XGBoost** | Crop yield from nitrogen, soil EC, elevation, rain and moisture | Finds plateaus and nitrogen × moisture interactions by itself | Random validation reports 0.42 t/ha, new fields give 0.65; a quadratic model reaches 0.63 |
| **LightGBM** | Click prediction and search ranking | Histograms and leaf-wise trees for large tables, ranking objectives | About 25 times faster than exact splits on a million rows, but level with XGBoost's histogram; LambdaRank gives the best order |
| **CatBoost** | Customer churn from city, device, tier and product category | Takes columns with thousands of categories as they are | Best of seven ways to handle 3 000 cities (AUC 0.751; one-hot 0.696) |

![Seven ways to use a column with 3000 cities](figures/churn.svg)

*Example 4. Target encoding on the training rows looks excellent on those rows (grey) and disappoints on new customers (blue).*

All data are simulated, so the truth is known and every number can be reproduced. The results show what can happen; they do not rank the libraries for all data.

## Run the code

Python 3.11 or later.

```bash
git clone https://github.com/lunganlungpg/gradient-boosting-.git
cd gradient-boosting-
pip install -e ".[examples]"
```

The library from scratch needs only NumPy:

```python
import numpy as np
from boostlab import GradientBoosting, Logistic
from boostlab.losses import sigmoid

rng = np.random.default_rng(1)
X = rng.normal(size=(600, 3))
y = (X[:, 0] * X[:, 1] + 0.5 * rng.normal(size=600) > 0).astype(float)

model = GradientBoosting(n_trees=300, learning_rate=0.1, max_depth=3, loss=Logistic(),
                         early_stopping=20).fit(X[:400], y[:400], valid=(X[400:], y[400:]))
print(len(model.trees_), "trees kept; validation log loss", min(model.valid_loss_))
```

| file | contents |
| --- | --- |
| [`tree.py`](src/boostlab/tree.py) | a tree on gradients: gain, leaf values, missing values, pruning |
| [`boosting.py`](src/boostlab/boosting.py) | the loop, learning rate, subsampling, early stopping |
| [`losses.py`](src/boostlab/losses.py) | squared error, logistic, asymmetric logistic, quantile |
| [`encoding.py`](src/boostlab/encoding.py) | leaking and ordered target encoding |

The tests check that its predictions agree with XGBoost to within 0.001. It is meant for reading; for real work use the libraries.

To reproduce all results (about 15 minutes, most of it for the exact split search on a million rows):

```bash
pip install -r requirements.txt
python -m examples.credit_default
python -m examples.yield_fertility
python -m examples.click_ranking
python -m examples.churn_categories
python scripts/make_figures.py
python scripts/build_page.py
```

## Contributing

Found an error, or an explanation that is hard to follow? Please open an [issue](https://github.com/lunganlungpg/gradient-boosting-/issues) and name the lesson.

## Citation and licence

Cite with [`CITATION.cff`](CITATION.cff). Released under the [MIT licence](LICENSE).
