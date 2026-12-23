# 6. Four worked examples

**You will learn** how the pieces work together. Each example asks one question that decides success in practice.

| | problem | question | library |
| --- | --- | --- | --- |
| 1 | [Credit default](#1-credit-default-unequal-costs) | What if one mistake costs ten times the other? | XGBoost |
| 2 | [Crop yield](#2-yield-interactions-and-honest-validation) | Does the model work in new fields? | GBM, XGBoost |
| 3 | [Clicks and search](#3-clicks-speed-and-ranking) | How long does training take, and what is a good ranking? | LightGBM |
| 4 | [Customer churn](#4-churn-categories-with-many-levels) | What to do with a column of 3 000 cities? | CatBoost |

All data are simulated, so the truth is known. Values are means over 5 data sets unless stated otherwise. Tables with standard errors are in [`results/`](../../results).

## 1. Credit default: unequal costs

[`examples/credit_default.py`](../../examples/credit_default.py): 30 000 applicants, 5 % defaults. Income is missing for 33 % of those who default and 24 % of the others.

| model | AUC | log loss |
| --- | ---: | ---: |
| Logistic regression | 0.764 | 0.183 |
| XGBoost, median imputation | 0.808 | 0.170 |
| XGBoost, missing values native | 0.808 | 0.170 |
| XGBoost, depth 10, 1000 trees, no penalty | 0.742 | 0.295 |

A missed default costs 10, refusing a good customer costs 1. Refusing pays if $`10\,p > 1 - p`$, that is if

```math
p > \frac{1}{1 + 10} = 0.09 .
```

![Cost by cut-off, calibration, and three equivalent solutions](../../figures/credit.svg)

- With the usual cut-off of 0.5 the model saves almost nothing (510 against 538 for refusing nobody).
- **Moving the cut-off, weighting the loss, or writing a custom asymmetric loss cost the same**: 346, 348 and 352, with standard errors of about 5.
- Weighting makes the outputs useless as probabilities (panel b).

**Lesson.** Train with log loss, check calibration, then move the cut-off. If the costs change, only the cut-off changes. A custom loss is worth the effort when the cost depends on the case, for example on the size of the loan.

*A real credit model also needs legal and fairness checks. An accurate model can still discriminate, and a missing income may stand for a protected group.*

## 2. Yield: interactions and honest validation

[`examples/yield_fertility.py`](../../examples/yield_fertility.py): 60 fields with 40 plots each. Yield rises with nitrogen to a plateau, and moisture changes both the slope and the plateau. Every field has a level of its own that no variable explains.

![Nitrogen response in dry and moist soil, and random against field-wise validation](../../figures/yield_response.svg)

| model | random CV | CV by field | new fields |
| --- | ---: | ---: | ---: |
| Linear regression | 0.80 | 0.82 | 0.83 |
| Quadratic with all interactions | 0.58 | 0.64 | **0.63** |
| Random forest | 0.51 | 0.64 | 0.65 |
| GBM (scikit-learn) | **0.42** | 0.66 | 0.66 |
| XGBoost | **0.42** | 0.66 | 0.65 |
| XGBoost, tuned by field | 0.52 | **0.63** | 0.65 |

*RMSE in t/ha.*

- XGBoost finds the plateau and the nitrogen × moisture interaction without being told. The quadratic invents a decline at high rates.
- **Random folds are misleading.** Rain and EC nearly identify a field, so the model learns the level of each field and is rewarded for it. In new fields that knowledge is worthless.
- On new fields the quadratic is slightly better than every boosted model. The response is smooth, and 60 fields are few.
- Rates between the tested ones are predicted in steps. For an economic optimum, a smooth response curve is the better tool.

**Lesson.** Keep fields together in the folds. Always compare with a simple agronomic model.

![SHAP values of nitrogen by moisture](../../figures/yield_shap.svg)

The SHAP values show the interaction: extra nitrogen above 100 kg/ha pays in moist soil (blue), hardly in dry soil (orange).

## 3. Clicks: speed and ranking

[`examples/click_ranking.py`](../../examples/click_ranking.py): click prediction with 20 variables on 10 000 to 1 000 000 rows, then ranking of 20 results in 1 500 searches.

![Training time, AUC, and ranking quality](../../figures/click.svg)

| 100 trees, 1 000 000 rows, 2 cores | seconds | AUC |
| --- | ---: | ---: |
| XGBoost, exact splits (one run) | 216 | 0.766 |
| XGBoost, histogram | 7.5 | 0.766 |
| LightGBM | 8.5 | 0.767 |
| LightGBM with GOSS | 9.8 | 0.766 |
| CatBoost | 15.7 | 0.769 |

*Mean of 3 runs. Seconds depend on the computer.*

- The histogram makes the difference, not the name of the library.
- GOSS did not pay here. It is meant for larger data, and it cost accuracy on small data.

A search engine does not need click probabilities but a good *order*. `lambdarank` optimises the order directly:

| trained for | NDCG at 5 |
| --- | ---: |
| click yes or no | 0.782 |
| the relevance grade | 0.796 |
| the order within a query (LambdaRank) | **0.821** |

**Lesson.** Choose the objective that matches the decision. For advertising auctions you need calibrated probabilities; for a result list you need a ranking.

## 4. Churn: categories with many levels

[`examples/churn_categories.py`](../../examples/churn_categories.py): 30 000 customers in 3 000 cities. Many cities have only a few customers.

![Training and test AUC of seven encodings](../../figures/churn.svg)

- **City as a number** (0.679) forces the tree to split cities by an arbitrary code.
- **One-hot encoding** (0.696) makes 3 000 nearly empty columns.
- **Target encoding on the same rows** (0.716) leaks. The training AUC of 0.849 is an illusion, and the log loss is the worst of all.
- **Target encoding out of fold** (0.726) repairs the leak.
- **LightGBM's native categories** (0.722) reach a training AUC of 0.917: a sign of overfitting that larger `cat_smooth` or `min_data_per_group` can reduce.
- **CatBoost** (0.751) is best here, with ordered statistics and combinations of categories.

**Lesson.** Never compute a target mean on the rows on which the model is trained.

Next: [Reading a model](07_interpretation.md)
