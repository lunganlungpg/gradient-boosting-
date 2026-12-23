# 4. Tuning

**You will learn** which settings matter, in which order to set them, and how to validate honestly.

## Three settings do most of the work

![Learning rate, depth and early stopping](../../figures/tuning.svg)

- **Learning rate and number of trees** belong together. A small rate needs more trees. A rate of 1 overfits quickly.
- **Depth** decides which interactions are possible. In panel (b) the truth contains a product of two variables. Depth 1 cannot represent it, depth 8 memorises noise.
- **Early stopping** ends training when the validation error has not improved for some rounds.

## A recipe

1. Set the learning rate to 0.05 or 0.1 and use early stopping with 50 rounds.
2. Try depth 3, 4, 6 and 8 (LightGBM: 7, 15, 31 and 63 leaves).
3. Try a larger `min_child_weight` or `min_data_in_leaf`, above all with noisy data.
4. Use `subsample` and `colsample` between 0.6 and 0.9.
5. Try larger `lambda` values: 1, 5, 20.
6. At the end, halve the learning rate and let early stopping find the number of trees.

## The same idea under different names

| meaning | XGBoost | LightGBM | CatBoost | scikit-learn `HistGradientBoosting` |
| --- | --- | --- | --- | --- |
| learning rate | `learning_rate` | `learning_rate` | `learning_rate` | `learning_rate` |
| number of trees | `n_estimators` | `n_estimators` | `iterations` | `max_iter` |
| tree size | `max_depth` | `num_leaves` | `depth` | `max_leaf_nodes` |
| smallest leaf | `min_child_weight` | `min_child_samples` | `min_data_in_leaf` | `min_samples_leaf` |
| L2 penalty | `reg_lambda` | `reg_lambda` | `l2_leaf_reg` | `l2_regularization` |
| L1 penalty | `reg_alpha` | `reg_alpha` | – | – |
| share of rows | `subsample` | `subsample` with `subsample_freq` | `subsample` | – |
| share of columns | `colsample_bytree` | `colsample_bytree` | `rsm` | `max_features` |

`min_child_weight` is a sum of second derivatives. It equals a number of rows only for squared error.

## Validate as you will predict

The folds must imitate the real use.

| the model will predict | split by |
| --- | --- |
| new rows from the same groups | random rows |
| new fields, patients, customers | whole groups (`GroupKFold`) |
| the future | time (`TimeSeriesSplit`) |
| new places on a map | spatial blocks |

In [Example 2](06_worked_examples.md#2-yield-interactions-and-honest-validation) random folds gave XGBoost an error of 0.42 t/ha. On new fields it was 0.65 t/ha.

Three sets are needed in total. The validation set chooses the number of trees and the settings, so its error is slightly optimistic. The **test set** is used once, at the very end.

## Try it

1. A colleague tunes 200 settings and reports the best validation error as the expected error. What is wrong?
2. Why should a weighted loss be stopped early on a weighted validation score?

<details><summary>Answers</summary>

1. The best of 200 is partly luck. A test set that played no part in the choice is needed.
2. Otherwise training is judged by a different goal from the one it pursues. When these examples were written, exactly this mistake stopped the weighted model too early and raised its cost from 348 to 402 per 1000 applicants.

</details>

Next: [XGBoost, LightGBM, CatBoost](05_the_libraries.md)
