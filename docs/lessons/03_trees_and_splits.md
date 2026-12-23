# 3. Trees and splits

**You will learn** how splits are found, why histograms are fast, what happens to missing values, and how the libraries grow their trees.

## Finding a split

![Best split, gain at every cut, and gain at histogram bins](../../figures/split_search.svg)

- **Exact search** sorts each variable and tries every cut. It is simple but slow, because all rows are visited for every variable at every level.
- **Histogram search** first puts each variable into bins, usually 255 or 256. It then adds up $`g`$ and $`h`$ per bin and tries only the borders between bins.

With the default number of bins, the loss of accuracy is usually negligible. In [Example 3](06_worked_examples.md#3-clicks-speed-and-ranking) the histogram was almost 30 times faster on a million rows, with the same AUC.

## Missing values

At each split the rows with a missing value are sent once to the left and once to the right, and the side with the larger gain is kept. The gap is thus treated as information. This helps when values are missing for a reason. It cannot repair a data set in which the reason will be different in future.

## How the trees grow

![Level-wise, leaf-wise and symmetric trees](../../figures/tree_growth.svg)

| policy | how | consequence | control |
| --- | --- | --- | --- |
| level by level | split all nodes of one depth, then go deeper | balanced | `max_depth` |
| best leaf first | always split the leaf with the largest gain | lower training loss for the same number of leaves; overfits small data | `num_leaves` |
| symmetric | one rule for a whole level | strong regularization, very fast prediction | `depth` |

XGBoost can also grow leaf by leaf (`grow_policy="lossguide"`), and CatBoost offers the other two policies.

## Three consequences of using trees

1. **Scaling is irrelevant.** Only the order of the values matters, so logs and standardization change nothing in the inputs.
2. **Interactions come free, up to the depth.** A tree of depth $`d`$ can combine at most $`d`$ variables. With depth 1 the model is a sum of one-variable curves.
3. **No extrapolation.** Beyond the last split the prediction is constant.

## Try it

1. Which depth is needed at least to represent the product of two variables?
2. A variable is replaced by its square root. All values are positive. Does the model change?

<details><summary>Answers</summary>

1. Depth 2.
2. No split changes, because the order is the same. The thresholds are only placed at other values, so predictions between two observed values can differ slightly.

</details>

Next: [Tuning](04_tuning.md)
