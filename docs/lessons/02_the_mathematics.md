# 2. The mathematics

**You will learn** where the word *gradient* comes from, and the two formulas on which XGBoost, LightGBM and CatBoost rest.

## Gradient descent on predictions

We want predictions $`F(x_i)`$ that make a loss $`\sum_i L(y_i, F(x_i))`$ small. Ordinary gradient descent changes *parameters*. Boosting changes the *predictions*: for every row, the negative gradient

```math
-g_i = -\frac{\partial L(y_i, F)}{\partial F}\Big|_{F = F_{m-1}(x_i)}
```

says in which direction the prediction should move. These directions are known only for the training rows. A tree is fitted to them so that the step can be applied to new rows as well:

```math
F_m(x) = F_{m-1}(x) + \eta\, f_m(x) .
```

$`\eta`$ is the learning rate. For squared error $`L = \tfrac12 (y - F)^2`$, the negative gradient is the residual $`y - F`$, which gives lesson 1.

## Losses

| task | loss $`L(y, F)`$ | $`g`$ | $`h`$ |
| --- | --- | --- | --- |
| regression | $`\tfrac12 (y-F)^2`$ | $`F - y`$ | 1 |
| classification, $`F`$ = log-odds | $`\log(1 + e^F) - yF`$ | $`p - y`$ | $`p(1-p)`$ |
| costly positives | $`w_y \{\log(1 + e^F) - yF\}`$ | $`w_y (p - y)`$ | $`w_y\, p(1-p)`$ |
| quantile $`q`$ | $`\max\{q(y-F),\ (q-1)(y-F)\}`$ | $`-q`$ if $`y > F`$, else $`1-q`$ | set to 1 |

Here $`p = 1/(1+e^{-F})`$ and $`h`$ is the second derivative. To use a new loss, only $`g`$ and $`h`$ have to be written (and a leaf value where $`h`$ is zero): see [`losses.py`](../../src/boostlab/losses.py).

## The best leaf value

Friedman (2001) used the gradient. XGBoost (Chen and Guestrin, 2016) also uses the second derivative and adds a penalty $`\Omega = \gamma T + \tfrac{\lambda}{2}\sum_j w_j^2`$ for a tree with $`T`$ leaves and leaf values $`w_j`$. To second order, the loss of one leaf is

```math
G w + \tfrac12 (H + \lambda) w^2, \qquad G = \sum_{i \in \text{leaf}} g_i, \quad H = \sum_{i \in \text{leaf}} h_i ,
```

a parabola with its minimum at

```math
w^* = -\frac{G}{H + \lambda}, \qquad \text{where the loss is } -\frac12 \frac{G^2}{H + \lambda} .
```

For squared error and $`\lambda = 0`$ this is the mean residual. A larger $`\lambda`$ pulls the leaf towards zero, most strongly in small leaves, where $`H`$ is small. An L1 penalty $`\alpha`$ replaces $`G`$ by $`\mathrm{sign}(G)\max(|G| - \alpha, 0)`$.

## The gain of a split

Splitting a leaf into left and right changes the loss by

```math
\text{gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma .
```

The tree takes the split with the largest gain.

> **A detail that surprises people.** The XGBoost software leaves out the factor ½, so its `gamma` acts like twice the $`\gamma`$ above. It also grows the tree first and prunes weak splits afterwards from the bottom, so a weak split survives if a strong one follows below it.

## The whole algorithm

```text
F <- best constant
repeat M times
    g, h <- derivatives of the loss at F
    grow a tree: at each node take the split with the largest gain
    prune splits whose gain is below gamma
    leaf values <- -G / (H + lambda)
    F <- F + eta * tree
```

[`tree.py`](../../src/boostlab/tree.py) and [`boosting.py`](../../src/boostlab/boosting.py) are this pseudocode in about 200 lines. The tests check that predictions agree with XGBoost to three decimals.

## Predicting intervals

With the quantile loss, two models give the lower and upper end of a prediction interval.

Its gradient is $`-q`$ or $`1-q`$ whether an error is 1 or 1000, so it shows where to split but not how far to step. With $`-G/(H+\lambda)`$ as leaf value, a model for yields in kg/ha would move by less than one kilogram per tree. The leaves therefore take the $`q`$-quantile of their residuals. XGBoost, LightGBM and scikit-learn do the same.

![A 10 to 90 percent band that widens where the data scatter more](../../figures/prediction_interval.svg)

Such bands need a check on held-out data. Their coverage is not guaranteed.

## Try it

1. Show that for the logistic loss with $`\lambda = 0`$ the leaf value is $`\sum(y-p)/\sum p(1-p)`$.
2. A leaf holds 2 rows with residuals 3 and 5. Find its value for $`\lambda = 0`$ and $`\lambda = 2`$.

<details><summary>Answers</summary>

1. Insert $`g = p - y`$ and $`h = p(1-p)`$ into $`-G/H`$.
2. G = −8 and H = 2, so the values are 4 and 2.

</details>

Next: [Trees and splits](03_trees_and_splits.md)
