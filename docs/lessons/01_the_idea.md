# 1. The idea

**You will learn** what boosting does, with numbers small enough to check by hand.

## Many small corrections

A single small decision tree is a weak model. Boosting adds many of them, one after another:

1. Start with a constant, such as the mean.
2. Compute the errors (residuals) of the current model.
3. Fit a small tree to the errors.
4. Add a fraction of that tree to the model.
5. Go back to step 2.

![Model and residuals after 0, 1, 5 and 40 trees](../../figures/stages.svg)

*Top: the model. Bottom: what is still wrong, and the next tree. After 40 trees the model has started to follow single noisy points.*

## By hand

Four plots received 0, 50, 100 and 150 kg N/ha and yielded 2, 4, 5 and 5 t/ha. We use trees with one split and a learning rate of 0.5.

| N | yield | start | residual | tree 1 | model 1 | residual | tree 2 | model 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 4 | −2 | −2 | 3.00 | −1.00 | −0.67 | 2.67 |
| 50 | 4 | 4 | 0 | 0.67 | 4.33 | −0.33 | −0.67 | 4.00 |
| 100 | 5 | 4 | 1 | 0.67 | 4.33 | 0.67 | 0.67 | 4.67 |
| 150 | 5 | 4 | 1 | 0.67 | 4.33 | 0.67 | 0.67 | 4.67 |

- The start is the mean, 4.
- The best split of the residuals separates N = 0 from the rest. Its two leaves predict the mean residuals, −2 and 2/3.
- Half of the tree is added: 4 + 0.5 × (−2) = 3.
- The next tree is fitted to the new residuals. This time the best split lies between 50 and 100.

The sum of squared errors falls from 6 to 2 and then to 0.67. In code:

```python
import numpy as np
from boostlab import GradientBoosting

X, y = np.array([[0.], [50], [100], [150]]), np.array([2., 4, 5, 5])
model = GradientBoosting(n_trees=2, learning_rate=0.5, max_depth=1, lam=0).fit(X, y)
for F in model.staged_predict(X):
    print(F.round(2), "SSE", ((y - F) ** 2).sum().round(2))
```

## Boosting and random forests

| | random forest | gradient boosting |
| --- | --- | --- |
| trees are built | independently, in parallel | one after another |
| each tree sees | a random sample of the data | the errors of the trees before it |
| trees are | deep | shallow |
| the sum mainly reduces | variance | bias |
| more trees | do no harm | overfit in the end |
| tuning | little | matters |

## Try it

1. Work out the third tree of the example. Where does it split?
2. On the [interactive page](https://lunganlungpg.github.io/gradient-boosting-/#step), set the learning rate to 1 and the depth to 6. What happens to the two error curves?

<details><summary>Answers</summary>

1. Residuals after model 2 are −0.67, 0, 0.33, 0.33. The best split is again between 0 and 50, with leaves −0.67 and 0.22.
2. The training error drops to almost zero while the error on new data stops falling and rises.

</details>

Next: [The mathematics](02_the_mathematics.md)
