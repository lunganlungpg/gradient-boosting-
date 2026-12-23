# 5. XGBoost, LightGBM and CatBoost

**You will learn** what is really different, and how to choose.

| | XGBoost | LightGBM | CatBoost |
| --- | --- | --- | --- |
| published | 2016 | 2017 | 2018 |
| original contribution | second-order objective with penalties, sparsity-aware splits | histograms with leaf-wise growth, GOSS, feature bundling | ordered boosting, ordered target statistics |
| default trees | level by level | best leaf first | symmetric |
| missing values | learned direction | learned direction | treated as smallest (default) |
| categories | supported (`enable_categorical`) | supported | supported, main strength |
| watch out for | many settings | overfits small data with many leaves | slower training in our runs |

**GOSS** keeps all rows with large gradients and a sample of the others. **Feature bundling** merges sparse columns that are rarely non-zero together. **Ordered target statistics** encode a category using only rows that come earlier in a random order, so that a row never sees its own target.

## Common claims, checked

| claim | verdict |
| --- | --- |
| "LightGBM is orders of magnitude faster" | Against *exact* split search, yes: about 25 times in our run on a million rows; the paper reports up to more than 20 times. Against XGBoost with histograms, now its default, no: 8.5 s and 7.5 s, a difference within the variation between runs. |
| "XGBoost handles missing values, so it predicts better than with imputation" | Not automatically. In Example 1 median imputation did equally well (AUC 0.808 both), because a tree can isolate the imputed value. It is more convenient, though. |
| "XGBoost resists overfitting" | Only if it is regularized. Without penalty, with depth 10 and 1000 trees, it did worse than logistic regression. |
| "Boosting always wins on tables" | No. In Example 2 a quadratic regression predicted new fields slightly better. |
| "CatBoost needs no encoding" | True, and it was the best of seven ways in Example 4. |

These runs use simulated data, one computer and fixed settings. They show what *can* happen, not a ranking for all data.

## Choosing

```mermaid
flowchart TD
  A{Many-level<br>categories?} -->|Yes| C[CatBoost]
  A -->|No| B{Millions of rows?}
  B -->|Yes| L[LightGBM or<br>XGBoost hist]
  B -->|No| S{Fewer than about<br>1000 rows?}
  S -->|Yes| R[Regression first,<br>then small boosted trees]
  S -->|No| X[Any of the three,<br>with early stopping]
```

If time allows, try two of them. Careful validation usually matters more than the choice of library.

Next: [Four worked examples](06_worked_examples.md)
