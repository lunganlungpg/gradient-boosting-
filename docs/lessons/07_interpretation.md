# 7. Reading a model

**You will learn** what the usual explanations show, and what they do not show.

| tool | question it answers | weakness |
| --- | --- | --- |
| gain importance | How much did splits on this variable lower the training loss? | favours variables with many values; uses training data |
| permutation importance | How much worse is the model if this column is shuffled? | misleading for correlated variables |
| partial dependence | What is the average prediction as one variable changes? | hides interactions; averages over impossible cases |
| SHAP values | How is one prediction divided among the variables? | describes the model, not the world |

SHAP values add up: the base value plus all contributions equals the prediction. For trees they can be computed exactly and quickly (Lundberg et al., 2020).

```python
import xgboost as xgb
contributions = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
# one column per variable, the last column is the base value
```

## Importance is not cause

A boosted model uses whatever predicts well. If rich farmers use more fertilizer *and* have better soil, the model credits the fertilizer with part of the soil's effect. To learn what happens *if you change* a variable, you need an experiment or a causal analysis.

## Building in knowledge

If theory says the response can only rise, tell the model:

```python
xgb.XGBRegressor(monotone_constraints={"N": 1})
```

LightGBM and CatBoost have `monotone_constraints` as well. The constraint reduces variance and makes the curves easier to defend.

Next: [Pitfalls and checklist](08_pitfalls.md)
