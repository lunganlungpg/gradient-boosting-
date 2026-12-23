# 8. Pitfalls and checklist

## When not to use boosting

- **Few rows.** Below roughly a few hundred rows, start with a regression or a mixed model.
- **Extrapolation.** Trees are constant outside the data.
- **Smooth optimum wanted.** Step functions are poor for finding an optimum dose.
- **Inference wanted.** Boosting gives no standard errors for treatment effects. For designed experiments use ANOVA or mixed models.
- **Images, sound and text.** Neural networks are usually better there.

## Frequent mistakes

| mistake | sign | remedy |
| --- | --- | --- |
| random folds with grouped data | validation much better than practice | `GroupKFold`, spatial or time blocks |
| a variable known only after the event | almost perfect AUC | ask for each variable: was it known at that time? |
| target encoding on training rows | training AUC far above test | out-of-fold or ordered encoding |
| tuning on the test set | results do not repeat | separate validation set |
| early stopping on another metric than the goal | stops too early or too late | same weights and metric in both |
| accuracy with rare events | 95 % "correct" by predicting "no" | log loss, precision–recall, cost |
| probabilities after class weighting | predicted 60 %, observed 15 % | move the cut-off, or recalibrate |

## Checklist

- [ ] The folds imitate the real use of the model.
- [ ] A simple baseline is reported.
- [ ] The number of trees comes from early stopping.
- [ ] The test set was used once.
- [ ] Calibration was checked if probabilities are used.
- [ ] The cut-off follows from the costs.
- [ ] No variable knows the future or the target.
- [ ] Results are shown with their variation over folds or repeats.
- [ ] Versions and seeds are recorded.

## References

- Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of KDD 2016*, 785–794.
- Burges, C. J. C. (2010). From RankNet to LambdaRank to LambdaMART: an overview. Microsoft Research Technical Report MSR-TR-2010-82.
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Friedman, J. H. (2002). Stochastic gradient boosting. *Computational Statistics & Data Analysis*, 38(4), 367–378.
- Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd edition. Springer. Chapter 10.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.-Y. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
- Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V. and Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. *Advances in Neural Information Processing Systems*, 31, 6638–6648.

Back to the [start](../../README.md)
