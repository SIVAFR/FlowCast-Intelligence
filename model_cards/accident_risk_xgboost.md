# Model card: Accident risk (next 30 min)
**Model:** XGBoost, `outputs/accident_risk_final/accident_risk_30min_xgboost.joblib` (frozen)
**Task:** binary; label = at least one accident on the same road in the next 30-min window
## Setup
n_estimators 400, max_depth 3, learning_rate 0.03, subsample 0.8,
colsample_bytree 0.8, min_child_weight 5.
## Data / split
- Train: 2025-01-01 00:00:00 to 2025-04-16 15:30:00 (120,659 rows)
- Validation: 2025-04-16 16:30:00 to 2025-05-09 07:00:00 (25,787 rows)
- Test: 2025-05-09 08:00:00 to 2025-05-31 23:00:00 (25,798 rows)
- Split is chronological; no random split, no k-fold. Preprocessing fitted on train only.
- Positives: train 1,128 / 120,659; validation 232 / 25,787; test 249 / 25,798 (under 1%).
## Result (one-shot test)
- ROC-AUC 0.602 (PRD target >= 0.75): NOT MET
- PR-AUC 0.019 (base rate about 0.01); validation ROC-AUC 0.576
## Tried without reliable gain
Other model families, road id, history, interactions, class weights, alternative
target, hyperparameter search, corridor features, SVMs, class-weight/over/under-sampling.
## Limitations
Ranks risk only slightly better than chance. Recall/accuracy can be pushed toward
70% only by flagging a large share of windows (low precision). Not suitable for
operational alerts.
