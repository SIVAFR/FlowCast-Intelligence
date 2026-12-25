# Model card: Congestion level (30 min ahead)
**Model:** CatBoost multiclass + corridor features; `src/analysis/congestion_corridor_final_test_01.py`
**Task:** 4-class classification (Free-flow, Moderate, Heavy, Severe)
## Setup
- depth 7, lr 0.03, up to 1800 iterations, l2 5, SqrtBalanced class weights,
  Bayesian bootstrap, early stopping 150 (validation).
- Corridor features: mean of OTHER roads' volume/capacity and speed at the same
  timestamp, 30-min lag, own minus corridor.
## Data / split
- Train: 2025-01-01 00:00:00 to 2025-04-16 15:30:00 (120,659 rows)
- Validation: 2025-04-16 16:30:00 to 2025-05-09 07:00:00 (25,787 rows)
- Test: 2025-05-09 08:00:00 to 2025-05-31 23:00:00 (25,798 rows)
- Split is chronological; no random split, no k-fold. Preprocessing fitted on train only.
## Result (one-shot test, 2-seed mean)
- Macro-F1 0.774 (PRD target >= 0.80): NOT MET
- Validation per-class F1 (benchmark model): Free-flow 0.957, Moderate 0.820,
  Heavy 0.640, Severe 0.636. Heavy and Severe are the bottleneck.
## Tried without reliable gain
Class specialists, hierarchical models, probability/threshold tuning, history
features, second corridor round, seed averaging.
## Limitations
Heavy/Severe are confused with neighbouring classes; not reliable for those alerts.
