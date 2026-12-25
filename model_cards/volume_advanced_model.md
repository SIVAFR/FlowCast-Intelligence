# Model card: Traffic volume (30 min ahead)
**Model:** best classical model, `outputs/advanced_models/models/best_traffic_volume_30min.joblib`
**Task:** regression, target `target_traffic_volume_30min`
## Data / split
- Train: 2025-01-01 00:00:00 to 2025-04-16 15:30:00 (120,659 rows)
- Validation: 2025-04-16 16:30:00 to 2025-05-09 07:00:00 (25,787 rows)
- Test: 2025-05-09 08:00:00 to 2025-05-31 23:00:00 (25,798 rows)
- Split is chronological; no random split, no k-fold. Preprocessing fitted on train only.
## Result (held-out test)
- MAPE 9.20% (PRD target <= 12%): MET
- RMSE 56.829 (benchmark for the sequence-vs-classical comparison)
## Intended use
Short-term (30 min) volume forecast per road segment for decision support.
## Limitations
- Trained on Jan-May 2025 data of one corridor (25 segments); not tested on other
  seasons or corridors.
- Accuracy drops at sharp, unusual events not seen in training.
