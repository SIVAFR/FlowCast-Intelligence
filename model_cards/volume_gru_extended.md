# Model card: GRU sequence model (volume, 30 min ahead)
**Model:** GRU (Keras), from `src/analysis/gru_extended_search_01.py`, saved in `outputs/gru_extended_search_01`
**Task:** regression, same target and test windows as the classical model
## Setup
- Sequence length and hidden size chosen on validation only; EarlyStopping
  (patience 6, restore best) and ReduceLROnPlateau (0.5, patience 3).
- Seeds 42, 43, 44.
## Data / split
- Train: 2025-01-01 00:00:00 to 2025-04-16 15:30:00 (120,659 rows)
- Validation: 2025-04-16 16:30:00 to 2025-05-09 07:00:00 (25,787 rows)
- Test: 2025-05-09 08:00:00 to 2025-05-31 23:00:00 (25,798 rows)
- Split is chronological; no random split, no k-fold. Preprocessing fitted on train only.
## Result (one-shot test, 19,147 sequences)
- Headline single model (seed 42): RMSE 55.456 vs classical 56.829: BEATS classical (PRD criterion MET)
- 3-seed average (supplementary): 54.896
## Disclosure
The test split was used earlier for other sequence experiments (LSTM 58.438,
baseline GRU 59.699, tuned GRU 56.916, frozen ensemble 55.395). The extended GRU
was selected on validation only and tested once (guard file blocks reruns).
## Limitations
Margin over the classical model is small (about 1.4 RMSE for the single model).
