"""Generate FlowCast model cards (markdown) into model_cards/.

Safe: only READS data/model_ready/30min/*.csv and WRITES model_cards/*.md.
Run from the project root:  python make_model_cards.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
D = ROOT / "data" / "model_ready" / "30min"
OUT = ROOT / "model_cards"
OUT.mkdir(exist_ok=True)


def window(name):
    try:
        df = pd.read_csv(D / f"{name}.csv", usecols=["timestamp"])
        t = pd.to_datetime(df["timestamp"])
        return f"{t.min()} to {t.max()} ({len(df):,} rows)"
    except Exception as e:  # keep going, flag it
        return f"<could not read {name}.csv: {e}>"


W = {k: window(k) for k in ("train", "validation", "test")}
SPLIT = (f"- Train: {W['train']}\n- Validation: {W['validation']}\n"
         f"- Test: {W['test']}\n- Split is chronological; no random split, "
         "no k-fold. Preprocessing fitted on train only.")

CARDS = {
"volume_advanced_model": f"""# Model card: Traffic volume (30 min ahead)
**Model:** best classical model, `outputs/advanced_models/models/best_traffic_volume_30min.joblib`
**Task:** regression, target `target_traffic_volume_30min`
## Data / split
{SPLIT}
## Result (held-out test)
- MAPE 9.20% (PRD target <= 12%): MET
- RMSE 56.829 (benchmark for the sequence-vs-classical comparison)
## Intended use
Short-term (30 min) volume forecast per road segment for decision support.
## Limitations
- Trained on Jan-May 2025 data of one corridor (25 segments); not tested on other
  seasons or corridors.
- Accuracy drops at sharp, unusual events not seen in training.
""",
"volume_gru_extended": f"""# Model card: GRU sequence model (volume, 30 min ahead)
**Model:** GRU (Keras), from `src/analysis/gru_extended_search_01.py`, saved in `outputs/gru_extended_search_01`
**Task:** regression, same target and test windows as the classical model
## Setup
- Sequence length and hidden size chosen on validation only; EarlyStopping
  (patience 6, restore best) and ReduceLROnPlateau (0.5, patience 3).
- Seeds 42, 43, 44.
## Data / split
{SPLIT}
## Result (one-shot test, 19,147 sequences)
- Headline single model (seed 42): RMSE 55.456 vs classical 56.829: BEATS classical (PRD criterion MET)
- 3-seed average (supplementary): 54.896
## Disclosure
The test split was used earlier for other sequence experiments (LSTM 58.438,
baseline GRU 59.699, tuned GRU 56.916, frozen ensemble 55.395). The extended GRU
was selected on validation only and tested once (guard file blocks reruns).
## Limitations
Margin over the classical model is small (about 1.4 RMSE for the single model).
""",
"congestion_catboost_corridor": f"""# Model card: Congestion level (30 min ahead)
**Model:** CatBoost multiclass + corridor features; `src/analysis/congestion_corridor_final_test_01.py`
**Task:** 4-class classification (Free-flow, Moderate, Heavy, Severe)
## Setup
- depth 7, lr 0.03, up to 1800 iterations, l2 5, SqrtBalanced class weights,
  Bayesian bootstrap, early stopping 150 (validation).
- Corridor features: mean of OTHER roads' volume/capacity and speed at the same
  timestamp, 30-min lag, own minus corridor.
## Data / split
{SPLIT}
## Result (one-shot test, 2-seed mean)
- Macro-F1 0.774 (PRD target >= 0.80): NOT MET
- Validation per-class F1 (benchmark model): Free-flow 0.957, Moderate 0.820,
  Heavy 0.640, Severe 0.636. Heavy and Severe are the bottleneck.
## Tried without reliable gain
Class specialists, hierarchical models, probability/threshold tuning, history
features, second corridor round, seed averaging.
## Limitations
Heavy/Severe are confused with neighbouring classes; not reliable for those alerts.
""",
"accident_risk_xgboost": f"""# Model card: Accident risk (next 30 min)
**Model:** XGBoost, `outputs/accident_risk_final/accident_risk_30min_xgboost.joblib` (frozen)
**Task:** binary; label = at least one accident on the same road in the next 30-min window
## Setup
n_estimators 400, max_depth 3, learning_rate 0.03, subsample 0.8,
colsample_bytree 0.8, min_child_weight 5.
## Data / split
{SPLIT}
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
""",
}

for name, text in CARDS.items():
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print("wrote", OUT / f"{name}.md")
print("\nIf any <could not read ...> appears, tell me; otherwise done.")
