# Freight Rate Prediction

Predicts freight rates for November and December 2025 from January to October 2025 loads.

**Result:** 1.74% MAPE on two-month-ahead validation, against 4.51% for a median rate-per-mile baseline. Both exclude the 1.4% of loads with corrupted rates. See `report.docx` for the reasoning.

## Run it

Requires Python 3.12 or newer. The commands below run from the repository root.

```bash
python -m pip install -r requirements.txt
python src/validate.py      # model comparison, time-based folds
python src/ablations.py     # quote_signal and quarter-end checks
python src/predict.py       # writes both prediction files
python src/figures.py       # report figures
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python src/build_report.py  # report.docx, with the chart from score.py
```

`score.py` is the scorer supplied with the assessment.

## Files

| Path | Purpose |
|---|---|
| `src/freight.py` | Cleaning, features and models |
| `src/validate.py` | Forward folds with simulated unseen cities |
| `src/ablations.py` | Checks quoted in the report |
| `src/predict.py` | Final training and predictions |
| `src/figures.py`, `src/build_report.py` | Figures and report |
| `validation_predictions.csv` | Final predictions for 12,000 loads |
| `data/december_chart_inputs.csv` | December inputs with `predicted_rate` filled |

## Approach

1. Remove corrupted rates from training. Fix negative weights and fill missing values.
2. Exclude `quote_signal`, whose relationship with price flips between months and is absent in the prediction period.
3. Fit a ridge model on log rate using distance, weight, equipment, location, market index, trend and a quarter-end climb.
4. Correct its residuals with a small LightGBM that sees load attributes only, never dates.
