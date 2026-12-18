# Olympic Medal Prediction

**Author:** Rakshith Reddy Bellibatlu Chandrashekarareddy

## Objective
Predict whether an athlete-event record earns any Olympic medal using historical demographic, event and country features. This is a binary classification task, not a forecast of official country medal totals.

## Method
- Data: 271,116 rows, 15 raw columns; 1,385 duplicates removed.
- Target: Medal_Won = 1 if Medal is present, else 0.
- Features: Sex, Age, Height, Weight, NOC, Year, Season, Sport, Event. Medal and Medal_Status are excluded.
- Chronological split: 1896–2008 training (233,830), 2010–2016 testing (35,901).
- Train-only preprocessing: median imputation and scaling for numerical features; most-frequent imputation and one-hot encoding for categories.
- Models: balanced Logistic Regression, Decision Tree (depth 15), Random Forest (100 trees, depth 15), seed 42; compare with majority-class baseline.

## Reported results from the notebook

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 73.25% | 29.57% | 64.40% | 40.53% | 75.50% |
| Decision Tree | 79.95% | 30.14% | 31.61% | 30.86% | 67.72% |
| Random Forest | 74.28% | 27.01% | 48.00% | 34.57% | 71.34% |
| Majority baseline | 85.85% | — | 0.00% | — | — |

Logistic Regression is the notebook's preferred model because it captures more medal-winning records and has the best F1 and ROC-AUC despite lower overall accuracy. A random or majority-class comparison cannot establish future generalization. These are stored results, not a new independent run.

## Reproduce
1. Download the matching data as described in [data/README.md](data/README.md).
2. In the project root, run:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python -m unittest discover -s tests -v
```
On Windows, activate with `.venv\Scripts\activate`. Alternatively open the notebook in Jupyter or VS Code. Full training requires the original CSV and can take time. Dependencies are compatible version ranges, not the original environment's exact lockfile.

## Files
- `Olympic_Medal_Prediction.ipynb`: original executed cells and outputs, with a portable input path and author heading.
- `train.py`: script derived from the notebook, writes fresh run outputs to reproduced_results/.
- `results/`: original extracted figures, metrics and text outputs.
- `docs/technical_report.md`: project methodology, conclusions, limitations.
- `tests/`: checks consistency of reported results and source syntax; not a full model retraining test.

## Limitations
Class imbalance is substantial; accuracy alone is misleading. Multiple records may refer to the same athlete; a chronological split limits temporal leakage but does not enforce athlete-level independence. Medal entries are not unique medals, especially in team events. Class weighting may affect probability calibration. This model is historical and does not establish causal effects or validated future forecasts.
