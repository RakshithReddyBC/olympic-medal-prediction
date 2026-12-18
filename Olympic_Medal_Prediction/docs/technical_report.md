# Technical Report — Olympic Medal Prediction

**Author:** Rakshith Reddy Bellibatlu Chandrashekarareddy

## Problem and data
The goal is to identify potentially medal-winning athlete-event records. The historical dataset spans 1896–2016 and contains 271,116 records with 15 columns. Gold, silver and bronze records are treated as positive outcomes; missing Medal values mean no medal. Removing 1,385 duplicate records yields 269,731 records, with 39,772 positives.

## Methodology
Four numerical features and five categorical features are preprocessed using a ColumnTransformer. The numerical features are imputed using training medians and standardized. Categorical features are imputed with the training mode and one-hot encoded with unknown categories ignored. Fit the preprocessor only on the training period to avoid information leakage. Logistic Regression, Decision Tree and Random Forest use balanced class weighting. The test period is 2010–2016; the majority baseline predicts no medal.

## Evaluation
The logistic regression confusion matrix is TN 23,027, FP 7,793, FN 1,809, TP 3,272. Accuracy measures correct predictions over all records; precision measures the fraction of predicted medal records that truly earned medals; recall measures the fraction of actual medal records detected; F1 balances precision and recall; ROC-AUC measures ranking discrimination across thresholds. Logistic Regression achieves 73.25% accuracy, 29.57% precision, 64.40% recall, 40.53% F1 and 75.50% ROC-AUC. A majority baseline has 85.85% accuracy but detects none of the medal records. Decision Tree has higher accuracy but lower recall, F1 and AUC than logistic regression. Random Forest falls between these approaches on recall, F1 and AUC.

## Conclusions and limitations
Logistic Regression is the preferred candidate when identifying potential medal winners is the primary objective. False positives remain substantial. The data are observational; coefficient magnitude is not causal importance. One athlete can appear multiple times and team medals contribute multiple entries. No holdout beyond 2016 or calibration assessment is shown. A separate validation period and later independent test, threshold tuning and group-level error analysis are useful extensions.

Results are extracted from the supplied executed notebook, not newly trained or independently reproduced. The original CSV was unavailable; refer to data/README.md for setup.
