# Predictive Modelling for Credit Card Default

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anujag12/Predictive-Modelling-for-Credit-Card-Default-/blob/main/Predictive_Modelling_for_Credit_Card_Default.ipynb)

**Question:** which clients will miss their credit card payment next month?

I cleaned a raw table of 34,788 client records, trained six classifiers, tuned the Random Forest, and compared them on a stratified 20% test set.

## Data

- 34,788 rows, 30 columns: demographics, credit limit, six months of bill amounts and repayment status (April to September 2005).
- Target: `default.payment.next.month` (1 = default). 19.1% of rows are defaults.
- Cleaning: removed 4,788 duplicate rows (30,000 left), dropped `ID`, a leaking column (`risk_leak`) and a redundant log column, filled missing values with the median (mode for text), one-hot encoded `CITY`, capped three skewed columns at the 5th and 95th percentiles.
- Result: 74 features. Split 24,000 train / 6,000 test, stratified (22.1% defaults in train). Scaling is fitted on the training set only.

## Results (6,000 test clients)

| Model | Accuracy | Precision | Recall | AUC-ROC |
|---|---|---|---|---|
| **Gradient Boosting** | **0.818** | 0.658 | 0.364 | **0.777** |
| Random Forest | 0.815 | 0.652 | 0.345 | 0.763 |
| Logistic Regression | 0.767 | 0.476 | 0.546 | 0.731 |
| SVM (linear, calibrated) | 0.798 | 0.592 | 0.273 | 0.730 |
| Decision Tree | 0.708 | 0.396 | 0.608 | 0.698 |
| K-Nearest Neighbors | 0.792 | 0.554 | 0.314 | 0.668 |

Precision and recall are for the default class. Class weights were balanced where the model supports it.

Random Forest tuning (randomized search, 3-fold CV, AUC): best settings were 200 trees, max depth 10, min split 2. Test AUC went from 0.763 to 0.772, still just below the untuned Gradient Boosting.

## What I take from it

- Gradient Boosting has the best AUC and accuracy. Tree ensembles beat the linear model on ranking clients.
- Accuracy hides the real problem: the best model finds only 36% of the clients who default. Logistic Regression and the Decision Tree find more (55% and 61%) but raise more false alarms. In credit risk a missed defaulter is usually the costlier mistake, so the decision threshold should be set by cost, not left at 0.5.
- The F1 values printed in the notebook (0.727 to 0.797) are weighted over both classes, so they look higher than the F1 of the default class alone. I use AUC, precision and recall here instead.

## Limits

- Median filling and percentile capping were computed on the full table before the train/test split, so a small amount of test information reaches the training step. A pipeline fitted on the training set only would be cleaner.
- Single split, no repeated runs, so the gaps between close models (for example Gradient Boosting and Random Forest) are not tested for significance.
- Default threshold of 0.5 only. No cost-based threshold.
- Data is from 2005 and one market. Do not use the model for real lending decisions.

## Run it

1. Click the Colab badge.
2. Upload `Credit_Card.csv` (semicolon-separated) to `/content/` in the Colab file panel.
3. Run all cells.

## What drives a default (SHAP)

SHAP on the tuned Random Forest, 300 random test clients. Ranked by average impact:

1. `PAY_0` (repayment status in the latest month) is the strongest predictor. A client who is already late (high value) is pushed strongly towards default.
2. `RISK_RATING`
3. `PAY_2`, then `PAY_3`: earlier repayment status, same direction.
4. `LIMIT_BAL`: a higher credit limit pushes towards no default.
5. Later payment amounts (`PAY_AMT1` to `PAY_AMT6`): larger payments push towards no default.

Recent payment behaviour matters far more than who the client is or how large the bill is. `BILL_AMT_SUM` is the weakest of the 15 features shown.

SHAP shows what the model uses, not what causes a default.

## Tools

Python, pandas, NumPy, scikit-learn, SHAP, Matplotlib, Seaborn.
