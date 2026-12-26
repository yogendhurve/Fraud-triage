# FraudTriage: Capacity-Aware Payment Fraud Detection

**Problem.** Fraud teams cannot investigate every payment, and simply checking
the largest ones misses most fraud. FraudTriage ranks payments by risk, using
each payer's past behaviour, so limited review time goes where it matters most.

**Data.** IEEE-CIS Fraud Detection (Kaggle): anonymised e-commerce card payments from Vesta.
The motivation is UPI fraud, but this is **not UPI data**. The CSV files are not included here.

**Approach.** 26 explainable features using only past transactions, a time-based 70/15/15 split,
and three rankers compared: biggest amount first, logistic regression, XGBoost.

## Results (test period)
<!-- Paste the numbers printed by train.py. Do not fill these from memory. -->

| Method | Precision @0.5% | Recall @0.5% | Fraud amount caught |
|---|---|---|---|
| Biggest amount first | 3.2% | 0.5% | 5.8% |
| Logistic regression | 23.8% | 3.4% | 3.1% |
| XGBoost | 44.8% | 6.4% | 11.7% |

## Run
    pip install -r requirements.txt
    python train.py data        # data/ holds train_transaction.csv and train_identity.csv
    streamlit run app.py

## Limitations
- No user ID in the data: card details plus billing area approximate one payer.
- Hour and day are relative, because the dataset gives time offsets, not real dates.
- Reviews are ranked per day in hindsight; a live system would use a fixed cut-off.
- The demo takes payer history from a form; there is no live history store.

## Credit
The review-budget and time-split ideas follow
[parthtiwari-dev/upi-fraud-engine](https://github.com/parthtiwari-dev/upi-fraud-engine) (MIT).
