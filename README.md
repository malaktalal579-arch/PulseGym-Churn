# PulseGym — Membership Churn Prediction

## Goal
Predict which of the 330 memberships ending from 1 Oct–30 Nov 2026 will not renew within 30 days. Predictions use only information available by the 30 Sep 2026 cutoff.

## How to run
Python 3.11+ recommended. From this folder:
```bash
pip install -r requirements.txt
python run.py
```
The pipeline writes predictions, validation and cleaning reports, explanations, and 9 charts to `outputs/`.

## Data cleaning
- Parsed mixed date formats explicitly; slash dates are day-first to avoid shifting check-ins beyond the cutoff.
- Normalized plan names, student flags, and text fields.
- Removed exact duplicate attendance and payment records.
- Set impossible birth dates and invalid visit durations to missing; retained the check-in event when duration was invalid.
- Kept missing gender as `Unknown`; imputed age/distance with medians and missingness flags.
- Logged cleaning decisions in `outputs/cleaning_log.txt`.

## Findings
Recent attendance is the strongest cancellation signal. Cancellation rates were 75.7% for members with zero visits in the last 30 days, 31.0% for 4–7 visits, 5.5% for 8–11 visits, and 0.4% for 12+ visits. Risk also rises with days since last visit, failed payments, and complaints. The model's main practical suggestions are to contact members after 8+ days without a visit, respond promptly to failed payments/complaints, and offer onboarding/support to members whose attendance declines.

## Model and validation
Compared a baseline attendance rule, Logistic Regression, and Gradient Boosting. Used time-based validation and rolling monthly tests, with labels only included once they would have been known (30-day renewal outcome gap). Logistic Regression was selected under the documented rule favoring it unless boosting improves F1 by more than 0.02 on both holdout and rolling mean.
- Holdout F1: Logistic Regression 0.684 (baseline 0.574; Gradient Boosting 0.657)
- Logistic Regression precision 0.585; recall 0.823; PR-AUC 0.690
- Rolling F1 mean: Logistic Regression 0.672 (std 0.051)
- Final threshold: 0.53; predicted cancellations: 90/330 (27.3%)
See `outputs/validation_report.txt` for full metrics and comparisons.

## Deliverables
- `outputs/predictions.csv`: exact required columns `membership_id,will_cancel,probability`, 330 unique scoring IDs, no missing values, binary predictions, probabilities between 0 and 1.
- `outputs/top_reasons.csv`: top two behavioral reasons for each scored membership.
- `outputs/`: cleaning log, validation report, model explanation tables, and charts.

## AI use disclosure — review and edit to accurately reflect your own use
AI assistants were used to help plan and review parts of the analysis, explain modeling and validation concepts, and assist with code/documentation. I reviewed the project outputs and should be able to explain the cleaning choices, feature design, validation strategy, model selection, and final predictions. **Please edit this disclosure before submission to accurately name the AI tools used and describe which parts you personally checked, changed, and decided.**

