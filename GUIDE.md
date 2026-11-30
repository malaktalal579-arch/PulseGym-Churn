# GUIDE: understanding and defending this project

This guide is for you, the owner of this entry. It explains what the project does, why each decision was made, what every file is, how to run it, and how to answer the judges. Read it once from top to bottom, then keep it open while you look at the code.

Words in **bold** the first time are explained in one line right after.

---

## (a) The task in one paragraph

PulseGym wants to know which members are about to leave. We are given gym data (members, memberships, check-ins, payments, complaints) up to the **cutoff date, 30 Sep 2026**. We must look at the **330 memberships that end between 1 Oct and 30 Nov 2026** (listed in `data/scoring_list.csv`) and predict, for each one, whether the member will **not start a new membership within 30 days** of the end date. That is what "cancelled" means here. The deliverable is `predictions.csv` with three columns: `membership_id`, `will_cancel` (0 or 1) and `probability` (a number between 0 and 1). The organisers know what really happened and score us with **F1** on the cancelled class.

- **F1**: one number that balances two things: *precision* (of the members we flagged, how many really left) and *recall* (of the members who really left, how many we flagged). It is high only if both are good. A model that flags everyone, or no one, gets a poor F1.

---

## (b) What was done, step by step

### Step 1: Profiling the data
Before changing anything, a read-only script (`scratch/profile.py`) looked at every column of every file: how many rows, how many missing values, which date layouts appear, which spellings appear in text columns, and the value ranges. Its output is in `scratch/profile_output.txt`. This is how all the problems below were found. Nothing was "fixed" by guessing.

### Step 2: Cleaning (`src/clean.py`)
Every fix is written, with row counts, to `outputs/cleaning_log.txt`, so any number in the report can be traced.

1. **Dates, read day-first.** The files mix four date layouts: `2025-08-09`, `2025/08/09`, `13/11/2025` and `Nov 13 2024`. A date like `05/06/2026` is ambiguous: 5 June or 6 May? We looked at all slash dates: thousands have a first number above 12 (so the first number must be the day), and none has a second number above 12. So the data is **day-first**. If we had let pandas guess, it would read them month-first, which moved 1,124 check-ins to dates *after* the cutoff, which is impossible. With day-first parsing, nothing is after the cutoff and plan lengths become consistent (monthly 27–30 days, quarterly 88–91, annual 364–365). Each layout is parsed explicitly, and the code stops with an error if it meets a date it cannot read, so no date silently becomes "missing".
2. **Text normalisation.** `Monthly`, `monthly `, `MONTHLY` (12 spellings in total) are the same plan; we trimmed spaces and lower-cased them into 3 plans. `is_student` had 8 spellings (`Y`, `yes`, `1`, `true`, `N`, `no`, `0`, `false`), mapped to True/False with nothing left unmapped.
3. **Duplicates.** 4,514 check-in rows and 81 payment rows were exact copies of another row (every column identical). A check-in recorded twice is one visit, not two, so the copies were removed. After that, every `payment_id` is unique, which confirms the copies were mistakes.
4. **Impossible values.**
   - 27 birth dates were impossible (18 are the placeholder `1900-01-01`, 9 are in the future, e.g. 2031). They were set to missing rather than deleting the member, because the rest of the member's record is fine.
   - 1,121 negative visit durations and 643 durations over 5 hours were set to missing. The visit itself still counts; only the timer was wrong.
   - 93 missing genders became their own category, "Unknown".
5. **Student discount finding.** Prices have only 5 values. Two of them (2,805 and 9,350) are exactly 15% below the quarterly and annual list prices (3,300 and 11,000). We checked who pays them: **every** student on a quarterly or annual plan does, and **no** non-student does. So it is a student discount, not a data error, and it is kept as a "discounted" flag.
6. **Label rebuild check.** We rebuilt the "cancelled" answer ourselves from `memberships.csv` (does the same member start another membership within 30 days of the end?). It matches `train_labels.csv` on **100%** of the 4,404 rows. This proves we understand the definition exactly, and it showed renewals always start 1–21 days after the old end, never before.

Cleaning never looks at the answers (labels), so it cannot leak them into the features.

### Step 3: Monthly snapshot features (`src/features.py`)
**The real situation:** on 30 Sep 2026 we look at members whose plan ends in the next 61 days, using only what we know on that day.

**Snapshot**: a picture of the data frozen at one date. We rebuilt the same situation at every month-end from 31 Jan 2025 to 31 Jul 2026. At each month-end T we take the memberships that are active on T and end within the next 61 days, and compute their features **using only events dated on or before T**. Then we attach the known answer. This gives 6,497 training rows covering 4,322 memberships.

Why this mirrors the task: the model learns from examples that look exactly like the ones it will be asked about ("plan ends in 1–61 days, here is what we know today"). If we had instead computed features using all the data up to each membership's end, the model would have learned from information it will not have on 30 Sep (for example, visits in the last weeks before the end).

Features (the inputs to the model), in plain words:
- **Attendance:** visits in the last 30 days, in days 31–60, in days 61–90; days since the last visit (capped at 60); average visit length; share of visits that are classes or personal training; visits per week since the current plan started.
- **Payments:** failed payments in the last 90 days and ever; failed payment on the current plan; current plan never paid.
- **Complaints:** complaints in the last 90 days and ever, and by topic.
- **Membership:** plan, payment method, price, discount, days until the plan ends, number of earlier memberships.
- **Member:** days since joining, age, distance from home, student, sign-up channel, gender.

A quarterly or annual membership can appear in two snapshots (two months and one month before it ends). That is fine, because all testing splits by time.

### Step 4: Time-based validation with the 30-day label gap (`src/model.py`)
**Validation**: testing the model on data it did not learn from, to estimate how well it will do on the real 330.

We pretend today is **30 Apr 2026**:
- **Training:** only rows whose answer was already known on 30 Apr. A membership's answer is only known **30 days after it ends** (you have to wait to see whether they renew). So training uses memberships ending on or before 31 Mar 2026 (4,413 rows).
- **Validation:** snapshots from 30 Apr to 31 Jul 2026, i.e. memberships ending May–Aug 2026 (1,558 rows, 22.8% cancelled).
- **April endings are left out of both.** A membership ending in April has its answer known only in May, which is inside the test period. Training on it would mean using an answer that was not yet known on 30 Apr: a peek into the future. So those rows form a gap.

We also ran **12 rolling monthly tests** (Aug 2025 to Jul 2026). Each month-end, the model is trained on whatever answers were known by then and tested on that month's snapshot. This shows the result is stable, not a lucky month.

### Step 5: Three models and a rule decided in advance
1. **Baseline rule:** "flag anyone who has not visited for more than N days". N is learned from training data (it came out as 5). Any real model must beat this.
2. **Logistic regression:** a simple, explainable model. Each feature gets a weight; the weighted sum is turned into a score between 0 and 1. Its weights can be read directly ("more visits, lower risk").
3. **Gradient boosting:** many small decision trees added together. Often more accurate, but much harder to explain.

**Pre-agreed rule** (written in the code before seeing results): keep logistic regression unless boosting beats it on F1 by **more than 0.02** on **both** the holdout and the rolling average.

Results on the May–Aug 2026 holdout:

| Model | F1 | Precision | Recall |
|---|---|---|---|
| Rule: no visit in 5+ days | 0.574 | 0.595 | 0.553 |
| **Logistic regression** | **0.684** | 0.585 | 0.823 |
| Gradient boosting | 0.655 | 0.526 | 0.868 |

Rolling 12-month average F1: logistic 0.672, boosting 0.661, rule 0.559. Boosting did not win (it lost by 0.029 and 0.011), so **logistic regression** was kept.

### Step 6: The threshold, 0.53
The model outputs a score; we must choose the cut-off above which we say "will cancel". A lower cut-off catches more leavers but raises more false alarms.

- For the honest holdout score, each model's threshold was picked on **rolling folds before 30 Apr only** (it came out as 0.51 for logistic regression), never on the holdout itself.
- For the final model, the threshold is the F1-best value over **all rolling-test predictions pooled**. Every one of those predictions was made by a model that only saw the past. That value is **0.53**. Month by month, the best threshold ranged 0.41–0.63 with a median of 0.53, so 0.53 is the typical value, not an extreme.

### Step 7: Final refit and the result
The chosen model was retrained on **all** 6,497 labelled rows (more data, more recent data) and used to score the 330 memberships as of 30 Sep 2026. It flags **90 of 330 (27.3%)** as likely to cancel. That is in line with the historical cancel rate (25.3%), a good sign the model is not wildly off. `run.py` checks the file before saving it: 330 rows, ids match the scoring list exactly, no missing values, probabilities between 0 and 1, and `will_cancel` agrees with the 0.53 threshold.

### Step 8: Explanations and charts (`src/explain.py`, `src/charts.py`)
- **Odds ratios:** how much each feature multiplies the odds of cancelling. Example: one standard deviation (a "typical step") more visits in the last 30 days multiplies the odds by 0.17, i.e. cuts them by about 83%.
- **Permutation importance:** shuffle one feature's values and see how much worse the model gets. Shuffling "visits in last 30 days" hurts about ten times more than any other feature.
- **Per-member reasons:** for each of the 330, the two behaviours that push their risk up most compared with an average member (e.g. "Only 0 visits in the last 30 days", "1 failed payment(s)"). Only behaviours the gym can act on are used as reasons.
- **Main finding:** people leave because **they stop coming**. 76% of members with no visit in 30 days cancel, against under 1% with 12+ visits. Risk climbs with days since the last visit. Failed payments and complaints also raise risk. Monthly members cancel more overall, but that disappears once visits are taken into account: they simply visit less.

---

## (c) Every file and folder

### Top level
| File | What it is |
|---|---|
| `run.py` | The whole pipeline in one script: clean, build features, validate 3 models, choose model and threshold, refit, score the 330, write explanations, charts and reports. Run this and everything in `outputs/` is regenerated. |
| `requirements.txt` | The exact library versions: pandas, numpy, scikit-learn, matplotlib. |
| `README.md` | The **report** the judges read (TL;DR, how to run, cleaning table, validation, why members leave, limitations, repo layout, AI use). |
| `BRIEF.md` | The original competition brief, kept for reference. |
| `GUIDE.md` | This file. |
| `.gitignore` | Tells git to ignore `scratch/`, Python caches and the original starter-pack zip. |
| `data-starter-pack.zip` | The original download. Not in git and not in the shared zip, because its contents are already in `data/` and `BRIEF.md`. |

### `data/` (raw, unchanged files from the organisers)
| File | Rows | What it contains |
|---|---|---|
| `members.csv` | 3,000 | One row per member: gender, birth date, join date, distance from home, student or not, sign-up channel. |
| `memberships.csv` | 7,699 | Every membership: plan, start and end dates, price paid, payment method. |
| `attendance.csv` | 230,229 | Every check-in: member, time, duration, activity. |
| `payments.csv` | 8,271 | Every payment attempt: date, amount, paid or failed. |
| `support_tickets.csv` | 547 | Complaints: member, date, topic. |
| `train_labels.csv` | 4,404 | Past memberships with the known answer (`cancelled` 1 or 0). |
| `scoring_list.csv` | 330 | The memberships we must predict (active on 30 Sep, ending 1 Oct–30 Nov 2026). |

### `src/` (the code, split by job)
| File | Main parts |
|---|---|
| `__init__.py` | Empty; makes `src` a Python package so `run.py` can import from it. |
| `clean.py` | `CUTOFF` (30 Sep 2026); `parse_dates` (tries each explicit format, errors on anything unknown); `norm_text` (trim + lower-case); `to_bool` (student spellings to True/False); `drop_exact_duplicates`; `drop_after_cutoff`; `CleaningLog` (collects the log lines); `clean_all` (runs every fix for every table, including the student-discount check and the label rebuild check). |
| `features.py` | `NUMERIC` and `CATEGORICAL` (the exact feature lists); `build_features` (all features for a set of memberships as of date T, using only events up to T); `training_rows` (builds the monthly snapshots with answers); `scoring_rows` (the 330 as of 30 Sep 2026). |
| `model.py` | `RuleBaseline` (the "no visit in N days" rule); `make_logreg` (fill missing values with the median plus a "was missing" flag, scale numbers, one-hot encode categories, balanced logistic regression); `make_hgb` (gradient boosting); `fit_predict`; `metrics` (F1, precision, recall, PR-AUC, confusion counts); `best_threshold` (searches 0.05–0.95 for the best F1); `labels_known_by` (the 30-day label delay rule); `holdout_split` (the 30 Apr split with the April gap); `rolling_folds` (the 12 monthly tests). |
| `explain.py` | `LABELS` (plain-English names for features); `odds_ratios` (turns model weights into "multiplies the odds by"); `top_reasons` (the 2 strongest risk-raising behaviours per member, written as sentences). |
| `charts.py` | `driver_charts` (charts 01–06), `confusion_chart` (07), `pr_chart` (08), `importance_chart` (09). Each chart title states the finding. |

**One-hot encoding**: turning a category such as plan into yes/no columns (is monthly? is quarterly? is annual?) so a model can use it.
**PR-AUC**: how good the model's ranking is across all possible thresholds; higher is better, and a random guess scores about the cancel rate (~0.23).

### `outputs/` (everything `run.py` writes)
| File | What it is |
|---|---|
| `predictions.csv` | **The submission**: 330 rows, `membership_id, will_cancel, probability`, in scoring-list order. |
| `top_reasons.csv` | For each of the 330: probability, flag, and the top two plain-language reasons, sorted highest risk first. |
| `validation_report.txt` | Every validation number: holdout table, rolling folds, model choice, threshold, scoring summary, top drivers, driver tables. |
| `cleaning_log.txt` | Every cleaning fix with row counts. |
| `logreg_odds_ratios.csv` | Each model weight and its odds ratio, strongest first. |
| `permutation_importance.csv` | How much the model gets worse when each feature is shuffled. |

### `outputs/charts/`
Charts 01–06 use one row per past membership (its last snapshot), so nobody is counted twice.

| Chart | What it shows |
|---|---|
| `01_cancel_by_visits_30.png` | Cancel rate by visits in the last 30 days: 76% at 0 visits down to under 1% at 12+. |
| `02_cancel_by_days_since_visit.png` | Cancel rate by days since the last visit: 12% (0–3 days) up to 76–79% (15+ days). |
| `03_cancel_by_failed_payments.png` | 26% with no failed payments vs 37% with 2+. |
| `04_cancel_by_complaints.png` | 27% with no complaints vs 30% with one and 38% with 2+ (small group). |
| `05_cancel_by_plan.png` | Monthly 32% vs quarterly and annual about 22%. |
| `06_cancel_by_signup_channel.png` | Walk-in, Instagram, website 30–32% vs corporate and friend referral about 22%. |
| `07_holdout_confusion_matrix.png` | On the May–Aug holdout: 293 leavers caught, 63 missed, 208 false alarms, 994 correctly left alone. |
| `08_holdout_precision_recall.png` | Precision vs recall for all three models on the holdout; both models beat the rule. |
| `09_feature_importance_odds_ratios.png` | Which features raise (orange) or lower (blue) the odds of cancelling, and by how much. |

### `scratch/` (not in git, not in the shared zip)
| File | What it is |
|---|---|
| `profile.py` | The read-only profiling script from Step 1. |
| `profile_output.txt` | Its output: the evidence behind the cleaning decisions. |

---

## (d) How to run it on your own laptop

1. Install Python 3.11 or newer (3.13 works).
2. Open a terminal in the `pulsegym-churn` folder.
3. Optional but tidy: create a virtual environment.
   ```
   python -m venv .venv
   .venv\Scripts\activate        (Windows)
   source .venv/bin/activate     (Mac/Linux)
   ```
4. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
5. Run the pipeline:
   ```
   python run.py
   ```
   It takes about 40 seconds, prints the validation report, and rewrites everything in `outputs/`. It uses a fixed random seed, so you get exactly the same numbers each time (90 of 330 flagged, holdout F1 0.684).

Note: if you see import problems when running with `python -I` (Python's isolated mode, which ignores the current folder and environment settings), just use a normal call, `python run.py`. `run.py` already adds its own folder to the import path, so the normal call always works.

---

## (e) Likely judge questions, with short answers

**Why not a random train/test split?**
Because the real job is predicting the future from the past. A random split mixes months, so the model would learn from events that happen after the ones it is tested on, and the score would look better than it really is. We trained on the past and tested on later months, exactly like the real 30 Sep situation.

**Why logistic regression and not gradient boosting?**
We set the rule before looking at results: keep the simpler model unless boosting wins F1 by more than 0.02 on both tests. It didn't; it actually lost on both (by 0.029 and 0.011). Logistic regression is also stable from month to month, explainable to a manager, and gives per-member reasons. The brief itself says it rewards reliable, well-validated work over complexity.

**Why a threshold of 0.53?**
It is the cut-off that gave the best F1 across all 12 rolling monthly tests, where every prediction came from a model that only saw the past. It is also the median of the per-month best values (range 0.41–0.63), so it is a typical value. It was never tuned on the holdout. (For the holdout score itself we used 0.51, picked only from months before the holdout.)

**How do you know there is no leakage?** (**Leakage**: the model accidentally seeing information it would not have at prediction time.)
Four guards:
1. Every feature is computed only from events dated on or before the snapshot date.
2. Training only uses answers already known on the training date, respecting the 30-day wait; April endings are dropped from the holdout split as a gap.
3. Cleaning never uses the labels.
4. Sanity checks: no events after the cutoff remain, and the predicted cancel rate on the 330 (27%) matches history (25%), which is what you expect without leakage. A leaking model usually scores suspiciously high in testing and then fails; ours scores a believable 0.68.

**Why do you call the probabilities "risk scores"?**
The model was trained with "balanced" class weights, meaning it pays extra attention to the rarer cancellations. That helps it find leavers but pushes its scores higher than the true chance. So a score of 0.6 means "higher risk than 0.4", not "exactly 60% will leave". The ranking and the 0.53 cut-off are validated; the exact percentages are not calibrated. (**Calibrated**: a score of 0.6 would really mean 60 out of 100 such members leave.)

**What would you do with more time?**
- Calibrate the scores so they become true probabilities.
- Add features such as attendance by weekday/time and how consistent visits are week to week.
- Test whether a different threshold per plan type helps.
- Measure how predictions change if the gym actually contacts flagged members (the real business goal).
- Check performance separately for groups (students, plan types) to make sure the model is fair and equally good for each.

**Other questions you might get:**
- *Why 61 days?* 1 Oct to 30 Nov is 61 days after 30 Sep, so training snapshots use the same window.
- *Why day-first dates?* Thousands of slash dates have a first number above 12; none has a second number above 12. Month-first would put 1,124 check-ins after the cutoff.
- *Why remove duplicates?* Exact copies in every column are recording errors; after removal every payment id is unique.
- *The data starts in late 2023, not Jan 2025 as the brief says.* We noticed and used all of it, always restricted to events before each snapshot.

---

## (f) What is still left to do before submitting

1. **Rewrite README section 8 ("How I used AI tools") in your own words.** It currently has a placeholder line, "[Edit this section in your own words before submitting]". Delete that line and describe honestly how you used AI and what you decided and checked yourself.
2. **Push to a public GitHub repo.** Create an empty public repository on GitHub, then in the project folder:
   ```
   git remote add origin https://github.com/<your-username>/pulsegym-churn.git
   git branch -M main
   git push -u origin main
   ```
   Open the repo page in a private browser window to confirm it is visible without logging in, and that the README and charts display.
3. **Submit the form with the repo link before 1 Dec 2026, 11:59 PM Cairo time.** Don't leave it to the last hour.

Before submitting, it is worth running `python run.py` once on your own laptop and checking it prints "90 of 330" and holdout F1 0.684, so you have seen it work yourself.
