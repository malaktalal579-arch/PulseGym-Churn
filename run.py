"""PulseGym churn: end-to-end pipeline.

    python run.py

Steps: clean -> build features (no time travel) -> validate 3 models over time ->
pick model + threshold -> refit on all labelled data -> score the 330 memberships
-> write predictions, reasons, report and charts to outputs/.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # so `src` imports work however the script is launched

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from src import charts  # noqa: E402
from src.clean import CUTOFF, CleaningLog, clean_all  # noqa: E402
from src.explain import LABELS, odds_ratios, top_reasons  # noqa: E402
from src.features import CATEGORICAL, NUMERIC, scoring_rows, training_rows  # noqa: E402
from src.model import (MODELS, SEED, best_threshold, fit_predict, holdout_split,  # noqa: E402
                       metrics, rolling_folds)

DATA, OUT = ROOT / "data", ROOT / "outputs"
CHARTS = OUT / "charts"
VALID_START = pd.Timestamp("2026-04-30")
# Keep the simple, explainable model unless the boosted one beats it by more than this.
BOOST_MARGIN = 0.02

np.random.seed(SEED)
OUT.mkdir(exist_ok=True)
report: list[str] = []


def say(line: str = "") -> None:
    print(line)
    report.append(line)


def table(rows: list[dict], cols: list[str]) -> str:
    df = pd.DataFrame(rows)[cols]
    return df.to_string(index=False, float_format=lambda v: f"{v:.3f}")


# ------------------------------------------------------------------ 1. clean
log = CleaningLog()
data = clean_all(DATA, log)
log.write(OUT / "cleaning_log.txt")

# ------------------------------------------------------------------ 2. features
train_df = training_rows(data)
score_df = scoring_rows(data, CUTOFF)
say("PULSEGYM CHURN - VALIDATION REPORT")
say("=" * 70)
say(f"Labelled snapshot rows: {len(train_df):,} ({train_df['membership_id'].nunique():,} memberships, "
    f"snapshots {train_df['snapshot'].min().date()} .. {train_df['snapshot'].max().date()}), "
    f"cancel rate {train_df['cancelled'].mean():.1%}")
say(f"Scoring rows: {len(score_df)} (snapshot {CUTOFF.date()})")

# ------------------------------------------------------------------ 3a. rolling-origin folds
# For every month-end T: train on labels already known at T, predict the memberships
# in snapshot T. This is exactly how the model would have been used each month.
oof = []
for T, tr, te in rolling_folds(train_df):
    for name in MODELS:
        _, p = fit_predict(name, tr, te)
        oof.append(pd.DataFrame({"T": T, "model": name, "y": te["cancelled"].values, "p": p}))
oof = pd.concat(oof, ignore_index=True)

# Threshold chosen only from folds *before* the holdout period, so the holdout score is honest.
pre_thr = {}
for name in MODELS:
    o = oof[(oof["model"] == name) & (oof["T"] < VALID_START)]
    pre_thr[name] = 0.5 if name == "Baseline rule" else best_threshold(o["y"].values, o["p"].values)

# ------------------------------------------------------------------ 3b. main holdout
tr, va = holdout_split(train_df, str(VALID_START.date()))
say("")
say("MAIN HOLDOUT (pretend today is 2026-04-30)")
say(f"  train: {len(tr):,} rows whose label was known by 2026-04-30 (memberships ending <= 2026-03-31)")
say(f"  valid: {len(va):,} rows from snapshots 2026-04-30..2026-07-31 (memberships ending May-Aug 2026), "
    f"cancel rate {va['cancelled'].mean():.1%}")
say("  The threshold for each model was picked on earlier rolling folds only (never on this holdout).")
hold, hold_best, curves, fitted = [], [], {}, {}
for name in MODELS:
    model, p = fit_predict(name, tr, va)
    fitted[name] = model
    curves[name] = (va["cancelled"].values, p)
    m = metrics(va["cancelled"].values, p, pre_thr[name])
    hold.append({"model": name, **m})
    tb = 0.5 if name == "Baseline rule" else best_threshold(va["cancelled"].values, p)
    hold_best.append({"model": name, **metrics(va["cancelled"].values, p, tb)})
cols = ["model", "threshold", "F1", "precision", "recall", "PR_AUC", "TP", "FP", "FN", "TN"]
say(table(hold, cols))
say(f"  (baseline rule learned on train: flag if no visit for more than "
    f"{fitted['Baseline rule'].n_days_} days)")
say("")
say("  For reference only - F1 if the threshold were tuned on the holdout itself (optimistic):")
say(table(hold_best, ["model", "threshold", "F1", "precision", "recall"]))

# ------------------------------------------------------------------ 3c. stability across folds
# Final threshold = the F1-best threshold on ALL rolling-fold predictions pooled.
final_thr = {n: 0.5 if n == "Baseline rule" else
             best_threshold(oof.loc[oof["model"] == n, "y"].values, oof.loc[oof["model"] == n, "p"].values)
             for n in MODELS}
say("")
say("ROLLING-ORIGIN FOLDS (train on labels known at month-end T, test on snapshot T)")
fold_rows = []
for (T, name), g in oof.groupby(["T", "model"]):
    m = metrics(g["y"].values, g["p"].values, final_thr[name])
    fold_rows.append({"T": T.date(), "model": name, "n": m["n"], "F1": m["F1"], "PR_AUC": m["PR_AUC"],
                      "best_thr": 0.5 if name == "Baseline rule" else best_threshold(g["y"].values, g["p"].values)})
folds = pd.DataFrame(fold_rows)
say(folds.pivot(index="T", columns="model", values="F1").to_string(float_format=lambda v: f"{v:.3f}"))
say("")
summary = folds.groupby("model").agg(F1_mean=("F1", "mean"), F1_std=("F1", "std"), F1_min=("F1", "min"),
                                     PR_AUC_mean=("PR_AUC", "mean"), best_thr_median=("best_thr", "median"),
                                     best_thr_min=("best_thr", "min"), best_thr_max=("best_thr", "max"))
summary["final_thr"] = pd.Series(final_thr)
say(summary.to_string(float_format=lambda v: f"{v:.3f}"))

# ------------------------------------------------------------------ 4. choose model
h = {r["model"]: r["F1"] for r in hold}
roll = summary["F1_mean"].to_dict()
boost_wins = (h["Gradient boosting"] - h["Logistic regression"] > BOOST_MARGIN
              and roll["Gradient boosting"] - roll["Logistic regression"] > BOOST_MARGIN)
chosen = "Gradient boosting" if boost_wins else "Logistic regression"
thr = final_thr[chosen]
say("")
say(f"CHOSEN MODEL: {chosen}  (rule: keep logistic regression unless boosting wins F1 by > {BOOST_MARGIN} "
    f"on both the holdout and the rolling mean; holdout diff = {h['Gradient boosting'] - h['Logistic regression']:+.3f}, "
    f"rolling diff = {roll['Gradient boosting'] - roll['Logistic regression']:+.3f})")
say(f"DECISION THRESHOLD: {thr:.2f} (F1-best on all rolling-fold predictions pooled; per-fold best thresholds "
    f"range {summary.loc[chosen, 'best_thr_min']:.2f}-{summary.loc[chosen, 'best_thr_max']:.2f}, "
    f"median {summary.loc[chosen, 'best_thr_median']:.2f})")

# ------------------------------------------------------------------ 5. refit + score
final_model, p_score = fit_predict(chosen, train_df, score_df)
pred = pd.DataFrame({"membership_id": score_df["membership_id"],
                     "will_cancel": (p_score >= thr).astype(int),
                     "probability": np.round(p_score, 4)})
sl = data["scoring_list"]
pred = sl[["membership_id"]].merge(pred, on="membership_id", how="left")   # keep scoring_list order
# Submission checks - fail loudly rather than submit a broken file.
assert list(pred.columns) == ["membership_id", "will_cancel", "probability"]
assert len(pred) == len(sl) == 330
assert pred["membership_id"].is_unique and set(pred["membership_id"]) == set(sl["membership_id"])
assert not pred.isna().any().any()
assert pred["probability"].between(0, 1).all() and pred["will_cancel"].isin([0, 1]).all()
assert ((pred["probability"] >= thr) == (pred["will_cancel"] == 1)).all()
pred.to_csv(OUT / "predictions.csv", index=False)
say("")
say(f"SCORING: {int(pred['will_cancel'].sum())} of {len(pred)} memberships predicted to cancel "
    f"({pred['will_cancel'].mean():.1%}); mean probability {pred['probability'].mean():.3f}. "
    f"Training-period cancel rate for comparison: {train_df['cancelled'].mean():.1%}")
say(f"  predicted cancel rate by plan: "
    + ", ".join(f"{k} {v:.0%}" for k, v in score_df.assign(w=pred["will_cancel"].values).groupby("plan")["w"].mean().items()))

# ------------------------------------------------------------------ 6. explanations
# Logistic regression is used for explanations (refit on all rows if it was not chosen).
lr_all = final_model if chosen == "Logistic regression" else fit_predict("Logistic regression", train_df, score_df)[0]
ors = odds_ratios(lr_all)
ors.to_csv(OUT / "logreg_odds_ratios.csv", index=False)
reasons = top_reasons(lr_all, train_df, score_df, k=2)
tr_out = pd.concat([score_df[["membership_id", "member_id"]].reset_index(drop=True),
                    pd.Series(p_score, name="probability").round(4), reasons], axis=1)
tr_out = sl[["membership_id"]].merge(tr_out, on="membership_id")
tr_out.insert(2, "will_cancel", (tr_out["probability"] >= thr).astype(int))
tr_out.sort_values("probability", ascending=False).to_csv(OUT / "top_reasons.csv", index=False)

# Permutation importance on the holdout: how much PR-AUC drops if a feature is shuffled.
X_cols = NUMERIC + CATEGORICAL
pi = permutation_importance(fitted[chosen], va[X_cols], va["cancelled"], scoring="average_precision",
                            n_repeats=10, random_state=SEED)
pimp = pd.DataFrame({"feature": X_cols, "label": [LABELS[c] for c in X_cols],
                     "importance": pi.importances_mean, "std": pi.importances_std}
                    ).sort_values("importance", ascending=False)
pimp.to_csv(OUT / "permutation_importance.csv", index=False)

say("")
say("TOP DRIVERS")
say("  Permutation importance on the holdout (drop in PR-AUC when the feature is shuffled):")
say(pimp.head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
say("")
say("  Logistic regression odds ratios (fit on all labelled rows; numeric = per 1 standard deviation):")
say(ors.head(15)[["feature_label", "odds_ratio", "coef"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ------------------------------------------------------------------ 7. charts
# One row per membership (its last snapshot before ending) so nobody is counted twice.
last = train_df.sort_values("snapshot").groupby("membership_id").tail(1)
found = charts.driver_charts(last, CHARTS)
best_hold = next(r for r in hold if r["model"] == chosen)
charts.confusion_chart(best_hold, f"{chosen} on the May-Aug 2026 holdout: catches {best_hold['recall']:.0%} "
                       f"of leavers, {best_hold['precision']:.0%} of flags are right",
                       CHARTS, "07_holdout_confusion_matrix.png")
pra = {r["model"]: r["PR_AUC"] for r in hold}
charts.pr_chart(curves, va["cancelled"].mean(),
                f"Both models beat the 'no recent visit' rule on the May-Aug 2026 holdout "
                f"(PR-AUC: logistic {pra['Logistic regression']:.2f}, boosting {pra['Gradient boosting']:.2f}, "
                f"rule {pra['Baseline rule']:.2f})",
                CHARTS, "08_holdout_precision_recall.png")
top_or = ors[~ors["feature_label"].str.contains("missing")].head(12)
charts.importance_chart(top_or, "What moves cancellation risk most (logistic regression odds ratios)",
                        CHARTS, "09_feature_importance_odds_ratios.png")

say("")
say("DRIVER TABLES (one row per labelled membership, at its last snapshot)")
for k, t in found.items():
    say(f"  {k}: " + ", ".join(f"{i}: {r:.1%} (n={int(n)})" for i, (r, n) in t[["mean", "size"]].iterrows()))

(OUT / "validation_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"\nWrote outputs to {OUT}")
