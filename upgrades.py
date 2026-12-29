"""Run after train.py:  python upgrades.py data   (writes artifacts/upgrades.json)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from features import FEATURES, build_features, encode
from train import at_budget, load

HISTORY_FEATURES = [
    "prior_txn_count", "is_first_txn", "secs_since_last", "count_1h", "count_24h",
    "count_7d", "sum_24h", "same_amount_24h", "avg_prior_amount", "amount_vs_avg",
    "amount_zscore", "amount_vs_max"]
BUDGETS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05]


def main(folder):
    art = Path("artifacts")
    meta = json.loads((art / "meta.json").read_text())
    df = load(folder)
    text = build_features(df)
    X, y = encode(text, meta["categories"]), df["isFraud"]

    t = df["TransactionDT"]
    cut1, cut2 = t.quantile(0.70), t.quantile(0.85)
    tr, va, te = t <= cut1, (t > cut1) & (t <= cut2), t > cut2
    mid = t[va].median()
    va_fit, va_pick = va & (t <= mid), va & (t > mid)

    model = xgb.XGBClassifier()
    model.load_model(art / "model.json")
    p = pd.Series(model.predict_proba(X)[:, 1], index=df.index)

    # 1. Money at risk. Calibrate on the first half of validation, compare on the second.
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[va_fit], y[va_fit])
    calibrated = pd.Series(iso.predict(p), index=df.index)
    rankings = {"amount rule": df["TransactionAmt"],
                "fraud probability": p,
                "money at risk": calibrated * df["TransactionAmt"]}
    money = {split: {name: {f"{b:.1%}": at_budget(df[m], s[m].to_numpy(), b)
                            for b in (0.005, 0.01, 0.02)}
                     for name, s in rankings.items()}
             for split, m in [("validation_second_half", va_pick), ("test", te)]}

    bins = pd.cut(calibrated[te], [-0.001, 0.02, 0.05, 0.1, 0.25, 0.5, 1])
    reliability = [{"predicted_range": str(k), "payments": int(len(g)),
                    "mean_predicted": float(calibrated[g.index].mean()),
                    "actual_fraud_rate": float(g.mean())}
                   for k, g in y[te].groupby(bins, observed=True)]
    brier = {"raw": brier_score_loss(y[te], p[te]),
             "calibrated": brier_score_loss(y[te], calibrated[te])}

    # 2. With and without payer history (same settings as train.py).
    keep = [c for c in FEATURES if c not in HISTORY_FEATURES]
    small = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=7,
                              subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                              eval_metric="aucpr", early_stopping_rounds=75,
                              random_state=42, n_jobs=-1)
    small.fit(X.loc[tr, keep], y[tr], eval_set=[(X.loc[va, keep], y[va])], verbose=False)
    p_small = small.predict_proba(X.loc[te, keep])[:, 1]
    ablation = {name: {"pr_auc": average_precision_score(y[te], s), **at_budget(df[te], s, 0.005)}
                for name, s in [("with history", p[te].to_numpy()), ("without history", p_small)]}

    # 3. Review capacity curve on test.
    capacity = [{"budget_pct": b * 100, "ranking": name, **at_budget(df[te], s[te].to_numpy(), b)}
                for b in BUDGETS for name, s in rankings.items()]

    # 4. Which frauds do we miss at 0.5%?
    test = df[te].assign(p=p[te], day=t[te] // 86400, prior=text.loc[te, "prior_txn_count"])
    picked = pd.concat([g.nlargest(max(1, round(len(g) * 0.005)), "p")
                        for _, g in test.groupby("day")])
    fraud = test[test["isFraud"] == 1].copy()
    fraud["caught"] = fraud.index.isin(picked.index)
    groups = {
        "product": fraud["ProductCD"],
        "payer history": pd.cut(fraud["prior"], [-1, 0, 4, 1e9], labels=["none", "1-4", "5+"]),
        "amount (USD)": pd.cut(fraud["TransactionAmt"], [0, 50, 100, 500, 1e9],
                               labels=["<=50", "50-100", "100-500", ">500"]),
        "device info": fraud["has_identity"].map({1: "yes", 0: "no"}),
    }
    missed = [{"group": name, "value": str(k), "frauds": int(len(g)), "recall": float(g.mean())}
              for name, col in groups.items()
              for k, g in fraud["caught"].groupby(col, observed=True)]

    out = {"money": money, "reliability": reliability, "brier": brier, "ablation": ablation,
           "capacity": capacity, "missed": missed,
           "calibrator": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}}
    (art / "upgrades.json").write_text(json.dumps(out, indent=2))

    for split, table in money.items():
        print(f"\n=== money at risk: {split} ===")
        for name, r in table.items():
            for b, m in r.items():
                print(f"{name:18s} @{b:5s} precision {m['precision']:.1%} | amount caught {m['fraud_amount_caught']:.1%}")
    print("\n=== calibration (test) ===\n", pd.DataFrame(reliability).to_string(index=False), "\nBrier:", brier)
    print("\n=== history features (test, 0.5%) ===\n", pd.DataFrame(ablation).T.to_string())
    print("\n=== fraud caught by group (test, 0.5%) ===\n", pd.DataFrame(missed).to_string(index=False))
    print("\nSaved artifacts/upgrades.json")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
