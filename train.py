"""Train and evaluate.  Usage: python train.py <folder with the Kaggle CSV files>"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, FEATURES, build_features, encode

BUDGET = 0.005  # reviewers can check 0.5% of each day's payments


def load(folder):
    cols = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
            "card1", "card2", "card3", "card4", "card5", "card6", "addr1",
            "P_emaildomain", "R_emaildomain"]
    tx = pd.read_csv(folder / "train_transaction.csv", usecols=cols)
    ident = pd.read_csv(folder / "train_identity.csv", usecols=["TransactionID", "DeviceType"])
    ident["has_identity"] = 1
    df = tx.merge(ident, on="TransactionID", how="left")
    df["has_identity"] = df["has_identity"].fillna(0)
    return df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)


def at_budget(rows, score, budget):
    """Each day, review the top `budget` share of payments ranked by score."""
    t = rows.assign(score=score, day=rows["TransactionDT"] // 86400)
    picked = pd.concat([g.nlargest(max(1, round(len(g) * budget)), "score")
                        for _, g in t.groupby("day")])
    caught = picked[picked["isFraud"] == 1]
    frauds = t[t["isFraud"] == 1]
    return {"alerts": len(picked),
            "precision": len(caught) / len(picked),
            "recall": len(caught) / len(frauds),
            "fraud_amount_caught": caught["TransactionAmt"].sum() / frauds["TransactionAmt"].sum()}


def report(rows, score):
    out = {"roc_auc": roc_auc_score(rows["isFraud"], score),
           "pr_auc": average_precision_score(rows["isFraud"], score)}
    for b in (BUDGET, 0.01, 0.02):
        out[f"budget_{b:.1%}"] = at_budget(rows, score, b)
    return out


def main(folder):
    df = load(folder)
    text = build_features(df)

    # Split by time: learn from the past, tune on the next period, test on the latest.
    t = df["TransactionDT"]
    cut1, cut2 = t.quantile(0.70), t.quantile(0.85)
    tr, va, te = (t <= cut1), (t > cut1) & (t <= cut2), (t > cut2)
    categories = {c: sorted(text.loc[tr, c].unique().tolist()) for c in CATEGORICAL}
    X, y = encode(text, categories), df["isFraud"]

    numeric = [c for c in FEATURES if c not in CATEGORICAL]
    logistic = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]),
        LogisticRegression(max_iter=1000))
    logistic.fit(X[tr], y[tr])

    model = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=7,
                              subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                              eval_metric="aucpr", early_stopping_rounds=75,
                              random_state=42, n_jobs=-1)
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=100)

    scorers = {
        "rule: biggest amounts first": lambda m: df.loc[m, "TransactionAmt"].to_numpy(),
        "logistic regression": lambda m: logistic.predict_proba(X[m])[:, 1],
        "xgboost": lambda m: model.predict_proba(X[m])[:, 1],
    }
    results = {split: {name: report(df[m], fn(m)) for name, fn in scorers.items()}
               for split, m in [("validation", va), ("test", te)]}

    for split, table in results.items():
        print(f"\n=== {split} (review budget {BUDGET:.1%} per day) ===")
        for name, r in table.items():
            b = r[f"budget_{BUDGET:.1%}"]
            print(f"{name:30s} PR-AUC {r['pr_auc']:.3f} | precision {b['precision']:.1%} "
                  f"| recall {b['recall']:.1%} | fraud amount caught {b['fraud_amount_caught']:.1%}")

    one = X[te].head(1)
    timings = []
    for _ in range(200):
        start = time.perf_counter()
        model.predict_proba(one)
        timings.append((time.perf_counter() - start) * 1000)

    art = Path("artifacts")
    art.mkdir(exist_ok=True)
    model.save_model(art / "model.json")
    meta = {"categories": categories,
            # score that only the top 0.5% of VALIDATION payments exceed; used by the app
            "threshold": float(np.quantile(model.predict_proba(X[va])[:, 1], 1 - BUDGET)),
            "model_latency_ms_median": float(np.median(timings)),
            "rows": {"train": int(tr.sum()), "validation": int(va.sum()), "test": int(te.sum())},
            "results": results}
    (art / "meta.json").write_text(json.dumps(meta, indent=2))
    print("\nSaved artifacts/model.json and artifacts/meta.json")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
