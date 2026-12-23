"""26 explainable features. Every history feature uses ONLY earlier transactions."""
import numpy as np
import pandas as pd

# The dataset has no user ID, so card details + billing area stand in for "one payer".
PAYER_KEY = ["card1", "card2", "card3", "card4", "card5", "card6", "addr1"]

CATEGORICAL = ["product", "card_network", "card_type", "buyer_email",
               "recipient_email", "device_type"]

FEATURES = [
    # the payment itself
    "amount", "log_amount", "amount_cents", "hour", "day_of_week",
    # the payer's recent activity (catches bursts and split payments)
    "prior_txn_count", "is_first_txn", "secs_since_last", "count_1h",
    "count_24h", "count_7d", "sum_24h", "same_amount_24h",
    # is this normal for this payer?
    "avg_prior_amount", "amount_vs_avg", "amount_zscore", "amount_vs_max",
    # context
    "product", "card_network", "card_type", "buyer_email", "recipient_email",
    "email_match", "device_type", "has_identity", "address_missing",
]

HISTORY = ["prior_txn_count", "secs_since_last", "count_1h", "count_24h",
           "count_7d", "sum_24h", "same_amount_24h", "avg_prior_amount",
           "std_prior_amount", "max_prior_amount"]


def add_derived(f):
    """Formulas shared by training and the app, so the two cannot drift apart."""
    f["log_amount"] = np.log1p(f["amount"])
    f["amount_cents"] = np.round(f["amount"] % 1, 2)
    f["is_first_txn"] = (f["prior_txn_count"] == 0).astype(int)
    f["amount_vs_avg"] = f["amount"] / f["avg_prior_amount"]
    f["amount_vs_max"] = f["amount"] / f["max_prior_amount"]
    std = f["std_prior_amount"]
    f["amount_zscore"] = np.where(std > 0, (f["amount"] - f["avg_prior_amount"]) / std.where(std > 0, 1), 0.0)
    return f


def _history(df):
    """Per-payer history, strictly before each transaction. df must be time-sorted."""
    n = len(df)
    out = {name: np.full(n, np.nan) for name in HISTORY}
    times = df["TransactionDT"].to_numpy()
    amounts = df["TransactionAmt"].to_numpy(dtype=float)
    groups = df.groupby(PAYER_KEY, dropna=False, sort=False).indices

    for idx in groups.values():
        idx = np.sort(idx)
        t, a = times[idx], amounts[idx]
        end = np.searchsorted(t, t, side="left")      # number of strictly earlier rows
        total = np.concatenate([[0.0], np.cumsum(a)])
        squares = np.concatenate([[0.0], np.cumsum(a * a)])
        running_max = np.concatenate([[np.nan], np.maximum.accumulate(a)])
        seen = end > 0
        safe = np.maximum(end, 1)
        mean = total[end] / safe
        std = np.sqrt(np.maximum(squares[end] / safe - mean ** 2, 0))

        out["prior_txn_count"][idx] = end
        out["secs_since_last"][idx] = np.where(seen, t - t[np.maximum(end - 1, 0)], np.nan)
        for name, window in [("count_1h", 3600), ("count_24h", 86400), ("count_7d", 7 * 86400)]:
            start = np.searchsorted(t, t - window, side="left")
            out[name][idx] = end - start
            if window == 86400:
                out["sum_24h"][idx] = total[end] - total[start]
                out["same_amount_24h"][idx] = [
                    np.sum(a[s:e] == x) for s, e, x in zip(start, end, a)]
        out["avg_prior_amount"][idx] = np.where(seen, mean, np.nan)
        out["std_prior_amount"][idx] = np.where(seen, std, np.nan)
        out["max_prior_amount"][idx] = running_max[end]
    return pd.DataFrame(out, index=df.index)


def build_features(df):
    """Raw IEEE-CIS rows (time-sorted, 0..n-1 index) -> feature table with text categories."""
    f = _history(df)
    f["amount"] = df["TransactionAmt"].astype(float)
    f["hour"] = (df["TransactionDT"] // 3600) % 24          # relative clock, see README
    f["day_of_week"] = (df["TransactionDT"] // 86400) % 7   # relative, see README
    for new, old in [("product", "ProductCD"), ("card_network", "card4"),
                     ("card_type", "card6"), ("buyer_email", "P_emaildomain"),
                     ("recipient_email", "R_emaildomain"), ("device_type", "DeviceType")]:
        f[new] = df[old].fillna("missing").astype(str)
    f["email_match"] = ((df["P_emaildomain"] == df["R_emaildomain"])
                        & df["P_emaildomain"].notna()).astype(int)
    f["has_identity"] = df["has_identity"].astype(int)
    f["address_missing"] = df["addr1"].isna().astype(int)
    return add_derived(f)[FEATURES]


def encode(f, categories):
    """Text categories -> integer codes. A value never seen in training becomes -1."""
    f = f.copy()
    for col in CATEGORICAL:
        codes = {v: i for i, v in enumerate(categories[col])}
        f[col] = f[col].map(codes).fillna(-1).astype(int)
    return f[FEATURES].astype(float)
