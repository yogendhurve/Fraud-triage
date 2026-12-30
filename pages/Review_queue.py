"""Second Streamlit page: a review queue of invented payments, plus the upgrade results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from features import FEATURES, add_derived, encode

ART = Path(__file__).parents[1] / "artifacts"


@st.cache_resource
def load():
    model = xgb.Booster()
    model.load_model(ART / "model.json")
    read = lambda name: json.loads((ART / name).read_text())
    return model, read("meta.json"), read("upgrades.json")


def invented_payments(n=200):
    """Random made-up payments (not dataset rows): mostly routine, some bursts and spikes."""
    r = np.random.default_rng(7)
    kind = r.choice(["routine", "burst", "spike"], n, p=[0.85, 0.08, 0.07])
    prior = r.integers(3, 40, n)
    avg = r.uniform(20, 150, n).round(2)
    burst = kind == "burst"
    d1 = np.where(burst, np.minimum(prior, r.integers(3, 9, n)), 0)
    amount = (avg * np.where(kind == "spike", r.uniform(8, 25, n), r.uniform(0.6, 1.4, n))).round(2)
    return pd.DataFrame({
        "amount": amount, "hour": r.integers(0, 24, n), "day_of_week": r.integers(0, 7, n),
        "prior_txn_count": prior,
        "secs_since_last": np.where(burst, r.integers(30, 600, n), r.integers(3600, 600000, n)),
        "count_1h": np.where(burst, np.maximum(d1 - 1, 1), 0), "count_24h": d1,
        "count_7d": np.minimum(prior, d1 + r.integers(0, 3, n)), "sum_24h": d1 * avg,
        "same_amount_24h": np.where(burst, d1 // 2, 0),
        "avg_prior_amount": avg, "std_prior_amount": avg * 0.3, "max_prior_amount": avg * 1.8,
        "product": r.choice(["W", "C", "H", "R", "S"], n, p=[0.74, 0.11, 0.06, 0.06, 0.03]),
        "card_network": r.choice(["visa", "mastercard"], n, p=[0.66, 0.34]),
        "card_type": r.choice(["debit", "credit"], n, p=[0.75, 0.25]),
        "buyer_email": r.choice(["gmail.com", "yahoo.com", "hotmail.com", "missing"], n),
        "recipient_email": "missing", "device_type": "missing",
        "email_match": 0, "has_identity": 0, "address_missing": 0,
    })


def reason(name, row):
    text = {
        "amount": f"amount is ${row.amount:,.2f}",
        "amount_vs_avg": f"{row.amount_vs_avg:.1f}x the payer's average",
        "amount_vs_max": f"{row.amount_vs_max:.1f}x the payer's largest earlier payment",
        "count_1h": f"{row.count_1h:.0f} other payments in the last hour",
        "count_24h": f"{row.count_24h:.0f} other payments in the last 24 hours",
        "secs_since_last": f"{row.secs_since_last / 60:,.0f} minutes since the last payment",
        "prior_txn_count": f"{row.prior_txn_count:.0f} earlier payments",
        "product": f"product code {row['product']}",
        "buyer_email": f"buyer email {row.buyer_email}",
        "hour": f"hour {row.hour:.0f}",
        "card_type": f"{row.card_type} card",
        "card_network": f"card network {row.card_network}",
        "amount_cents": f"amount ends in .{round(row.amount_cents * 100):02d}",
    }
    return text.get(name, name.replace("_", " "))


st.title("Today's review queue")
st.caption("Payments on this page are invented for the demo. Result tables below come from real test data.")
model, meta, up = load()

rank_by = st.radio("Rank by", ["Fraud probability", "Money at risk"], horizontal=True)
capacity = st.slider("Payments the team can review", 1, 20, 5)

rows = add_derived(invented_payments())
data = xgb.DMatrix(encode(rows[FEATURES], meta["categories"]))
limit = (0, model.best_iteration + 1)
score = model.predict(data, iteration_range=limit)
contrib = model.predict(data, pred_contribs=True, iteration_range=limit)[:, :-1]
rows["probability"] = np.interp(score, up["calibrator"]["x"], up["calibrator"]["y"])
rows["at_risk"] = rows["probability"] * rows["amount"]
rows["score"] = score

order = "score" if rank_by == "Fraud probability" else "at_risk"
for place, i in enumerate(rows.sort_values(order, ascending=False).index[:capacity], 1):
    row = rows.loc[i]
    top = [j for j in np.argsort(contrib[i])[::-1][:3] if contrib[i][j] > 0]
    st.markdown(f"**{place}. ${row.amount:,.2f}**, fraud probability {row.probability:.0%}, "
                f"at risk ${row.at_risk:,.2f}")
    st.caption("Why: " + ("; ".join(reason(FEATURES[j], row) for j in top) or "no strong reason"))

st.header("What we tested")
st.subheader("Review capacity: share of fraud money caught")
curve = pd.DataFrame(up["capacity"]).pivot(index="budget_pct", columns="ranking",
                                           values="fraud_amount_caught") * 100
st.line_chart(curve, x_label="% of payments reviewed", y_label="% of fraud money caught")
st.subheader("Did payer history help? (0.5% limit)")
st.table(pd.DataFrame(up["ablation"]).T)
st.subheader("Where the model misses fraud")
st.table(pd.DataFrame(up["missed"]).replace(">500", "over 500"))
