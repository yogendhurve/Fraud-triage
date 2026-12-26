"""Streamlit demo: score one payment and show why."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from features import FEATURES, add_derived, encode

ART = Path(__file__).parent / "artifacts"


@st.cache_resource
def load():
    model = xgb.Booster()
    model.load_model(ART / "model.json")
    return model, json.loads((ART / "meta.json").read_text())


# Invented scenarios for the demo, not rows from the dataset.
PRESETS = {
    "Routine payment": dict(amount=50.0, hour=14, prior=20, avg=55.0, std=15.0, mx=90.0,
                            mins=2880, h1=0, d1=0, d7=2, sum24=0.0, same=0),
    "Burst of repeated payments": dict(amount=100.0, hour=3, prior=8, avg=90.0, std=20.0, mx=120.0,
                                       mins=2, h1=6, d1=8, d7=8, sum24=800.0, same=6),
    "Unusually large payment": dict(amount=2500.0, hour=2, prior=15, avg=60.0, std=25.0, mx=150.0,
                                    mins=600, h1=0, d1=1, d7=3, sum24=60.0, same=0),
}

st.set_page_config(page_title="FraudTriage")
st.title("FraudTriage: which payments should be reviewed first?")
model, meta = load()

p = PRESETS[st.selectbox("Start from a scenario", list(PRESETS))]
key = str(p)  # new widget keys, so choosing a scenario refreshes the form
left, right = st.columns(2)
with left:
    st.subheader("This payment")
    amount = st.number_input("Amount (USD)", 0.01, value=p["amount"], key=key + "a")
    hour = st.slider("Hour (relative clock)", 0, 23, p["hour"], key=key + "h")
    day = st.slider("Day in weekly cycle", 0, 6, 2)
    #cats = {c: st.selectbox(c.replace("_", " "), v) for c, v in meta["categories"].items()}
    COMMON = {"product": "W", "card_network": "visa", "card_type": "debit",
          "buyer_email": "gmail.com", "recipient_email": "missing", "device_type": "missing"}
    cats = {c: st.selectbox(c.replace("_", " "), v, index=v.index(COMMON[c]))
            for c, v in meta["categories"].items()}
    has_identity = st.checkbox("Device information available", value=cats["device_type"] != "missing")
with right:
    st.subheader("Payer history")
    prior = st.number_input("Earlier payments", 0, value=p["prior"], key=key + "p")
    avg = st.number_input("Average earlier amount", 0.0, value=p["avg"], key=key + "v")
    std = st.number_input("Spread of earlier amounts (std)", 0.0, value=p["std"], key=key + "s")
    mx = st.number_input("Largest earlier amount", 0.0, value=p["mx"], key=key + "m")
    mins = st.number_input("Minutes since last payment", 0, value=p["mins"], key=key + "t")
    h1 = st.number_input("Payments in last hour", 0, value=p["h1"], key=key + "1")
    d1 = st.number_input("Payments in last 24h", 0, value=p["d1"], key=key + "2")
    d7 = st.number_input("Payments in last 7 days", 0, value=p["d7"], key=key + "7")
    sum24 = st.number_input("Total spent in last 24h", 0.0, value=p["sum24"], key=key + "u")
    same = st.number_input("Same amount seen in last 24h", 0, value=p["same"], key=key + "e")

if not (h1 <= d1 <= d7 <= prior and same <= d1):
    st.error("Counts must satisfy: last hour <= 24h <= 7 days <= all earlier, and same amount <= 24h.")
    st.stop()

seen = prior > 0
row = pd.DataFrame([{
    "amount": amount, "hour": hour, "day_of_week": day,
    "prior_txn_count": prior, "secs_since_last": mins * 60 if seen else np.nan,
    "count_1h": h1, "count_24h": d1, "count_7d": d7, "sum_24h": sum24,
    "same_amount_24h": same,
    "avg_prior_amount": avg if seen and avg > 0 else np.nan,
    "std_prior_amount": std if seen else np.nan,
    "max_prior_amount": mx if seen and mx > 0 else np.nan,
    **cats,
    "email_match": int(cats["buyer_email"] == cats["recipient_email"] != "missing"),
    "has_identity": int(has_identity), "address_missing": 0,
}])
X = encode(add_derived(row)[FEATURES], meta["categories"])
data = xgb.DMatrix(X)
limit = (0, model.best_iteration + 1)   # same trees as used in training
score = float(model.predict(data, iteration_range=limit)[0])

st.metric("Fraud score", f"{score:.1%}")
if score >= meta["threshold"]:
    st.error("Send to the review queue")
else:
    st.success("Below the review cut-off")
st.caption(f"Cut-off: {meta['threshold']:.1%} (top 0.5% of validation payments)")

st.subheader("Why this score? (SHAP values)")
contrib = model.predict(data, pred_contribs=True, iteration_range=limit)[0][:-1]
top = pd.Series(contrib, index=FEATURES).sort_values(key=abs, ascending=False).head(6)
for name, value in top.items():
    st.write(f"{'⬆️ raises' if value > 0 else '⬇️ lowers'} risk: **{name}** ({value:+.2f})")

st.subheader("Results on the latest, unseen period")
st.table(pd.DataFrame({name: r["budget_0.5%"] for name, r in meta["results"]["test"].items()}).T)
