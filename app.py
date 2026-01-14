import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------------------------------------
# LOAD MODEL + ENCODER + FEATURES + THRESHOLD
# -----------------------------------------------------------

MODEL_PATH = "ieee_xgb_model.pkl"
ENCODER_PATH = "ieee_encoder.pkl"
FEATURES_PATH = "ieee_feature_cols.pkl"
THRESHOLD_PATH = "ieee_threshold.pkl"
CATCOLS_PATH = "ieee_cat_cols.pkl"
NUMCOLS_PATH = "ieee_num_cols.pkl"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    feature_cols = joblib.load(FEATURES_PATH)
    threshold = joblib.load(THRESHOLD_PATH)
    cat_cols = joblib.load(CATCOLS_PATH)
    num_cols = joblib.load(NUMCOLS_PATH)
    return model, encoder, feature_cols, threshold, cat_cols, num_cols

model, encoder, feature_cols, BEST_THRESHOLD, cat_cols, num_cols = load_artifacts()

# -----------------------------------------------------------
# USER-FRIENDLY LABELS
# -----------------------------------------------------------

friendly_names = {
    "TransactionDT": "Transaction Time (in seconds)",
    "TransactionAmt": "Transaction Amount (₹)",
    "ProductCD": "Product Category Code (W, C, R, S, H)",
    "card1": "Primary Card ID",
    "card2": "Card Issuer Code",
    "card3": "Card Region Code",
    "card4": "Card Type (Visa / Mastercard / etc.)",
    "card5": "Card Expiry Bucket",
    "card6": "Card Category (Credit / Debit)",
    "addr1": "Billing Address Region",
    "addr2": "Billing Country Code",
    "dist1": "User Distance (Home → Merchant)",
    "P_emaildomain": "Purchaser Email Domain",
    "R_emaildomain": "Recipient Email Domain",
    "C1": "Transaction Count (Last 24 hrs)",
    "C2": "Customer Usage Count",
    "C4": "Cardholder Activity Score",
    "C5": "Merchant Activity Score",
    "C6": "Device Usage Count",
    "D1": "Days Since First Transaction",
    "D2": "Days Since Last Billing",
    "D3": "Days Between Transactions",
    "D4": "Days Since Card Registration",
    "D5": "Days Since Email Change",
    "D10": "Days Since Last Login",
    "M4": "Transaction Matching Flag (M0/M1/M2)",
}

# -----------------------------------------------------------
# APP TITLE
# -----------------------------------------------------------

st.title("💳 Credit Card Fraud Detection System (IEEE-CIS Dataset)")
st.write(
    "Enter the transaction details below. "
    "You may leave fields blank — the model will handle missing values."
)

# -----------------------------------------------------------
# PREPROCESSING FUNCTION
# -----------------------------------------------------------

def preprocess_input(df):
    df = df.copy()

    # Ensure same feature columns
    df = df.reindex(columns=feature_cols, fill_value=np.nan)

    # Process categorical columns
    if encoder is not None and len(cat_cols) > 0:
        df[cat_cols] = df[cat_cols].astype(str).fillna("missing")
        df[cat_cols] = encoder.transform(df[cat_cols])

    # Process numeric columns
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[num_cols] = df[num_cols].fillna(-1)

    return df

# -----------------------------------------------------------
# SINGLE TRANSACTION INPUT UI
# -----------------------------------------------------------

st.subheader("🔍 Single Transaction Prediction")
st.write("Fill the fields you know. You can leave others blank.")

user_input = {}

cols = st.columns(3)

# Display ONLY first 30 fields in UI
for idx, col_name in enumerate(feature_cols[:30]):
    label = friendly_names.get(col_name, col_name) or col_name
    with cols[idx % 3]:
        user_input[col_name] = st.text_input(label, "")

single_df_raw = pd.DataFrame([user_input])

# -----------------------------------------------------------
# PREDICT BUTTON
# -----------------------------------------------------------

if st.button("Predict Fraud"):
    processed = preprocess_input(single_df_raw)
    proba = model.predict_proba(processed)[0][1]
    label = int(proba >= BEST_THRESHOLD)

    st.write(f"### 🔢 Fraud Probability: **{proba*100:.4f}%**")
    st.write(f"### 🎯 Threshold Used: **{BEST_THRESHOLD}**")

    if label == 1:
        st.error("⚠ Fraud Detected! High Risk Transaction.")
    else:
        st.success("✅ Legitimate Transaction.")
