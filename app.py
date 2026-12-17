from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
st.set_page_config(page_title="Customer Churn Prediction", page_icon="👥", layout="centered")
st.title("👥 Customer Churn Prediction")
st.write("Enter customer details to estimate whether the customer may leave the bank.")
if not MODEL_PATH.exists():
    st.warning("Model not found. First run: python train.py")
    st.stop()

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

bundle = load_bundle()
model, features = bundle["model"], bundle["features"]
defaults = {"CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 35,
    "Tenure": 5, "Balance": 50000.0, "NumOfProducts": 2, "HasCrCard": 1,
    "IsActiveMember": 1, "EstimatedSalary": 75000.0}
values = {}
with st.form("customer_form"):
    for col in features:
        default = defaults.get(col, 0)
        if col == "Geography":
            values[col] = st.selectbox(col, ["France", "Germany", "Spain"])
        elif col == "Gender":
            values[col] = st.selectbox(col, ["Female", "Male"])
        elif col in ("HasCrCard", "IsActiveMember"):
            values[col] = 1 if st.selectbox(col, ["Yes", "No"]) == "Yes" else 0
        elif isinstance(default, float):
            values[col] = st.number_input(col, value=float(default), min_value=0.0)
        else:
            values[col] = st.number_input(col, value=int(default), min_value=0, step=1)
    submitted = st.form_submit_button("Predict churn", type="primary")
if submitted:
    row = pd.DataFrame([{c: values[c] for c in features}])
    probability = float(model.predict_proba(row)[0, 1])
    st.metric("Estimated churn probability", f"{probability:.1%}")
    if probability >= 0.5:
        st.error("Prediction: Customer may CHURN.")
    else:
        st.success("Prediction: Customer is likely to STAY.")
    st.caption("This is a model estimate, not a certainty. Validate decisions with business context.")
