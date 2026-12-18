"""Local Streamlit dashboard for Vehicle Insurance Logistic Regression."""

import json
import pandas as pd
import streamlit as st

from insurance_model import (
    ARTIFACT_PATH,
    ASSETS_DIR,
    DATASET_PATH,
    METRICS_PATH,
    predict_lead,
)

st.set_page_config(page_title="Vehicle Insurance Response Classifier", page_icon="🚗", layout="wide")


def main() -> None:
    st.title("Vehicle Insurance Response Classifier")
    st.caption("StandardScaler + LogisticRegression pipeline trained on 381,109 vehicle insurance customer records.")

    if not ARTIFACT_PATH.exists() or not METRICS_PATH.exists():
        st.warning("Run `python insurance_model.py` first to generate model artifacts.")
        return

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{metrics['rows_total']:,}")
    c2.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
    c3.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    c4.metric("F1-Score", f"{metrics['f1_score']:.4f}")

    st.subheader("Predict Customer Insurance Interest")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=18, max_value=90, value=42)
        driving_license = st.selectbox("Driving License", [1, 0])
        region_code = st.number_input("Region Code", min_value=0.0, max_value=60.0, value=28.0)
    with col2:
        previously_insured = st.selectbox("Previously Insured", [0, 1])
        vehicle_age = st.selectbox("Vehicle Age", ["< 1 Year", "1-2 Year", "> 2 Years"])
        vehicle_damage = st.selectbox("Vehicle Damage", ["Yes", "No"])
    with col3:
        annual_premium = st.number_input("Annual Premium", min_value=1000.0, max_value=600000.0, value=35000.0)
        policy_channel = st.number_input("Policy Sales Channel", min_value=1.0, max_value=200.0, value=26.0)
        vintage = st.number_input("Vintage (Days)", min_value=1, max_value=365, value=180)

    if st.button("Predict Response", type="primary"):
        res = predict_lead(
            {
                "Gender": gender,
                "Age": age,
                "Driving_License": driving_license,
                "Region_Code": region_code,
                "Previously_Insured": previously_insured,
                "Vehicle_Age": vehicle_age,
                "Vehicle_Damage": vehicle_damage,
                "Annual_Premium": annual_premium,
                "Policy_Sales_Channel": policy_channel,
                "Vintage": vintage,
            }
        )
        if res["interested"]:
            st.success(f"Likely Interested (Response = 1 | Probability: {res['probability']:.2%})")
        else:
            st.info(f"Not Likely Interested (Response = 0 | Interest Probability: {res['probability']:.2%})")

    chart = ASSETS_DIR / "logistic_evaluation.png"
    if chart.exists():
        st.image(str(chart), caption="Confusion Matrix & ROC Curve", width=780)


if __name__ == "__main__":
    main()
