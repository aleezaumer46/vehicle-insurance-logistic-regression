"""Automated tests for Vehicle Insurance Logistic Regression and Streamlit UI."""

import pandas as pd
from streamlit.testing.v1 import AppTest

from insurance_model import DATASET_PATH, predict_lead, prepare_features, train_logistic_model


def test_prepare_features_drops_id_and_encodes_categoricals():
    df_head = pd.read_csv(DATASET_PATH, nrows=200)
    X, y, encoders = prepare_features(df_head, target_col="Response")
    assert "id" not in X.columns
    assert set(encoders.keys()) == {"Gender", "Vehicle_Age", "Vehicle_Damage"}
    assert set(y.unique()).issubset({0, 1})


def test_saved_logistic_bundle_predicts_valid_probabilities():
    res = predict_lead(
        {
            "Gender": "Male",
            "Age": 44,
            "Driving_License": 1,
            "Region_Code": 28.0,
            "Previously_Insured": 0,
            "Vehicle_Age": "> 2 Years",
            "Vehicle_Damage": "Yes",
            "Annual_Premium": 40454.0,
            "Policy_Sales_Channel": 26.0,
            "Vintage": 217,
        }
    )
    assert res["prediction"] in (0, 1)
    assert 0.0 <= res["probability"] <= 1.0


def test_streamlit_app_renders_and_predicts():
    at = AppTest.from_file("app.py").run(timeout=15)
    assert not at.exception
    btn = next(b for b in at.button if "Predict Response" in b.label)
    btn.click().run(timeout=15)
    assert not at.exception
    assert bool(at.success or at.info)
