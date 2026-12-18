# Vehicle Insurance Response Classifier (Logistic Regression)

A supervised binary classification pipeline trained on **381,109** vehicle insurance customer records (`Dataset.csv`) to predict whether a policyholder is interested in vehicle insurance (`Response`).

## Evaluation Overview

![Confusion Matrix and ROC Curve](assets/logistic_evaluation.png)

Tested on **76,222** stratified hold-out records (`80/20` split after dropping `id` and label-encoding categorical fields):

- **Accuracy:** `87.74%`
- **ROC-AUC:** `0.8225`
- **Confusion Matrix:** `TN=66,880`, `FP=0`, `FN=9,342`, `TP=0` *(default `0.5` probability threshold on imbalanced 12.3% positive class)*

## Project Files

- `insurance_model.py` — Identifier removal, `LabelEncoder` mapping, `StandardScaler` + `LogisticRegression(max_iter=1000)` pipeline, evaluation, and CLI runner
- `app.py` — Local Streamlit interface for lead scoring and metric inspection
- `Logistic Regression.ipynb` — Step-by-step exploratory & modeling notebook
- `tests/test_logistic.py` — Automated `pytest` checks for preprocessing, inference, and Streamlit UI

## Running Locally

```bash
pip install -r requirements.txt
python insurance_model.py
streamlit run app.py
pytest -v
```
