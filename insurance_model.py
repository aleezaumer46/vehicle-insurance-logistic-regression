"""Vehicle Insurance Response Logistic Regression training and inference module."""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "Dataset.csv"
ARTIFACT_PATH = PROJECT_ROOT / "logistic_model.pkl"
METRICS_PATH = PROJECT_ROOT / "metrics_summary.json"
ASSETS_DIR = PROJECT_ROOT / "assets"


def prepare_features(
    df: pd.DataFrame,
    target_col: str = "Response",
) -> tuple[pd.DataFrame, pd.Series, dict[str, dict[str, int]]]:
    """Drop identifier column 'id', label-encode categoricals, and return X, y, and mappings."""
    cleaned = df.dropna().copy()
    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    if target_col not in cleaned.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    encoders: dict[str, dict[str, int]] = {}
    for col in cleaned.select_dtypes(include=["object", "string", "category"]).columns:
        le = LabelEncoder()
        cleaned[col] = le.fit_transform(cleaned[col].astype(str))
        encoders[col] = {cls: int(idx) for idx, cls in enumerate(le.classes_)}

    X = cleaned.drop(columns=[target_col])
    y = pd.to_numeric(cleaned[target_col], errors="raise").astype(int)
    return X, y, encoders


def train_logistic_model(
    csv_path: Path | str = DATASET_PATH,
    target_col: str = "Response",
    test_size: float = 0.2,
    max_iter: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train scaled LogisticRegression pipeline on 80/20 split, save bundle, and plot results."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(csv_path)
    X, y, encoders = prepare_features(raw_df, target_col=target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=max_iter, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    metrics = {
        "rows_total": int(len(raw_df)),
        "feature_columns": list(X.columns),
        "target": target_col,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    bundle = {
        "pipeline": pipeline,
        "feature_columns": list(X.columns),
        "encoders": encoders,
    }
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save Confusion Matrix & ROC curve figure
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    cm_mat = np.array([[tn, fp], [fn, tp]])
    im = axes[0].imshow(cm_mat, cmap="Blues")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    axes[0].set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    axes[0].set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
    axes[0].set_title(f"Confusion Matrix (Acc={metrics['accuracy']:.4f})")
    for r in range(2):
        for c in range(2):
            axes[0].text(c, r, f"{cm_mat[r, c]:,}", ha="center", va="center", color="black", fontweight="bold")

    axes[1].plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[1].set_title("Logistic Regression ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "logistic_evaluation.png")
    plt.close(fig)

    return metrics


def predict_lead(record: dict[str, Any], bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Encode a raw customer record and return insurance response prediction & probability."""
    loaded = bundle if bundle is not None else joblib.load(ARTIFACT_PATH)
    encoders: dict[str, dict[str, int]] = loaded["encoders"]
    feature_cols: list[str] = loaded["feature_columns"]

    row: dict[str, float] = {}
    for col in feature_cols:
        val = record[col]
        if col in encoders:
            mapping = encoders[col]
            if str(val) not in mapping:
                raise ValueError(f"Unsupported value '{val}' for column '{col}'.")
            row[col] = float(mapping[str(val)])
        else:
            row[col] = float(val)

    df = pd.DataFrame([row], columns=feature_cols)
    pipeline: Pipeline = loaded["pipeline"]
    pred = int(pipeline.predict(df)[0])
    prob = float(pipeline.predict_proba(df)[0][1])
    return {"prediction": pred, "interested": pred == 1, "probability": round(prob, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Logistic Regression vehicle insurance classifier.")
    parser.add_argument("--csv", default=str(DATASET_PATH), help="Path to CSV dataset")
    parser.add_argument("--target", default="Response", help="Target column name")
    args = parser.parse_args()
    print(json.dumps(train_logistic_model(csv_path=args.csv, target_col=args.target), indent=2))


if __name__ == "__main__":
    main()
