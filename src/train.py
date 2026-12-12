"""Train and evaluate a reproducible California housing price model."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import certifi

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
DATA_CACHE = ROOT / "data" / "sklearn"
TARGET = "MedHouseVal"
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """Fetch the public California Housing dataset into scikit-learn's cache."""
    bunch = fetch_california_housing(as_frame=True, data_home=DATA_CACHE)
    frame = bunch.frame.rename(columns={"MedHouseVal": TARGET})
    return frame


def build_model() -> TransformedTargetRegressor:
    # Scaling is useful for stable, interpretable linear-model coefficients.
    regressor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    return TransformedTargetRegressor(regressor=regressor, func=None, inverse_func=None)


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    data = load_data()
    X, y = data.drop(columns=TARGET), data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "model": "Linear Regression",
        "dataset": "California Housing (scikit-learn)",
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": list(X.columns),
        "mae_100k_usd": float(mean_absolute_error(y_test, predictions)),
        "rmse_100k_usd": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
        "target_unit": "$100,000 (dataset target units)",
    }
    joblib.dump({"model": model, "feature_names": list(X.columns)}, ARTIFACTS / "house_price_model.joblib")
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Save visual diagnostics used in the project report and demo.
    sns.set_theme(style="whitegrid", palette="crest")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test * 100_000, predictions * 100_000, alpha=0.25, s=12, color="#2563eb")
    limits = [0, max(float(y_test.max()), float(predictions.max())) * 100_000]
    ax.plot(limits, limits, "--", color="#dc2626", linewidth=1.5, label="Ideal prediction")
    ax.set(title="Actual vs predicted median home values", xlabel="Actual ($)", ylabel="Predicted ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    residuals = (y_test - predictions) * 100_000
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(residuals, bins=45, kde=True, ax=ax, color="#0f766e")
    ax.axvline(0, color="#dc2626", linestyle="--")
    ax.set(title="Test-set prediction errors", xlabel="Actual − predicted ($)", ylabel="Count")
    fig.tight_layout()
    fig.savefig(REPORTS / "residual_distribution.png", dpi=180)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {ARTIFACTS / 'house_price_model.joblib'}")
    print(f"Saved charts and metrics: {REPORTS}")


if __name__ == "__main__":
    main()

