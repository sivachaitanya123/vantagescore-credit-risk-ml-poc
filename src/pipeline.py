"""Data loading, feature engineering, model training, and evaluation pipeline.

Provides functions for generating synthetic credit data, engineering features,
training models, and evaluating with back-testing methodology.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import Config
from src.models import CreditRiskLGBM, PyTorchClassifier


def generate_synthetic_credit_data(
    n_samples: int = Config.N_SAMPLES,
    n_features: int = Config.N_FEATURES,
    random_seed: int = Config.RANDOM_SEED,
) -> pd.DataFrame:
    """Generate synthetic credit risk dataset.

    Features simulate typical credit scoring variables:
    income, debt_ratio, credit_history_length, num_accounts, etc.
    """
    rng = np.random.RandomState(random_seed)

    data = {}
    feature_names = [
        "income", "debt_ratio", "credit_history_months", "num_accounts",
        "num_delinquencies", "credit_utilization", "loan_amount",
        "interest_rate", "employment_years", "num_inquiries",
        "total_credit_limit", "monthly_payment", "age",
        "num_open_accounts", "payment_history_score",
    ]

    # Generate correlated features
    data["income"] = rng.lognormal(mean=10.5, sigma=0.6, size=n_samples)
    data["debt_ratio"] = rng.beta(2, 5, size=n_samples)
    data["credit_history_months"] = rng.gamma(5, 20, size=n_samples).astype(int)
    data["num_accounts"] = rng.poisson(5, size=n_samples)
    data["num_delinquencies"] = rng.poisson(0.5, size=n_samples)
    data["credit_utilization"] = rng.beta(2, 3, size=n_samples)
    data["loan_amount"] = data["income"] * rng.uniform(0.1, 0.5, size=n_samples)
    data["interest_rate"] = rng.uniform(3, 25, size=n_samples)
    data["employment_years"] = rng.gamma(3, 3, size=n_samples)
    data["num_inquiries"] = rng.poisson(2, size=n_samples)
    data["total_credit_limit"] = data["income"] * rng.uniform(0.5, 2.0, size=n_samples)
    data["monthly_payment"] = data["loan_amount"] * data["interest_rate"] / 1200
    data["age"] = rng.normal(40, 12, size=n_samples).clip(18, 80)
    data["num_open_accounts"] = (data["num_accounts"] * rng.uniform(0.3, 0.9, size=n_samples)).astype(int)
    data["payment_history_score"] = rng.beta(8, 2, size=n_samples) * 100

    df = pd.DataFrame(data)

    # Generate target (default probability based on features)
    logit = (
        -2.0
        + 1.5 * df["debt_ratio"]
        + 0.8 * df["num_delinquencies"]
        + 0.5 * df["credit_utilization"]
        - 0.3 * (df["payment_history_score"] / 100)
        - 0.2 * (df["employment_years"] / 10)
        + 0.4 * (df["interest_rate"] / 25)
        + rng.normal(0, 0.3, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    df["default"] = (rng.random(n_samples) < prob).astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering transformations.

    Creates derived features relevant to credit risk assessment.
    """
    df = df.copy()
    df["debt_to_income"] = df["loan_amount"] / (df["income"] + 1)
    df["utilization_x_delinquency"] = df["credit_utilization"] * df["num_delinquencies"]
    df["payment_to_income"] = df["monthly_payment"] / (df["income"] / 12 + 1)
    df["account_age_ratio"] = df["credit_history_months"] / (df["num_accounts"] + 1)
    return df


def prepare_data(df: pd.DataFrame, test_size: float = Config.TEST_SIZE,
                 random_seed: int = Config.RANDOM_SEED):
    """Split data and scale features.

    Returns X_train, X_test, y_train, y_test, scaler, feature_names.
    """
    df = engineer_features(df)
    feature_cols = [c for c in df.columns if c != "default"]
    X = df[feature_cols].values
    y = df["default"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, feature_cols


def train_lgbm(X_train: np.ndarray, y_train: np.ndarray) -> CreditRiskLGBM:
    """Train LightGBM classifier."""
    model = CreditRiskLGBM(Config.LGBM_PARAMS)
    model.fit(X_train, y_train)
    return model


def train_pytorch(X_train: np.ndarray, y_train: np.ndarray) -> PyTorchClassifier:
    """Train PyTorch neural network classifier."""
    model = PyTorchClassifier(
        input_dim=X_train.shape[1],
        hidden_dims=Config.PYTORCH_HIDDEN_DIMS,
        dropout=Config.PYTORCH_DROPOUT,
        lr=Config.PYTORCH_LR,
        epochs=Config.PYTORCH_EPOCHS,
        batch_size=Config.PYTORCH_BATCH_SIZE,
        random_seed=Config.RANDOM_SEED,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_name: str = "Model") -> dict:
    """Evaluate model with standard classification metrics.

    Returns dict with accuracy, precision, recall, f1, auc_roc.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_test, y_proba),
    }
    return metrics


def backtest(df: pd.DataFrame, n_splits: int = 3) -> list:
    """Walk-forward back-testing evaluation.

    Splits data chronologically and evaluates LightGBM on each fold.
    Returns list of metric dicts per fold.
    """
    df = engineer_features(df)
    feature_cols = [c for c in df.columns if c != "default"]
    n = len(df)
    fold_size = n // (n_splits + 1)
    results = []

    if fold_size < 10:
        # Dataset too small for walk-forward splits; use simple train/test
        n_splits = 1
        fold_size = n // 2

    for i in range(n_splits):
        train_end = fold_size * (i + 2) if n_splits > 1 else fold_size
        test_end = min(train_end + fold_size, n)

        if test_end <= train_end:
            continue

        X_train = df[feature_cols].values[:train_end]
        y_train = df["default"].values[:train_end]
        X_test = df[feature_cols].values[train_end:test_end]
        y_test = df["default"].values[train_end:test_end]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = train_lgbm(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, f"LightGBM_fold_{i+1}")
        metrics["fold"] = i + 1
        results.append(metrics)

    return results


def run_pipeline() -> dict:
    """Execute full pipeline: data gen, training, evaluation, back-testing.

    Returns dict with lgbm_metrics, pytorch_metrics, backtest_results.
    """
    # Generate data
    df = generate_synthetic_credit_data()

    # Prepare data
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)

    # Train models
    lgbm_model = train_lgbm(X_train, y_train)
    pytorch_model = train_pytorch(X_train, y_train)

    # Evaluate
    lgbm_metrics = evaluate_model(lgbm_model, X_test, y_test, "LightGBM")
    pytorch_metrics = evaluate_model(pytorch_model, X_test, y_test, "PyTorch_NN")

    # Back-test
    bt_results = backtest(df)

    return {
        "lgbm_metrics": lgbm_metrics,
        "pytorch_metrics": pytorch_metrics,
        "backtest_results": bt_results,
        "lgbm_model": lgbm_model,
        "pytorch_model": pytorch_model,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
    }
