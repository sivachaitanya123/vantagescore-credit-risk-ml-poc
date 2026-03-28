"""Configuration settings for the Credit Risk ML Pipeline."""

import os


class Config:
    """Pipeline configuration."""

    # Random seed for reproducibility
    RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

    # Data settings
    TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
    VALIDATION_SIZE = 0.15

    # Synthetic dataset settings
    N_SAMPLES = 200
    N_FEATURES = 15

    # LightGBM hyperparameters
    LGBM_PARAMS = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "n_estimators": 100,
        "random_state": RANDOM_SEED,
    }

    # PyTorch hyperparameters
    PYTORCH_HIDDEN_DIMS = [32, 16]
    PYTORCH_DROPOUT = 0.3
    PYTORCH_LR = 0.001
    PYTORCH_EPOCHS = 5
    PYTORCH_BATCH_SIZE = 64

    # Monitoring
    DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.05"))

    # SHAP
    SHAP_MAX_DISPLAY = 10
