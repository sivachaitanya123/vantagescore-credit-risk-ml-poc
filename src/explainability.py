"""SHAP-based model explainability for credit risk models.

Provides wrappers for generating global and local SHAP explanations
to support regulatory compliance and model transparency.
"""

import numpy as np

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class CreditRiskExplainer:
    """SHAP explainability wrapper for credit risk models."""

    def __init__(self, model, X_train: np.ndarray, feature_names: list = None):
        """Initialize explainer.

        Args:
            model: A CreditRiskLGBM instance (must have .model attribute).
            X_train: Training data for background distribution.
            feature_names: List of feature names.
        """
        self.feature_names = feature_names
        self.model = model

        if SHAP_AVAILABLE:
            # Use TreeExplainer for LightGBM
            self.explainer = shap.TreeExplainer(model.model)
        else:
            self.explainer = None

    def get_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values for given data.

        Returns array of shape (n_samples, n_features).
        """
        if not SHAP_AVAILABLE or self.explainer is None:
            # Return feature importances as fallback
            importances = self.model.feature_importances_
            return np.tile(importances, (X.shape[0], 1))

        shap_values = self.explainer.shap_values(X)
        # For binary classification, shap_values may be a list of 2 arrays
        if isinstance(shap_values, list):
            return shap_values[1]  # positive class
        return shap_values

    def get_feature_importance(self, X: np.ndarray, top_n: int = 10) -> list:
        """Get top-N most important features by mean absolute SHAP value.

        Returns list of (feature_name, importance) tuples sorted descending.
        """
        shap_values = self.get_shap_values(X)
        mean_abs = np.abs(shap_values).mean(axis=0)

        if self.feature_names and len(self.feature_names) == len(mean_abs):
            names = self.feature_names
        else:
            names = [f"feature_{i}" for i in range(len(mean_abs))]

        importance = sorted(zip(names, mean_abs), key=lambda x: x[1], reverse=True)
        return importance[:top_n]

    def explain_prediction(self, x: np.ndarray) -> dict:
        """Explain a single prediction.

        Args:
            x: Single sample array of shape (1, n_features) or (n_features,).

        Returns dict with base_value, shap_values, feature_contributions.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        shap_values = self.get_shap_values(x)[0]

        if self.feature_names and len(self.feature_names) == len(shap_values):
            names = self.feature_names
        else:
            names = [f"feature_{i}" for i in range(len(shap_values))]

        contributions = sorted(
            zip(names, shap_values), key=lambda x: abs(x[1]), reverse=True
        )

        base_value = None
        if SHAP_AVAILABLE and self.explainer is not None:
            base_value = float(self.explainer.expected_value)
            if isinstance(self.explainer.expected_value, (list, np.ndarray)):
                base_value = float(self.explainer.expected_value[1]) if len(self.explainer.expected_value) > 1 else float(self.explainer.expected_value[0])

        return {
            "base_value": base_value,
            "shap_values": shap_values.tolist(),
            "feature_contributions": contributions,
        }
