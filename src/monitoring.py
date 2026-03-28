"""Model monitoring and metrics dashboard for production deployment.

Provides performance tracking, drift detection, and summary reporting
for deployed credit risk models.
"""

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from datetime import datetime


class ModelMonitor:
    """Monitor model performance metrics over time."""

    def __init__(self, model_name: str, drift_threshold: float = 0.05):
        self.model_name = model_name
        self.drift_threshold = drift_threshold
        self.metrics_history = []

    def log_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray = None, timestamp: str = None) -> dict:
        """Log evaluation metrics for a batch of predictions.

        Returns the computed metrics dict.
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()

        metrics = {
            "timestamp": timestamp,
            "model": self.model_name,
            "n_samples": len(y_true),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "default_rate": float(y_true.mean()),
            "predicted_default_rate": float(y_pred.mean()),
        }

        if y_proba is not None:
            metrics["auc_roc"] = float(roc_auc_score(y_true, y_proba))

        self.metrics_history.append(metrics)
        return metrics

    def detect_drift(self) -> dict:
        """Detect performance drift by comparing recent vs baseline metrics.

        Compares the latest logged metrics against the first (baseline).
        Returns drift analysis dict.
        """
        if len(self.metrics_history) < 2:
            return {"drift_detected": False, "message": "Insufficient history for drift detection"}

        baseline = self.metrics_history[0]
        latest = self.metrics_history[-1]

        drift_metrics = {}
        drift_detected = False
        tracked = ["accuracy", "precision", "recall", "f1"]

        for metric in tracked:
            if metric in baseline and metric in latest:
                delta = latest[metric] - baseline[metric]
                drift_metrics[metric] = {
                    "baseline": baseline[metric],
                    "latest": latest[metric],
                    "delta": delta,
                    "drifted": abs(delta) > self.drift_threshold,
                }
                if abs(delta) > self.drift_threshold:
                    drift_detected = True

        # Check prediction distribution shift
        if "default_rate" in baseline and "predicted_default_rate" in latest:
            rate_delta = abs(latest["predicted_default_rate"] - baseline["default_rate"])
            drift_metrics["prediction_distribution"] = {
                "baseline_default_rate": baseline["default_rate"],
                "latest_predicted_rate": latest["predicted_default_rate"],
                "delta": rate_delta,
                "drifted": rate_delta > self.drift_threshold,
            }
            if rate_delta > self.drift_threshold:
                drift_detected = True

        return {
            "drift_detected": drift_detected,
            "threshold": self.drift_threshold,
            "metrics": drift_metrics,
        }

    def get_summary(self) -> dict:
        """Get summary of all logged metrics.

        Returns dict with model info, total evaluations, latest metrics,
        and drift status.
        """
        if not self.metrics_history:
            return {"model": self.model_name, "status": "No metrics logged"}

        latest = self.metrics_history[-1]
        drift = self.detect_drift()

        return {
            "model": self.model_name,
            "total_evaluations": len(self.metrics_history),
            "latest_metrics": latest,
            "drift_analysis": drift,
        }


def create_monitoring_dashboard(results: dict) -> str:
    """Generate a text-based monitoring dashboard from pipeline results.

    Args:
        results: Dict from run_pipeline() containing metrics and models.

    Returns formatted dashboard string.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("  CREDIT RISK ML PIPELINE - MONITORING DASHBOARD")
    lines.append("=" * 60)

    # LightGBM metrics
    lgbm = results.get("lgbm_metrics", {})
    lines.append("\n[LightGBM Classifier]")
    for k in ["accuracy", "precision", "recall", "f1", "auc_roc"]:
        if k in lgbm:
            lines.append(f"  {k:>12}: {lgbm[k]:.4f}")

    # PyTorch metrics
    pytorch = results.get("pytorch_metrics", {})
    lines.append("\n[PyTorch Neural Network]")
    for k in ["accuracy", "precision", "recall", "f1", "auc_roc"]:
        if k in pytorch:
            lines.append(f"  {k:>12}: {pytorch[k]:.4f}")

    # Back-testing
    bt = results.get("backtest_results", [])
    if bt:
        lines.append("\n[Back-Testing Results]")
        for fold in bt:
            lines.append(f"  Fold {fold.get('fold', '?')}: AUC={fold.get('auc_roc', 0):.4f}  F1={fold.get('f1', 0):.4f}")

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)
