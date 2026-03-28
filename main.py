"""Credit Risk ML Pipeline - Entry Point.

Runs the full pipeline: data generation, feature engineering,
model training (LightGBM + PyTorch), evaluation, back-testing,
explainability analysis, and monitoring dashboard.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import run_pipeline
from src.explainability import CreditRiskExplainer
from src.monitoring import ModelMonitor, create_monitoring_dashboard


def main():
    print("Starting Credit Risk ML Pipeline...\n")

    # Run full pipeline
    results = run_pipeline()

    # Print monitoring dashboard
    dashboard = create_monitoring_dashboard(results)
    print(dashboard)

    # Explainability analysis
    lgbm_model = results["lgbm_model"]
    X_train = results["X_train"]
    X_test = results["X_test"]
    feature_names = results["feature_names"]

    explainer = CreditRiskExplainer(lgbm_model, X_train, feature_names)
    top_features = explainer.get_feature_importance(X_test, top_n=10)

    print("\n[SHAP Feature Importance - Top 10]")
    for name, importance in top_features:
        print(f"  {name:>30}: {importance:.4f}")

    # Explain a single prediction
    sample = X_test[0:1]
    explanation = explainer.explain_prediction(sample)
    print(f"\n[Single Prediction Explanation]")
    print(f"  Base value: {explanation['base_value']}")
    print(f"  Top contributors:")
    for name, val in explanation["feature_contributions"][:5]:
        direction = "+" if val > 0 else ""
        print(f"    {name:>30}: {direction}{val:.4f}")

    # Monitoring
    monitor = ModelMonitor("LightGBM", drift_threshold=0.05)
    y_pred = lgbm_model.predict(X_test)
    y_proba = lgbm_model.predict_proba(X_test)[:, 1]
    monitor.log_metrics(results["y_test"], y_pred, y_proba, "baseline")
    monitor.log_metrics(results["y_test"], y_pred, y_proba, "current")
    summary = monitor.get_summary()
    print(f"\n[Monitor Summary]")
    print(f"  Total evaluations: {summary['total_evaluations']}")
    print(f"  Drift detected: {summary['drift_analysis']['drift_detected']}")

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
