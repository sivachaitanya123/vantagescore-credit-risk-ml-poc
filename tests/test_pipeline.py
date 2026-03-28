"""Tests for the Credit Risk ML Pipeline.

Covers data generation, feature engineering, model training,
evaluation, back-testing, explainability, and monitoring.
"""

import sys
import os
import unittest
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import Config
from src.pipeline import (
    generate_synthetic_credit_data,
    engineer_features,
    prepare_data,
    train_lgbm,
    train_pytorch,
    evaluate_model,
    backtest,
    run_pipeline,
)
from src.models import CreditRiskLGBM, PyTorchClassifier
from src.monitoring import ModelMonitor, create_monitoring_dashboard


class TestDataGeneration(unittest.TestCase):
    """Test synthetic credit data generation."""

    def test_generates_correct_shape(self):
        df = generate_synthetic_credit_data(n_samples=100)
        self.assertEqual(len(df), 100)
        self.assertIn("default", df.columns)

    def test_target_is_binary(self):
        df = generate_synthetic_credit_data(n_samples=200)
        unique_vals = set(df["default"].unique())
        self.assertTrue(unique_vals.issubset({0, 1}))

    def test_features_present(self):
        df = generate_synthetic_credit_data(n_samples=50)
        expected = ["income", "debt_ratio", "credit_history_months", "num_accounts"]
        for col in expected:
            self.assertIn(col, df.columns)

    def test_reproducibility(self):
        df1 = generate_synthetic_credit_data(n_samples=50, random_seed=42)
        df2 = generate_synthetic_credit_data(n_samples=50, random_seed=42)
        np.testing.assert_array_equal(df1.values, df2.values)


class TestFeatureEngineering(unittest.TestCase):
    """Test feature engineering transformations."""

    def test_adds_derived_features(self):
        df = generate_synthetic_credit_data(n_samples=50)
        df_eng = engineer_features(df)
        self.assertIn("debt_to_income", df_eng.columns)
        self.assertIn("utilization_x_delinquency", df_eng.columns)
        self.assertIn("payment_to_income", df_eng.columns)
        self.assertIn("account_age_ratio", df_eng.columns)

    def test_does_not_modify_original(self):
        df = generate_synthetic_credit_data(n_samples=50)
        original_cols = set(df.columns)
        _ = engineer_features(df)
        self.assertEqual(set(df.columns), original_cols)


class TestDataPreparation(unittest.TestCase):
    """Test data splitting and scaling."""

    def test_returns_correct_types(self):
        df = generate_synthetic_credit_data(n_samples=100)
        X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
        self.assertIsInstance(X_train, np.ndarray)
        self.assertIsInstance(y_train, np.ndarray)
        self.assertIsInstance(feature_names, list)

    def test_split_sizes(self):
        df = generate_synthetic_credit_data(n_samples=100)
        X_train, X_test, y_train, y_test, _, _ = prepare_data(df, test_size=0.2)
        self.assertEqual(len(X_train) + len(X_test), 100)
        self.assertEqual(len(X_test), 20)


class TestLightGBMModel(unittest.TestCase):
    """Test LightGBM classifier."""

    def setUp(self):
        df = generate_synthetic_credit_data(n_samples=300)
        self.X_train, self.X_test, self.y_train, self.y_test, _, _ = prepare_data(df)

    def test_train_and_predict(self):
        model = train_lgbm(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        self.assertEqual(len(preds), len(self.X_test))
        self.assertTrue(set(preds).issubset({0, 1}))

    def test_predict_proba(self):
        model = train_lgbm(self.X_train, self.y_train)
        proba = model.predict_proba(self.X_test)
        self.assertEqual(proba.shape[1], 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_feature_importances(self):
        model = train_lgbm(self.X_train, self.y_train)
        importances = model.feature_importances_
        self.assertEqual(len(importances), self.X_train.shape[1])


class TestPyTorchModel(unittest.TestCase):
    """Test PyTorch neural network classifier."""

    def setUp(self):
        df = generate_synthetic_credit_data(n_samples=100)
        self.X_train, self.X_test, self.y_train, self.y_test, _, _ = prepare_data(df)

    def test_train_and_predict(self):
        from src.models import PyTorchClassifier
        model = PyTorchClassifier(
            input_dim=self.X_train.shape[1], hidden_dims=[16, 8],
            dropout=0.1, lr=0.01, epochs=3, batch_size=32, random_seed=42
        )
        model.fit(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        self.assertEqual(len(preds), len(self.X_test))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))

    def test_predict_proba_sums_to_one(self):
        from src.models import PyTorchClassifier
        model = PyTorchClassifier(
            input_dim=self.X_train.shape[1], hidden_dims=[16, 8],
            dropout=0.1, lr=0.01, epochs=3, batch_size=32, random_seed=42
        )
        model.fit(self.X_train, self.y_train)
        proba = model.predict_proba(self.X_test)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


class TestEvaluation(unittest.TestCase):
    """Test model evaluation metrics."""

    def test_evaluate_returns_all_metrics(self):
        df = generate_synthetic_credit_data(n_samples=200)
        X_train, X_test, y_train, y_test, _, _ = prepare_data(df)
        model = train_lgbm(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, "test_model")
        for key in ["accuracy", "precision", "recall", "f1", "auc_roc"]:
            self.assertIn(key, metrics)
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)


class TestBacktest(unittest.TestCase):
    """Test walk-forward back-testing."""

    def test_backtest_returns_results(self):
        df = generate_synthetic_credit_data(n_samples=200)
        results = backtest(df, n_splits=2)
        self.assertGreaterEqual(len(results), 1)
        for r in results:
            self.assertIn("auc_roc", r)
            self.assertIn("fold", r)


class TestMonitoring(unittest.TestCase):
    """Test model monitoring."""

    def test_log_and_summary(self):
        monitor = ModelMonitor("test_model")
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.4, 0.8])
        monitor.log_metrics(y_true, y_pred, y_proba, "t1")
        summary = monitor.get_summary()
        self.assertEqual(summary["total_evaluations"], 1)
        self.assertIn("latest_metrics", summary)

    def test_drift_detection(self):
        monitor = ModelMonitor("test_model", drift_threshold=0.01)
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred1 = np.array([0, 1, 0, 1, 1])
        y_pred2 = np.array([1, 0, 1, 0, 0])
        monitor.log_metrics(y_true, y_pred1, timestamp="t1")
        monitor.log_metrics(y_true, y_pred2, timestamp="t2")
        drift = monitor.detect_drift()
        self.assertTrue(drift["drift_detected"])

    def test_dashboard_generation(self):
        results = {
            "lgbm_metrics": {"accuracy": 0.85, "precision": 0.80, "recall": 0.75, "f1": 0.77, "auc_roc": 0.90},
            "pytorch_metrics": {"accuracy": 0.82, "precision": 0.78, "recall": 0.72, "f1": 0.75, "auc_roc": 0.88},
            "backtest_results": [{"fold": 1, "auc_roc": 0.88, "f1": 0.76}],
        }
        dashboard = create_monitoring_dashboard(results)
        self.assertIn("LightGBM", dashboard)
        self.assertIn("PyTorch", dashboard)


class TestFullPipeline(unittest.TestCase):
    """Integration test for the full pipeline (LightGBM only for speed)."""

    def test_run_lgbm_pipeline(self):
        """Test core pipeline with LightGBM only (PyTorch tested separately)."""
        df = generate_synthetic_credit_data(n_samples=200)
        X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
        lgbm_model = train_lgbm(X_train, y_train)
        metrics = evaluate_model(lgbm_model, X_test, y_test, "LightGBM")
        self.assertIn("auc_roc", metrics)
        self.assertGreater(metrics["accuracy"], 0.0)
        bt_results = backtest(df, n_splits=2)
        self.assertGreaterEqual(len(bt_results), 1)


if __name__ == "__main__":
    unittest.main()
