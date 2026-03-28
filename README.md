# Credit Risk ML Pipeline POC

A production-ready credit risk classification pipeline using PyTorch and LightGBM with SHAP-based explainability, back-testing evaluation, and automated model monitoring.

## Overview

This POC demonstrates an end-to-end ML pipeline for credit risk scoring:

- **Dual-model architecture**: LightGBM for fast gradient-boosted classification + PyTorch neural network for deep learning comparison
- **Explainability**: SHAP values for feature importance and model interpretability (regulatory compliance)
- **Back-testing**: Walk-forward validation with precision, recall, F1, and AUC-ROC evaluation
- **Monitoring**: Automated performance metrics dashboard with drift detection

## Architecture

```
Data Ingestion -> Feature Engineering -> Model Training -> Evaluation -> Monitoring
                                          |                  |
                                     LightGBM          Back-testing
                                     PyTorch NN         AUC-ROC
                                          |                  |
                                     SHAP Explainability  Dashboard
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## Running Tests

```bash
python tests/test_pipeline.py
```

## Project Structure

```
.
├── main.py                 # Entry point
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
├── src/
│   ├── pipeline.py         # Data loading, feature engineering, train/evaluate
│   ├── models.py           # LightGBM + PyTorch classifier definitions
│   ├── explainability.py   # SHAP wrapper for model interpretability
│   └── monitoring.py       # Metrics dashboard and drift detection
└── tests/
    └── test_pipeline.py    # Unit and integration tests
```

## Key Technologies

- **Python** - Core language
- **PyTorch** - Deep learning classifier
- **LightGBM** - Gradient-boosted decision tree classifier
- **SHAP** - Model explainability and feature importance
- **scikit-learn** - Preprocessing, evaluation metrics, data splitting
- **pandas / NumPy** - Data manipulation and numerical computing

## Model Details

### LightGBM Classifier
- Gradient-boosted tree model optimized for tabular credit data
- Fast training with built-in handling of categorical features
- Evaluated with AUC-ROC, precision, recall, and F1 metrics

### PyTorch Neural Network
- Fully-connected network with configurable hidden layers
- Batch normalization and dropout for regularization
- Binary cross-entropy loss with Adam optimizer

### Explainability
- SHAP TreeExplainer for LightGBM feature importance
- Global and local explanations for individual predictions
- Feature contribution analysis for regulatory compliance

## License

MIT
