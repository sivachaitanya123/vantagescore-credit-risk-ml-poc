"""Model definitions for credit risk classification.

Provides LightGBM gradient-boosted tree classifier and PyTorch neural network
classifier for credit risk scoring.
"""

import numpy as np
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier


class CreditRiskLGBM:
    """LightGBM-based credit risk classifier."""

    def __init__(self, params: dict):
        self.model = LGBMClassifier(**params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the LightGBM model."""
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate binary predictions."""
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Generate probability predictions."""
        return self.model.predict_proba(X)

    @property
    def feature_importances_(self):
        """Return feature importances from the trained model."""
        return self.model.feature_importances_


class CreditRiskNN(nn.Module):
    """PyTorch neural network for credit risk classification."""

    def __init__(self, input_dim: int, hidden_dims: list, dropout: float = 0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x).squeeze(-1)


class PyTorchClassifier:
    """Wrapper around CreditRiskNN for scikit-learn-style interface."""

    def __init__(self, input_dim: int, hidden_dims: list, dropout: float = 0.3,
                 lr: float = 0.001, epochs: int = 50, batch_size: int = 64,
                 random_seed: int = 42):
        torch.manual_seed(random_seed)
        self.model = CreditRiskNN(input_dim, hidden_dims, dropout)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = torch.device("cpu")
        self.model.to(self.device)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the PyTorch model."""
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.BCELoss()

        X_t = torch.FloatTensor(X_train).to(self.device)
        y_t = torch.FloatTensor(y_train).to(self.device)

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        for _ in range(self.epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                preds = self.model(batch_X)
                loss = criterion(preds, batch_y)
                loss.backward()
                optimizer.step()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate binary predictions."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Generate probability predictions."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            proba = self.model(X_t).cpu().numpy()
        return np.column_stack([1 - proba, proba])
