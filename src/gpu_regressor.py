"""Torch-backed ridge regressor for GPU-accelerated probe fitting."""

import torch


class TorchRidge:
    def __init__(self, alpha=1.0, device=None):
        self.alpha = alpha
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        # Convert to tensor if not already
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        else:
            X = X.to(self.device).float()

        if not isinstance(y, torch.Tensor):
            y = torch.tensor(y, dtype=torch.float32, device=self.device)
        else:
            y = y.to(self.device).float()

        n_samples, n_features = X.shape

        # Center data
        self.X_mean_ = X.mean(dim=0)
        self.y_mean_ = y.mean()
        X_centered = X - self.X_mean_
        y_centered = y - self.y_mean_

        # Ridge Closed Form
        XT_X = X_centered.T @ X_centered
        XT_y = X_centered.T @ y_centered

        # Optimization 1: In-place Regularization
        # Add alpha to the diagonal of XT_X in-place
        I = torch.eye(n_features, device=self.device)
        XT_X.add_(I, alpha=self.alpha)

        # Optimization 2: Cholesky Solve
        # Much faster/stable for Positive Definite matrices
        try:
            L = torch.linalg.cholesky(XT_X)
            self.coef_ = torch.cholesky_solve(XT_y.unsqueeze(1), L).squeeze()
        except RuntimeError:
            # Fallback if Cholesky fails (rare)
            self.coef_ = torch.linalg.solve(XT_X, XT_y)

        self.intercept_ = self.y_mean_ - self.X_mean_ @ self.coef_

        return self

    def predict(self, X):
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        else:
            X = X.to(self.device).float()

        pred = X @ self.coef_ + self.intercept_
        return pred.cpu().numpy()
