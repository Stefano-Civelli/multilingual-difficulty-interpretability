"""Regression probe training, prediction, and metric utilities."""

from dataclasses import dataclass
from typing import Callable, Dict

import joblib
import numpy as np
from sklearn.base import RegressorMixin
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr


@dataclass
class LayerProbeResult:
    layer: int
    metrics: Dict[str, float]
    regressor_name: str
    model: RegressorMixin


@dataclass
class ProbePredictions:
    y_train: np.ndarray | None
    y_val: np.ndarray | None
    train_preds_by_layer: Dict[int, np.ndarray]
    val_preds_by_layer: Dict[int, np.ndarray]


ProbeTrainingOutput = tuple[
    Dict[int, LayerProbeResult],
    Dict[int, LayerProbeResult],
    ProbePredictions,
]


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute a set of regression metrics used for probe evaluation."""
    spearman_corr, _ = spearmanr(y_true, y_pred)
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "spearman": float(spearman_corr),
    }


def _train_layer_probes_with_factory(
    layer_activations: Dict[int, np.ndarray],
    labels: np.ndarray,
    model_factory: Callable[[], RegressorMixin],
    regressor_name: str,
    test_size: float = 0.3,
    random_state: int | None = 0,
) -> ProbeTrainingOutput:
    """
    Train one linear probe per layer using the provided regressor factory.

    Args:
        layer_activations: dict[layer] -> np.array of shape (N, d_model)
        labels: np.array of shape (N,), difficulty labels
        model_factory: zero-arg callable returning an sklearn regressor
        regressor_name: human-readable name for the regressor
        test_size: held-out validation fraction
        random_state: RNG seed for train/val split

    Returns:
        Tuple containing train/validation results and the predictions/labels
        needed for downstream plotting.
    """
    labels = np.asarray(labels, dtype=np.float32).reshape(-1)
    train_results: Dict[int, LayerProbeResult] = {}
    val_results: Dict[int, LayerProbeResult] = {}

    train_preds_by_layer: Dict[int, np.ndarray] = {}
    val_preds_by_layer: Dict[int, np.ndarray] = {}
    y_train_ref: np.ndarray | None = None
    y_val_ref: np.ndarray | None = None

    for layer, X in layer_activations.items():
        X = np.asarray(X, dtype=np.float32)

        X_train, X_val, y_train, y_val = train_test_split(
            X, labels, test_size=test_size, random_state=random_state
        )

        model = model_factory()
        model.fit(X_train, y_train)

        preds_train = model.predict(X_train)
        preds_val = model.predict(X_val)

        train_metrics = compute_regression_metrics(y_train, preds_train)
        val_metrics = compute_regression_metrics(y_val, preds_val)

        train_results[layer] = LayerProbeResult(
            layer=layer,
            metrics=train_metrics,
            regressor_name=regressor_name,
            model=model,
        )
        val_results[layer] = LayerProbeResult(
            layer=layer,
            metrics=val_metrics,
            regressor_name=regressor_name,
            model=model,
        )

        # store predictions for plotting
        train_preds_by_layer[layer] = preds_train
        val_preds_by_layer[layer] = preds_val

        # Keep one reference copy of labels
        if y_train_ref is None:
            y_train_ref = y_train
            y_val_ref = y_val

    predictions = ProbePredictions(
        y_train=y_train_ref,
        y_val=y_val_ref,
        train_preds_by_layer=train_preds_by_layer,
        val_preds_by_layer=val_preds_by_layer,
    )

    return train_results, val_results, predictions



def train_ridge_layer_probes(
    layer_activations: Dict[int, np.ndarray],
    labels: np.ndarray,
    alpha: float = 1.0,
    test_size: float = 0.2,
    random_state: int | None = 0,
) -> ProbeTrainingOutput:
    """Train Ridge regression probes for every layer."""
    return _train_layer_probes_with_factory(
        layer_activations,
        labels,
        model_factory=lambda: Ridge(alpha=alpha),
        regressor_name="ridge",
        test_size=test_size,
        random_state=random_state,
    )


def train_lasso_layer_probes(
    layer_activations: Dict[int, np.ndarray],
    labels: np.ndarray,
    alpha: float = 1.0,
    test_size: float = 0.2,
    random_state: int | None = 0,
) -> ProbeTrainingOutput:
    """Train Lasso regression probes for every layer."""
    return _train_layer_probes_with_factory(
        layer_activations,
        labels,
        model_factory=lambda: Lasso(alpha=alpha, random_state=random_state),
        regressor_name="lasso",
        test_size=test_size,
        random_state=random_state,
    )


def train_elasticnet_layer_probes(
    layer_activations: Dict[int, np.ndarray],
    labels: np.ndarray,
    alpha: float = 1.0,
    l1_ratio: float = 0.5,
    test_size: float = 0.2,
    random_state: int | None = 0,
) -> ProbeTrainingOutput:
    """Train ElasticNet regression probes for every layer."""
    return _train_layer_probes_with_factory(
        layer_activations,
        labels,
        model_factory=lambda: ElasticNet(
            alpha=alpha, l1_ratio=l1_ratio, random_state=random_state
        ),
        regressor_name="elasticnet",
        test_size=test_size,
        random_state=random_state,
    )


def train_linear_layer_probes(
    layer_activations: Dict[int, np.ndarray],
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int | None = 0,
) -> ProbeTrainingOutput:
    """Train ordinary least squares regression probes for every layer."""
    return _train_layer_probes_with_factory(
        layer_activations,
        labels,
        model_factory=LinearRegression,
        regressor_name="linear",
        test_size=test_size,
        random_state=random_state,
    )


def save_layer_probes(results: Dict[int, LayerProbeResult], path: str) -> None:
    joblib.dump(results, path)


def load_layer_probes(path: str) -> Dict[int, LayerProbeResult]:
    loaded = joblib.load(path)
    return loaded
