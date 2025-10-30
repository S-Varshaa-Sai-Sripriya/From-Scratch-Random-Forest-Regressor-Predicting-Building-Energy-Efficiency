"""Evaluation helpers: MSE, RMSE, R2 and plotting utilities."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, out_path: str | Path):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], color="red", linestyle="--")
    plt.xlabel("True")
    plt.ylabel("Predicted")
    plt.title("True vs Predicted")
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
