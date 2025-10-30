"""A simple CART Decision Tree Regressor implemented from scratch.

This is intentionally minimal and optimized for clarity, not production use.
"""
from __future__ import annotations
from typing import Optional, List
import numpy as np


class DecisionTreeRegressor:
    def __init__(self, max_depth: int = 10, min_samples_split: int = 2, feature_indices: Optional[List[int]] = None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
        self.feature_indices = feature_indices  # if provided, restrict splits to these features

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        features = list(range(n_features)) if self.feature_indices is None else list(self.feature_indices)

        def build_node(X_sub, y_sub, depth=0):
            # stopping
            if depth >= self.max_depth or X_sub.shape[0] < self.min_samples_split or np.unique(y_sub).size == 1:
                return {"type": "leaf", "value": float(np.mean(y_sub))}

            best_mse = np.inf
            best_feat, best_thresh = None, None
            best_left_idx, best_right_idx = None, None

            for feat in features:
                col = X_sub[:, feat]
                uniq = np.unique(col)
                if uniq.size <= 1:
                    continue
                # candidate thresholds: midpoints
                threshs = (uniq[:-1] + uniq[1:]) / 2.0
                for t in threshs:
                    left_idx = col <= t
                    right_idx = ~left_idx
                    if left_idx.sum() == 0 or right_idx.sum() == 0:
                        continue
                    mse_left = np.var(y_sub[left_idx]) * left_idx.sum()
                    mse_right = np.var(y_sub[right_idx]) * right_idx.sum()
                    mse = (mse_left + mse_right) / (left_idx.sum() + right_idx.sum())
                    if mse < best_mse:
                        best_mse = mse
                        best_feat = feat
                        best_thresh = t
                        best_left_idx = left_idx
                        best_right_idx = right_idx

            if best_feat is None:
                return {"type": "leaf", "value": float(np.mean(y_sub))}

            left = build_node(X_sub[best_left_idx], y_sub[best_left_idx], depth + 1)
            right = build_node(X_sub[best_right_idx], y_sub[best_right_idx], depth + 1)
            return {"type": "node", "feature": int(best_feat), "threshold": float(best_thresh), "left": left, "right": right}

        self.tree = build_node(X, y, depth=0)
        return self

    def _predict_row(self, x_row, node):
        if node["type"] == "leaf":
            return node["value"]
        if x_row[int(node["feature"])] <= node["threshold"]:
            return self._predict_row(x_row, node["left"])
        else:
            return self._predict_row(x_row, node["right"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.tree is None:
            raise ValueError("Model not fitted")
        return np.array([self._predict_row(row, self.tree) for row in X], dtype=float)
