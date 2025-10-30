"""Random Forest regressor implemented from scratch using the DecisionTreeRegressor.

This implementation uses bootstrap sampling and feature subsetting per tree.
"""
from __future__ import annotations
from typing import Optional, List
import numpy as np
from energyefficiency.model.tree import DecisionTreeRegressor


class RandomForestRegressor:
    def __init__(self, n_estimators: int = 10, max_depth: int = 10, min_samples_split: int = 2, max_features: Optional[int] = None, random_state: Optional[int] = None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees: List[DecisionTreeRegressor] = []
        self.feature_subsets: List[List[int]] = []
        self._bootstrap_indices: List[np.ndarray] = []
        self.rng = np.random.default_rng(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        max_feats = self.max_features or int(np.sqrt(n_features))
        self.trees = []
        self.feature_subsets = []
        self._bootstrap_indices = []
        for i in range(self.n_estimators):
            # bootstrap sample
            idxs = self.rng.integers(0, n_samples, size=n_samples)
            X_sample = X[idxs]
            y_sample = y[idxs]
            # feature subset for this tree
            feats = list(self.rng.choice(n_features, size=max_feats, replace=False))
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split, feature_indices=feats)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
            self.feature_subsets.append(feats)
            self._bootstrap_indices.append(idxs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.trees:
            raise ValueError("RandomForest not fitted")
        preds = np.vstack([t.predict(X) for t in self.trees])
        return preds.mean(axis=0)

    def oob_score(self, X: np.ndarray, y: np.ndarray) -> float:
        # compute OOB predictions: for each sample average predictions from trees that did NOT include it
        n_samples = X.shape[0]
        oob_preds = np.zeros(n_samples, dtype=float)
        counts = np.zeros(n_samples, dtype=int)
        for tree, idxs in zip(self.trees, self._bootstrap_indices):
            included = np.zeros(n_samples, dtype=bool)
            included[idxs] = True
            oob_idx = ~included
            if oob_idx.sum() == 0:
                continue
            preds = tree.predict(X[oob_idx])
            oob_preds[oob_idx] += preds
            counts[oob_idx] += 1
        mask = counts > 0
        if mask.sum() == 0:
            return float('nan')
        final_preds = np.zeros(n_samples, dtype=float)
        final_preds[mask] = oob_preds[mask] / counts[mask]
        # compute MSE only on OOB-available samples
        mse = np.mean((y[mask] - final_preds[mask]) ** 2)
        return mse
