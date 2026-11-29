"""Reference (naive) predictors.

naive_predict   -- pure Python: tree by tree, sample by sample, node by node.
                   This is the correctness oracle and the speed baseline.
reference_predict -- numpy, still tree-by-tree / level-by-level in float64,
                   used to bitwise-check the full batch where the pure
                   Python loop would take hours.
"""
from __future__ import annotations

import numpy as np

from .model import Ensemble, MAX_CAT


def _traverse_one(tree, xrow):
    node = 0
    while tree.feature[node] >= 0:
        x = xrow[tree.feature[node]]
        if tree.is_categorical[node]:
            if x != x or x < 0 or x >= MAX_CAT or x != int(x):  # NaN/invalid
                node = tree.left[node] if tree.default_left[node] else tree.right[node]
            elif (int(tree.cat_mask[node]) >> int(x)) & 1:
                node = tree.left[node]
            else:
                node = tree.right[node]
        else:
            if x != x:  # NaN
                if tree.nan_to_zero[node]:
                    x = 0.0
                else:
                    node = tree.left[node] if tree.default_left[node] else tree.right[node]
                    continue
            if tree.leq:
                node = tree.left[node] if x <= tree.threshold[node] else tree.right[node]
            else:
                node = tree.left[node] if x < tree.threshold[node] else tree.right[node]
    return node


def naive_predict(ens: Ensemble, X, n_trees=None):
    """Margins, summed tree-by-tree in float64 (same order as the engine)."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    scores = np.tile(ens.base_score, (n, 1))
    trees = ens.trees if n_trees is None else ens.trees[:n_trees]
    cols = ens.target_cols if n_trees is None else ens.target_cols[:n_trees]
    for tree, tc in zip(trees, cols):
        for i in range(n):
            leaf = _traverse_one(tree, X[i])
            scores[i, list(tc)] += tree.value[leaf]
    return scores


def reference_predict(ens: Ensemble, X, n_trees=None):
    """numpy traversal, one tree at a time, float64, unquantised thresholds."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    scores = np.tile(ens.base_score, (n, 1))
    trees = ens.trees if n_trees is None else ens.trees[:n_trees]
    cols = ens.target_cols if n_trees is None else ens.target_cols[:n_trees]
    rows = np.arange(n)
    for tree, tc in zip(trees, cols):
        idx = np.zeros(n, dtype=np.int64)
        for _ in range(tree.depth() + 1):
            f = tree.feature[idx]
            active = f >= 0
            if not active.any():
                break
            fc = np.where(active, f, 0)
            x = X[rows, fc]
            isnan = np.isnan(x)
            if isnan.any():
                nz = tree.nan_to_zero[idx]
                x = np.where(isnan & nz, 0.0, x)
                isnan = isnan & ~nz
            is_cat = tree.is_categorical[idx]
            with np.errstate(invalid="ignore"):
                xi = np.where(isnan, -1, np.floor(x)).astype(np.int64)
            in_set = np.zeros(n, dtype=bool)
            ok = (xi >= 0) & (xi < MAX_CAT)
            in_set[ok] = ((tree.cat_mask[idx][ok] >> xi[ok].astype(np.uint64))
                          & np.uint64(1)).astype(bool)
            if tree.leq:
                num_left = x <= tree.threshold[idx]
            else:
                num_left = x < tree.threshold[idx]
            go_left = np.where(
                is_cat,
                np.where(ok, in_set, tree.default_left[idx]),
                np.where(isnan, tree.default_left[idx], num_left))
            nxt = np.where(go_left, tree.left[idx], tree.right[idx])
            idx = np.where(active, nxt, idx)
        scores[:, list(tc)] += tree.value[idx]
    return scores
