"""Tree / ensemble data structures (uncompiled, float64, node-array form).

A tree is stored as parallel arrays indexed by node id (0 = root).
Leaves have feature == -1.  Each leaf carries an out_dim-wide value vector
(multi-output leaves: one tree can score all classes at once).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import numpy as np

MAX_CAT = 64  # categorical splits are stored as a uint64 bitmask


@dataclass
class Tree:
    feature: np.ndarray        # int32  (n_nodes,)  -1 for leaf
    threshold: np.ndarray      # float64 (n_nodes,) numeric split threshold
    left: np.ndarray           # int32  (n_nodes,)  -1 if none
    right: np.ndarray          # int32  (n_nodes,)
    default_left: np.ndarray   # bool   (n_nodes,)  missing -> left?
    is_categorical: np.ndarray  # bool  (n_nodes,)
    cat_mask: np.ndarray       # uint64 (n_nodes,)  bit c set => category c goes left
    value: np.ndarray          # float64 (n_nodes, out_dim) leaf values
    leq: bool = False          # True: `x <= thr` (LightGBM); False: `x < thr`
    nan_to_zero: np.ndarray = None  # bool (n_nodes,): NaN compares as 0.0

    def __post_init__(self):
        if self.nan_to_zero is None:
            self.nan_to_zero = np.zeros(len(self.feature), dtype=bool)

    # ---------------- introspection ----------------
    @property
    def n_nodes(self) -> int:
        return len(self.feature)

    @property
    def out_dim(self) -> int:
        return self.value.shape[1]

    def depth(self) -> int:
        """Longest root->leaf path length (in edges)."""
        depth = 0
        stack = [(0, 0)]
        while stack:
            node, d = stack.pop()
            depth = max(depth, d)
            if self.feature[node] >= 0:
                stack.append((int(self.left[node]), d + 1))
                stack.append((int(self.right[node]), d + 1))
        return depth

    def n_leaves(self) -> int:
        return int(np.sum(self.feature < 0))

    def fill_ratio(self) -> float:
        """node_count / perfect-tree node count for its depth."""
        d = self.depth()
        return self.n_nodes / (2 ** (d + 1) - 1)

    def array_bytes(self) -> int:
        return (self.feature.nbytes + self.threshold.nbytes + self.left.nbytes
                + self.right.nbytes + self.default_left.nbytes
                + self.is_categorical.nbytes + self.cat_mask.nbytes
                + self.nan_to_zero.nbytes + self.value.nbytes)


@dataclass
class Ensemble:
    trees: list
    objective: str                       # 'regression' | 'binary' | 'multiclass'
    out_dim: int                         # 1 for reg/binary, K for multiclass
    base_score: np.ndarray               # float64 (out_dim,) initial margin
    # target_cols[t] lists which score columns tree t writes to
    # (own trainer: all columns; xgboost multiclass import: a single column)
    target_cols: list = field(default_factory=list)
    feature_names: list = field(default_factory=list)
    cat_features: tuple = ()
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.base_score = np.asarray(self.base_score, dtype=np.float64).reshape(-1)
        if not self.target_cols:
            self.target_cols = [tuple(range(self.out_dim))] * len(self.trees)
        self.target_cols = [tuple(c) for c in self.target_cols]

    # ---------------- io ----------------
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=4)

    @staticmethod
    def load(path: str) -> "Ensemble":
        with open(path, "rb") as f:
            return pickle.load(f)

    # ---------------- introspection ----------------
    def stats(self) -> dict:
        depths = [t.depth() for t in self.trees]
        nodes = [t.n_nodes for t in self.trees]
        return {
            "n_trees": len(self.trees),
            "objective": self.objective,
            "out_dim": self.out_dim,
            "depth_min": int(min(depths)), "depth_max": int(max(depths)),
            "depth_mean": float(np.mean(depths)),
            "nodes_total": int(sum(nodes)),
            "array_bytes": int(sum(t.array_bytes() for t in self.trees)),
        }
