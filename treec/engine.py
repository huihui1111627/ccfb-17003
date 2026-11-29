"""Batch inference over a CompiledModel (numpy-vectorised over samples)."""
from __future__ import annotations

import numpy as np

from .compiler import CompiledModel, CompiledTree, STRAT_DENSE
from .model import MAX_CAT


def _traverse(X: np.ndarray, ct: CompiledTree, want_paths: bool = False,
              xf: np.ndarray | None = None, rowbase: np.ndarray | None = None):
    """Return (leaf_slot_per_sample, paths).  paths: list of slot arrays per
    level (including the root) when want_paths.

    xf/rowbase: precomputed X.reshape(-1) and row_offsets (arange(n)*n_cols)
    so the per-level feature fetch is a single-array gather (much faster
    than two-array fancy indexing)."""
    n = X.shape[0]
    if xf is None:
        xf = np.ascontiguousarray(X).reshape(-1)
        rowbase = np.arange(n, dtype=np.int64) * X.shape[1]
    idx = np.zeros(n, dtype=np.int64)
    paths = [idx.copy()] if want_paths else None
    dense = ct.strategy == STRAT_DENSE
    lean = not ct.has_cat and not ct.nan_to_zero.any()

    if lean:
        thr = ct.thr
        dflt = ct.default_left
        feat = ct.feat
        left, right = (None, None) if dense else (ct.left, ct.right)
        leq = ct.leq
        perfect = ct.perfect
        for _ in range(ct.depth):
            f = feat[idx]
            x = xf[rowbase + np.maximum(f, 0)]
            gl = x <= thr[idx] if leq else x < thr[idx]
            nan = x != x                       # NaN check (rare branch)
            if nan.any():
                gl = np.where(nan, dflt[idx], gl)
            if dense:
                nxt = 2 * idx + 1 + ~gl
            else:
                nxt = np.where(gl, left[idx], right[idx])
            if perfect:
                idx = nxt
            else:
                active = f >= 0
                if not dense and not active.any():
                    break
                idx = np.where(active, nxt, idx)
            if want_paths:
                paths.append(idx.copy())
        return idx, paths

    # general path (categorical splits / NaN-as-zero nodes)
    for _ in range(ct.depth):
        f = ct.feat[idx]
        active = f >= 0
        if not dense and not active.any():
            break
        fc = np.where(active, f, 0)
        x = xf[rowbase + fc]
        isnan = np.isnan(x)
        if isnan.any():
            nz = ct.nan_to_zero[idx]
            x = np.where(isnan & nz, 0.0, x)   # LightGBM missing_type=Zero
            isnan = isnan & ~nz
        if ct.leq:
            go_left = x <= ct.thr[idx]
        else:
            go_left = x < ct.thr[idx]          # numeric rule (False for NaN)
        if ct.has_cat:
            is_cat = ct.is_cat[idx]
            if is_cat.any():
                with np.errstate(invalid="ignore"):
                    xi = np.where(isnan, -1, np.floor(x)).astype(np.int64)
                ok = (xi >= 0) & (xi < MAX_CAT)
                xc = np.where(ok, xi, 0).astype(np.uint64)
                in_set = ((ct.cat_mask[idx] >> xc) & np.uint64(1)).astype(bool)
                cat_left = np.where(ok, in_set, ct.default_left[idx])
                go_left = np.where(is_cat, cat_left, go_left)
                isnan = isnan & ~is_cat     # cat nodes already handled NaN
        if isnan.any():
            go_left = np.where(isnan, ct.default_left[idx], go_left)
        if dense:
            nxt = 2 * idx + 1 + (~go_left)
        else:
            nxt = np.where(go_left, ct.left[idx], ct.right[idx])
        idx = np.where(active, nxt, idx)
        if want_paths:
            paths.append(idx.copy())
    return idx, paths


BLOCK = 32768  # rows per cache-resident block during batch prediction


def predict(cm: CompiledModel, X, n_trees: int | None = None,
            return_paths: bool = False, block: int = BLOCK):
    """Margins, shape (n, out_dim).  n_trees truncates to the first trees
    (speed/accuracy trade-off).  return_paths also yields, per tree, the
    slot sequence each sample visited.

    Rows are processed in cache-resident blocks; each sample still accumulates
    tree outputs in tree order, so results are bit-identical to the naive
    per-sample traversal."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    n = X.shape[0]
    scores = np.tile(cm.base_score, (n, 1))
    trees = cm.trees if n_trees is None else cm.trees[:n_trees]
    if return_paths:
        all_paths = []
        for ct in trees:
            leaf, paths = _traverse(X, ct, want_paths=True)
            if ct.cols == tuple(range(cm.out_dim)):
                scores += ct.value[leaf]
            else:
                scores[:, list(ct.cols)] += ct.value[leaf]
            all_paths.append(paths)
        return scores, all_paths
    full_cols = tuple(range(cm.out_dim))
    ncols = X.shape[1]
    for s in range(0, n, block):
        e = min(s + block, n)
        Xb = np.ascontiguousarray(X[s:e])
        xf = Xb.reshape(-1)
        rowbase = np.arange(e - s, dtype=np.int64) * ncols
        sc = scores[s:e]
        for ct in trees:
            leaf, _ = _traverse(Xb, ct, xf=xf, rowbase=rowbase)
            if ct.cols == full_cols:
                sc += ct.value[leaf]
            else:
                sc[:, list(ct.cols)] += ct.value[leaf]
    return scores


def predict_proba(cm: CompiledModel, X, n_trees: int | None = None):
    m = predict(cm, X, n_trees=n_trees)
    if cm.objective == "binary":
        p = 1.0 / (1.0 + np.exp(-m[:, 0]))
        return np.column_stack([1 - p, p])
    if cm.objective == "multiclass":
        z = m - m.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    return m
