"""A small exact-greedy gradient boosting trainer.

Supports: regression (squared loss), binary (logistic), multiclass (softmax
with multi-output leaves), missing values (per-node learned default
direction) and categorical features (subset splits found by ordering
categories on mean gradient, LightGBM-style).

Not meant to compete with real libraries -- it exists so the inference
compiler can be exercised end to end on self-made data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Ensemble, Tree, MAX_CAT

_EPS = 1e-12


@dataclass
class TrainParams:
    n_trees: int = 100
    max_depth: int = 6
    lr: float = 0.1
    lam: float = 1.0            # L2 on leaf weights
    min_child_hess: float = 1.0
    min_child_count: int = 10
    min_gain: float = 1e-9
    seed: int = 0


# ---------------------------------------------------------------- objectives
def _init_base(y, objective, n_classes):
    if objective == "regression":
        return np.array([float(np.mean(y))])
    if objective == "binary":
        p = min(max(float(np.mean(y)), 1e-6), 1 - 1e-6)
        return np.array([np.log(p / (1 - p))])
    # multiclass
    cnt = np.bincount(y.astype(np.int64), minlength=n_classes).astype(np.float64)
    p = np.maximum(cnt / max(cnt.sum(), 1.0), 1e-6)
    return np.log(p)


def _grad_hess(margin, y, objective, n_classes):
    """margin: (n, out_dim).  Returns G, H of same shape."""
    if objective == "regression":
        return margin - y.reshape(-1, 1), np.ones_like(margin)
    if objective == "binary":
        p = 1.0 / (1.0 + np.exp(-margin[:, 0]))
        g = (p - y).reshape(-1, 1)
        h = np.maximum(p * (1 - p), 1e-6).reshape(-1, 1)
        return g, h
    z = margin - margin.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y.astype(np.int64)] = 1.0
    return p - onehot, np.maximum(p * (1 - p), 1e-6)


# ---------------------------------------------------------------- split search
def _leaf_value(G, H, lam, lr):
    return -lr * G / (H + lam)


def _gain(GL, HL, GR, HR, GT, HT, lam):
    """GL/GR: (m, K) cumulative sums; GT/HT: (K,) totals.  Returns (m,)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (GL * GL / (HL + lam)).sum(axis=1) \
            + (GR * GR / (HR + lam)).sum(axis=1) \
            - (GT * GT / (HT + lam)).sum()
    return g


def _best_numeric_split(x, G, H, lam, min_child_hess, min_child_count):
    """x: (m,) feature column (NaN = missing).  G,H: (m,K).

    Returns (gain, threshold, default_left) or None.
    """
    obs = ~np.isnan(x)
    n_obs = int(obs.sum())
    if n_obs < 2 * min_child_count:
        return None
    xv = x[obs]
    Gv, Hv = G[obs], H[obs]
    Gm, Hm = G[~obs].sum(axis=0), H[~obs].sum(axis=0)  # missing mass
    order = np.argsort(xv, kind="mergesort")
    xs, Gs, Hs = xv[order], Gv[order], Hv[order]
    Gc = np.cumsum(Gs, axis=0)[:-1]
    Hc = np.cumsum(Hs, axis=0)[:-1]
    # split after position i; need distinct values
    valid = xs[:-1] != xs[1:]
    if not valid.any():
        return None
    cnt = np.arange(1, n_obs)  # observations on the left (before missing)
    GTo, HTo = Gv.sum(axis=0), Hv.sum(axis=0)  # observed totals
    best = None
    for miss_left in (True, False):
        if miss_left:
            GL, HL = Gc + Gm, Hc + Hm
            GR, HR = GTo - Gc, HTo - Hc
            cntL, cntR = cnt + int((~obs).sum()), n_obs - cnt
        else:
            GL, HL = Gc, Hc
            GR, HR = GTo - Gc + Gm, HTo - Hc + Hm
            cntL, cntR = cnt, n_obs - cnt + int((~obs).sum())
        HLs = HL.sum(axis=1)
        HRs = HR.sum(axis=1)
        ok = valid & (HLs >= min_child_hess) & (HRs >= min_child_hess) \
            & (cntL >= min_child_count) & (cntR >= min_child_count)
        if not ok.any():
            continue
        gains = _gain(GL, HL, GR, HR, GTo + Gm, HTo + Hm, lam)
        gains = np.where(ok, gains, -np.inf)
        i = int(np.argmax(gains))
        if not np.isfinite(gains[i]):
            continue
        thr = (xs[i] + xs[i + 1]) / 2.0
        if best is None or gains[i] > best[0]:
            best = (float(gains[i]), float(thr), miss_left)
    return best


def _best_categorical_split(x, G, H, lam, min_child_hess, min_child_count):
    """Subset split for an integer-coded categorical column (NaN = missing).

    Orders categories by mean gradient and scans prefixes, producing a
    multi-category-to-one-side split.  Returns (gain, cat_mask, default_left).
    """
    obs = ~np.isnan(x)
    if int(obs.sum()) < 2 * min_child_count:
        return None
    xv = x[obs].astype(np.int64)
    if xv.min() < 0 or xv.max() >= MAX_CAT:
        return None
    ncat = int(xv.max()) + 1
    K = G.shape[1]
    pos = xv
    Gper = np.zeros((ncat, K))
    Hper = np.zeros((ncat, K))
    for k in range(K):
        Gper[:, k] = np.bincount(pos, weights=G[obs, k], minlength=ncat)
        Hper[:, k] = np.bincount(pos, weights=H[obs, k], minlength=ncat)
    cntper = np.bincount(pos, minlength=ncat)
    present = cntper > 0
    if present.sum() < 2:
        return None
    order = np.argsort(Gper.sum(axis=1) / (Hper.sum(axis=1) + 1e-12),
                       kind="mergesort")
    order = order[present[order]]
    Gs, Hs = Gper[order], Hper[order]
    cnts = cntper[order]
    Gc = np.cumsum(Gs, axis=0)[:-1]
    Hc = np.cumsum(Hs, axis=0)[:-1]
    cntc = np.cumsum(cnts)[:-1]
    Gm, Hm = G[~obs].sum(axis=0), H[~obs].sum(axis=0)
    nmiss = int((~obs).sum())
    GTo, HTo = Gs.sum(axis=0), Hs.sum(axis=0)
    best = None
    for miss_left in (True, False):
        if miss_left:
            GL, HL = Gc + Gm, Hc + Hm
            GR, HR = GTo - Gc, HTo - Hc
            cntL, cntR = cntc + nmiss, len(xv) - cntc
        else:
            GL, HL = Gc, Hc
            GR, HR = GTo - Gc + Gm, HTo - Hc + Hm
            cntL, cntR = cntc, len(xv) - cntc + nmiss
        ok = (HL.sum(axis=1) >= min_child_hess) & (HR.sum(axis=1) >= min_child_hess) \
            & (cntL >= min_child_count) & (cntR >= min_child_count)
        if not ok.any():
            continue
        gains = _gain(GL, HL, GR, HR, GTo + Gm, HTo + Hm, lam)
        gains = np.where(ok, gains, -np.inf)
        i = int(np.argmax(gains))
        if not np.isfinite(gains[i]):
            continue
        if best is None or gains[i] > best[0]:
            mask = np.uint64(0)
            for c in order[: i + 1]:
                mask |= np.uint64(1) << np.uint64(int(c))
            best = (float(gains[i]), mask, miss_left)
    return best


# ---------------------------------------------------------------- tree build
def _build_tree(X, G, H, cat_features, p: TrainParams) -> Tree:
    n, K = G.shape
    feat, thr, left, right, dflt, iscat, cmask, val = [], [], [], [], [], [], [], []

    def add_node():
        feat.append(-1)
        thr.append(0.0)
        left.append(-1)
        right.append(-1)
        dflt.append(True)
        iscat.append(False)
        cmask.append(np.uint64(0))
        val.append(np.zeros(K))
        return len(feat) - 1

    root = add_node()
    # stack entries: (node_id, sample_indices, depth)
    stack = [(root, np.arange(n), 0)]
    while stack:
        nid, idx, depth = stack.pop()
        Gi, Hi = G[idx], H[idx]
        GT, HT = Gi.sum(axis=0), Hi.sum(axis=0)
        val[nid] = _leaf_value(GT, HT, p.lam, p.lr)
        if depth >= p.max_depth or len(idx) < 2 * p.min_child_count:
            continue
        best = None  # (gain, kind, feature, payload)
        for j in range(X.shape[1]):
            x = X[idx, j]
            if j in cat_features:
                r = _best_categorical_split(x, Gi, Hi, p.lam,
                                            p.min_child_hess, p.min_child_count)
                if r and (best is None or r[0] > best[0]):
                    best = (r[0], "cat", j, r[1], r[2])
            else:
                r = _best_numeric_split(x, Gi, Hi, p.lam,
                                        p.min_child_hess, p.min_child_count)
                if r and (best is None or r[0] > best[0]):
                    best = (r[0], "num", j, r[1], r[2])
        if best is None or best[0] < p.min_gain:
            continue
        gain, kind, j, payload, miss_left = best
        x = X[idx, j]
        if kind == "num":
            go_left = np.where(np.isnan(x), miss_left, x < payload)
        else:
            xi = np.where(np.isnan(x), -1, x).astype(np.int64)
            in_set = np.zeros(len(idx), dtype=bool)
            ok = xi >= 0
            in_set[ok] = ((payload >> xi[ok].astype(np.uint64)) & np.uint64(1)).astype(bool)
            go_left = np.where(ok, in_set, miss_left)
        lnid, rnid = add_node(), add_node()
        feat[nid] = j
        left[nid], right[nid] = lnid, rnid
        dflt[nid] = bool(miss_left)
        if kind == "num":
            thr[nid] = float(payload)
        else:
            iscat[nid] = True
            cmask[nid] = np.uint64(payload)
        stack.append((lnid, idx[go_left], depth + 1))
        stack.append((rnid, idx[~go_left], depth + 1))

    return Tree(
        feature=np.asarray(feat, dtype=np.int32),
        threshold=np.asarray(thr, dtype=np.float64),
        left=np.asarray(left, dtype=np.int32),
        right=np.asarray(right, dtype=np.int32),
        default_left=np.asarray(dflt, dtype=bool),
        is_categorical=np.asarray(iscat, dtype=bool),
        cat_mask=np.asarray(cmask, dtype=np.uint64),
        value=np.asarray(val, dtype=np.float64).reshape(-1, K),
    )


# ---------------------------------------------------------------- driver
def train(X, y, objective, n_classes=1, cat_features=(), params: TrainParams | None = None):
    """Train an Ensemble.  X: float64 (n, d) with NaN for missing."""
    p = params or TrainParams()
    rng = np.random.default_rng(p.seed)
    del rng  # deterministic for now; hook for future subsampling
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out_dim = n_classes if objective == "multiclass" else 1
    base = _init_base(y, objective, n_classes)
    margin = np.tile(base, (X.shape[0], 1))
    trees = []
    for _ in range(p.n_trees):
        G, H = _grad_hess(margin, y, objective, n_classes)
        tree = _build_tree(X, G, H, set(cat_features), p)
        trees.append(tree)
        # apply tree to training data
        leaf = _apply_tree(tree, X)
        margin += tree.value[leaf]
    return Ensemble(trees=trees, objective=objective, out_dim=out_dim,
                    base_score=base, cat_features=tuple(cat_features),
                    meta={"trainer": "treec", "params": vars(p)})


def _apply_tree(tree: Tree, X):
    """Node id each sample lands in (used while training)."""
    idx = np.zeros(X.shape[0], dtype=np.int64)
    for _ in range(tree.depth() + 1):
        f = tree.feature[idx]
        active = f >= 0
        if not active.any():
            break
        fc = np.where(active, f, 0)
        x = X[np.arange(len(idx)), fc]
        is_cat = tree.is_categorical[idx]
        with np.errstate(invalid="ignore"):
            xi = np.where(np.isnan(x), -1, np.floor(x)).astype(np.int64)
        in_set = np.zeros(len(idx), dtype=bool)
        ok = (xi >= 0) & (xi < MAX_CAT)
        in_set[ok] = ((tree.cat_mask[idx][ok] >> xi[ok].astype(np.uint64)) & np.uint64(1)).astype(bool)
        go_left = np.where(is_cat,
                           np.where(ok, in_set, tree.default_left[idx]),
                           np.where(np.isnan(x), tree.default_left[idx],
                                    x < tree.threshold[idx]))
        nxt = np.where(go_left, tree.left[idx], tree.right[idx])
        idx = np.where(active, nxt, idx)
    return idx
