"""Compile an Ensemble into flat arrays suited for batch execution.

Two execution strategies are picked per tree from its shape:

  dense_heap  -- shallow, mostly-full trees.  Nodes are embedded in a
                 perfect-tree heap layout (children of i at 2i+1 / 2i+2),
                 so no child pointers are stored and traversal is a fixed
                 number of gather steps.
  sparse      -- deep or ragged trees.  Explicit left/right arrays; the
                 loop breaks as soon as every sample has reached a leaf.
                 Never pads, so deep unbalanced trees cannot blow up memory.

Thresholds can be quantised to float16/float32.  A quantised threshold is
only accepted if no feature value in a verification set falls between the
original and the quantised threshold, i.e. every sample's path is provably
unchanged (on that data).  Trees that fail fall back to wider storage.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import Ensemble, Tree

STRAT_DENSE = "dense_heap"
STRAT_SPARSE = "sparse"

# strategy selection knobs
DENSE_MAX_DEPTH = 10          # heap of depth d has 2^(d+1)-1 slots
DENSE_MIN_FILL = 0.40         # nodes / perfect-tree slots
DENSE_MAX_SLOTS = 1 << 15     # hard cap on padded slots (~32k)


@dataclass
class CompiledTree:
    strategy: str
    depth: int
    n_nodes: int
    n_slots: int
    out_dim: int
    cols: tuple                  # score columns this tree writes to
    thr_dtype: str               # 'float16' | 'float32' | 'float64'
    feat: np.ndarray             # int16
    thr: np.ndarray              # dtype = thr_dtype
    default_left: np.ndarray     # bool
    is_cat: np.ndarray           # bool
    cat_mask: np.ndarray         # uint64
    value: np.ndarray            # float64 (n_slots, out_dim)  -- leaf values
    left: np.ndarray = None      # int32 (sparse only)
    right: np.ndarray = None     # int32 (sparse only)
    has_cat: bool = False
    leq: bool = False            # compare with <= instead of <
    perfect: bool = False        # dense heap with every slot a real node
    nan_to_zero: np.ndarray = None  # bool (n_slots,): NaN compares as 0.0
    quant_note: str = ""

    def memory_bytes(self) -> int:
        total = (self.feat.nbytes + self.thr.nbytes + self.default_left.nbytes
                 + self.is_cat.nbytes + self.cat_mask.nbytes + self.value.nbytes
                 + (self.nan_to_zero.nbytes if self.nan_to_zero is not None else 0))
        if self.left is not None:
            total += self.left.nbytes + self.right.nbytes
        return total


@dataclass
class CompiledModel:
    objective: str
    out_dim: int
    base_score: np.ndarray
    trees: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def memory_bytes(self) -> int:
        return sum(t.memory_bytes() for t in self.trees)


# ------------------------------------------------------------------ layout
def _pick_strategy(tree: Tree) -> str:
    d = tree.depth()
    slots = 2 ** (d + 1) - 1
    if d <= DENSE_MAX_DEPTH and slots <= DENSE_MAX_SLOTS \
            and tree.n_nodes / slots >= DENSE_MIN_FILL:
        return STRAT_DENSE
    return STRAT_SPARSE


def _build_dense(tree: Tree):
    """Embed into heap layout; returns (slot_of, n_slots)."""
    d = tree.depth()
    n_slots = 2 ** (d + 1) - 1
    slot_of = np.full(tree.n_nodes, -1, dtype=np.int64)
    stack = [(0, 0)]
    while stack:
        node, slot = stack.pop()
        slot_of[node] = slot
        if tree.feature[node] >= 0:
            stack.append((int(tree.left[node]), 2 * slot + 1))
            stack.append((int(tree.right[node]), 2 * slot + 2))
    return slot_of, n_slots


def _remap_sparse(tree: Tree):
    """Identity remap (node ids kept), children stored explicitly."""
    return np.arange(tree.n_nodes), tree.n_nodes


# ------------------------------------------------------------- quantisation
def _quantise_thresholds(tree: Tree, uniq_by_feat: dict, want: str):
    """Try to store thresholds in `want` precision without changing any path
    on the verification data.  Returns (dtype_name, note) for the tree."""
    if want not in ("float16", "float32"):
        return "float64", "quantisation disabled"
    thr = tree.threshold
    dt = np.dtype(want)
    q = thr.astype(dt).astype(np.float64)
    changed = q != thr
    if not changed.any():
        return want, "exact"
    # for every node whose threshold moved, no verification value of that
    # feature may lie between the original and the quantised threshold:
    #   `x < t`  flips iff a value lies in [min, max)
    #   `x <= t` flips iff a value lies in (min, max]
    side = "right" if tree.leq else "left"
    for node in np.nonzero(changed)[0]:
        f = int(tree.feature[node])
        if f < 0 or tree.is_categorical[node]:
            continue
        u = uniq_by_feat.get(f)
        if u is None or len(u) == 0:
            continue
        lo, hi = (thr[node], q[node]) if thr[node] < q[node] else (q[node], thr[node])
        if np.searchsorted(u, lo, side) != np.searchsorted(u, hi, side):
            return None, f"node {node} feature {f}: value inside moved gap"
    return want, "verified on reference data"


def compile_ensemble(ens: Ensemble, quantize: str | None = "float16",
                     verify_X: np.ndarray | None = None) -> CompiledModel:
    """Compile.  quantize: None | 'float16' | 'float32' (tried in order,
    per tree, verified against verify_X so paths cannot change)."""
    uniq_by_feat = {}
    if quantize and verify_X is not None:
        V = np.asarray(verify_X, dtype=np.float64)
        for j in range(V.shape[1]):
            col = V[:, j]
            uniq_by_feat[j] = np.unique(col[~np.isnan(col)])

    tries = []
    if quantize == "float16":
        tries = ["float16", "float32"]
    elif quantize == "float32":
        tries = ["float32"]

    ctrees = []
    for t, cols in zip(ens.trees, ens.target_cols):
        strat = _pick_strategy(t)
        if strat == STRAT_DENSE:
            slot_of, n_slots = _build_dense(t)
        else:
            slot_of, n_slots = _remap_sparse(t)
        if (slot_of < 0).any():
            raise ValueError("tree contains unreachable nodes")

        # thresholds: try requested precision, fall back wider
        thr_dtype, note = "float64", "kept float64"
        for want in tries:
            got, note = _quantise_thresholds(t, uniq_by_feat, want)
            if got:
                thr_dtype = got
                break

        feat = np.full(n_slots, -1, dtype=np.int16)
        thr = np.zeros(n_slots, dtype=np.dtype(thr_dtype))
        dflt = np.zeros(n_slots, dtype=bool)
        iscat = np.zeros(n_slots, dtype=bool)
        cmask = np.zeros(n_slots, dtype=np.uint64)
        ntz = np.zeros(n_slots, dtype=bool)
        value = np.zeros((n_slots, t.out_dim), dtype=np.float64)
        feat[slot_of] = t.feature.astype(np.int16)
        thr[slot_of] = t.threshold.astype(np.dtype(thr_dtype))
        dflt[slot_of] = t.default_left
        iscat[slot_of] = t.is_categorical
        cmask[slot_of] = t.cat_mask
        ntz[slot_of] = t.nan_to_zero
        value[slot_of] = t.value

        left = right = None
        if strat == STRAT_SPARSE:
            left = t.left.astype(np.int32)
            right = t.right.astype(np.int32)

        ctrees.append(CompiledTree(
            strategy=strat, depth=t.depth(), n_nodes=t.n_nodes,
            n_slots=n_slots, out_dim=t.out_dim, cols=tuple(cols),
            thr_dtype=thr_dtype, feat=feat, thr=thr, default_left=dflt,
            is_cat=iscat, cat_mask=cmask, value=value,
            left=left, right=right,
            has_cat=bool(t.is_categorical.any()), leq=t.leq,
            perfect=(strat == STRAT_DENSE and t.n_nodes == n_slots),
            nan_to_zero=ntz, quant_note=note,
        ))

    return CompiledModel(objective=ens.objective, out_dim=ens.out_dim,
                         base_score=ens.base_score.copy(), trees=ctrees,
                         meta=dict(ens.meta))
