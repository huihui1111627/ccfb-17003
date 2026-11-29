"""Timing / memory measurement helpers, shared by the acceptance script."""
from __future__ import annotations

import time

import numpy as np

from .compiler import CompiledModel
from .engine import predict
from .naive import naive_predict, reference_predict
from .model import Ensemble


def time_call(fn, repeat=1, min_time=0.0):
    """Return best-of-`repeat` wall seconds for fn()."""
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def benchmark(cm: CompiledModel, ens: Ensemble, X_batch: np.ndarray,
              naive_samples: int = 2000, repeat: int = 3):
    """Time compiled batch prediction vs the naive per-sample loop.

    The naive loop is timed on a subset and extrapolated (a full naive pass
    over a few hundred thousand rows would take hours in pure Python).
    """
    n = len(X_batch)
    t_compiled = time_call(lambda: predict(cm, X_batch), repeat=repeat)
    Xs = X_batch[:naive_samples]
    t_naive_sub = time_call(lambda: naive_predict(ens, Xs), repeat=1)
    naive_per_sample = t_naive_sub / len(Xs)
    t_naive_full = naive_per_sample * n
    t_ref = time_call(lambda: reference_predict(ens, X_batch), repeat=repeat)
    return {
        "n_rows": int(n),
        "compiled_s": t_compiled,
        "compiled_rows_per_s": n / t_compiled,
        "naive_subset_rows": int(len(Xs)),
        "naive_subset_s": t_naive_sub,
        "naive_s_per_row": naive_per_sample,
        "naive_full_extrapolated_s": t_naive_full,
        "speedup_vs_naive": t_naive_full / t_compiled,
        "numpy_reference_s": t_ref,
        "speedup_vs_numpy_reference": t_ref / t_compiled,
    }


def memory_report(cm: CompiledModel, ens: Ensemble):
    """Bytes of the compiled structure vs the uncompiled model, plus what a
    naive pad-everything-to-perfect-trees approach would have cost."""
    padded = 0
    for t in ens.trees:
        slots = 2 ** (t.depth() + 1) - 1
        # feature i16 + threshold f16 + 3 bools + catmask u64 + value f64*out_dim
        padded += slots * (2 + 2 + 3 + 8 + 8 * t.out_dim)
    per_tree = []
    for t, ct in zip(ens.trees, cm.trees):
        per_tree.append({
            "depth": t.depth(),
            "n_nodes": t.n_nodes,
            "n_slots": ct.n_slots,
            "fill_ratio": round(t.n_nodes / (2 ** (t.depth() + 1) - 1), 4),
            "strategy": ct.strategy,
            "thr_dtype": ct.thr_dtype,
            "bytes": ct.memory_bytes(),
            "padded_bytes": (2 ** (t.depth() + 1) - 1) * (2 + 2 + 3 + 8 + 8 * t.out_dim),
        })
    return {
        "compiled_bytes": cm.memory_bytes(),
        "uncompiled_array_bytes": ens.stats()["array_bytes"],
        "pad_all_to_perfect_bytes": int(padded),
        "per_tree": per_tree,
    }
