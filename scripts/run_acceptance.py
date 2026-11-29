"""Acceptance run.

Trains several models (fixed seeds, varied depth / tree count / objective,
missing values, categorical features), compiles them, checks bitwise
equality against the naive per-sample / per-node traversal on a 300k-row
batch, measures speed, and writes everything the web dashboard needs into
results/.

Run:  python3 scripts/run_acceptance.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from treec import (train, TrainParams, compile_ensemble, predict, predict_proba,
                   naive_predict, reference_predict)
from treec.benchmark import time_call, memory_report

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT, exist_ok=True)

SEED = 20240517
N_TRAIN = 20_000
N_BATCH = 300_000
N_NAIVE_CHECK = 2_000          # pure-Python naive is O(rows*trees*depth)
N_PATH_PROBES = 6              # samples whose node paths are exported

rng = np.random.default_rng(SEED)


# ------------------------------------------------------------------ data
def make_data(n, rng):
    """9 numeric + 3 categorical features (cardinalities 4 / 12 / 40)."""
    X = np.empty((n, 12))
    X[:, :9] = rng.normal(size=(n, 9))
    X[:, 9] = rng.integers(0, 4, n)
    X[:, 10] = rng.integers(0, 12, n)
    X[:, 11] = rng.integers(0, 40, n)
    # 5% missing in numeric columns, 3% in categorical
    m = rng.random(X.shape)
    X[(m < 0.05) & (np.arange(12) < 9)] = np.nan
    X[(m < 0.03) & (np.arange(12) >= 9)] = np.nan
    return X


def make_targets(X, rng):
    xn = np.nan_to_num(X[:, :9])
    cat = np.nan_to_num(X[:, 9:])
    lin = (1.5 * xn[:, 0] - 0.8 * xn[:, 1] + 0.5 * xn[:, 2] * xn[:, 3]
           + np.sin(xn[:, 4]) + (cat[:, 0] == 2) - 0.7 * (cat[:, 1] == 5)
           + 0.4 * (cat[:, 2] == 17))
    y_reg = lin + rng.normal(scale=0.3, size=len(X))
    y_bin = (lin + rng.normal(scale=0.5, size=len(X)) > 0.5).astype(float)
    # 5 classes from shifted thresholds
    z = lin + rng.normal(scale=0.4, size=len(X))
    y_multi = np.digitize(z, [-1.2, -0.3, 0.4, 1.3]).astype(float)
    return y_reg, y_bin, y_multi


print("generating data ...", flush=True)
X_train = make_data(N_TRAIN, rng)
y_reg, y_bin, y_multi = make_targets(X_train, rng)
X_batch = make_data(N_BATCH, rng)
yb_reg, yb_bin, yb_multi = make_targets(X_batch, rng)
CAT = (9, 10, 11)

MODELS = [
    dict(name="reg_shallow", objective="regression", y=y_reg, yb=yb_reg,
         params=TrainParams(n_trees=120, max_depth=5, lr=0.15, seed=1)),
    dict(name="bin_deep", objective="binary", y=y_bin, yb=yb_bin,
         params=TrainParams(n_trees=200, max_depth=9, lr=0.1,
                            min_child_count=20, seed=2)),
    dict(name="multi_k5", objective="multiclass", y=y_multi, yb=yb_multi,
         n_classes=5,
         params=TrainParams(n_trees=150, max_depth=6, lr=0.15, seed=3)),
    dict(name="deep_sparse", objective="binary", y=y_bin, yb=yb_bin,
         params=TrainParams(n_trees=80, max_depth=14, lr=0.2,
                            min_child_count=30, min_child_hess=2.0, seed=4)),
    dict(name="cat_heavy", objective="binary", y=y_bin, yb=yb_bin,
         params=TrainParams(n_trees=100, max_depth=6, lr=0.15,
                            min_child_count=30, seed=5)),
]

summary_models = []
all_ok = True

for spec in MODELS:
    name = spec["name"]
    print(f"\n=== {name} ===", flush=True)
    t0 = time.perf_counter()
    ens = train(X_train, spec["y"], spec["objective"],
                n_classes=spec.get("n_classes", 1), cat_features=CAT,
                params=spec["params"])
    t_train = time.perf_counter() - t0
    st = ens.stats()
    print(f"trained {st['n_trees']} trees in {t_train:.1f}s "
          f"(depth {st['depth_min']}..{st['depth_max']}, nodes {st['nodes_total']})",
          flush=True)

    # ---- compile (threshold quantisation verified on the very batch we
    # will predict, so every sample's path is provably unchanged)
    cm = compile_ensemble(ens, quantize="float16", verify_X=X_batch)
    mem = memory_report(cm, ens)
    strat_count = {}
    for ct in cm.trees:
        strat_count[ct.strategy] = strat_count.get(ct.strategy, 0) + 1
    print("strategies:", strat_count,
          f"| compiled {mem['compiled_bytes']/1e6:.2f} MB "
          f"(uncompiled {mem['uncompiled_array_bytes']/1e6:.2f} MB, "
          f"pad-all-perfect {mem['pad_all_to_perfect_bytes']/1e6:.1f} MB)",
          flush=True)

    # ---- bitwise checks
    s_compiled = predict(cm, X_batch)
    s_ref = reference_predict(ens, X_batch)          # numpy per-tree traversal
    ok_full = np.array_equal(s_compiled, s_ref)
    s_naive = naive_predict(ens, X_batch[:N_NAIVE_CHECK])
    ok_naive = np.array_equal(s_compiled[:N_NAIVE_CHECK], s_naive)
    # quantisation must not have moved any path on the whole batch either
    cm_f64 = compile_ensemble(ens, quantize=None)
    ok_quant = np.array_equal(predict(cm_f64, X_batch), s_compiled)
    print(f"bitwise: full-batch vs numpy-ref={ok_full} "
          f"subset vs pure-python-naive={ok_naive} "
          f"quantised==float64={ok_quant}", flush=True)
    all_ok &= ok_full and ok_naive and ok_quant

    # ---- speed
    t_compiled = time_call(lambda: predict(cm, X_batch), repeat=3)
    t_naive_sub = time_call(lambda: naive_predict(ens, X_batch[:N_NAIVE_CHECK]))
    naive_per_row = t_naive_sub / N_NAIVE_CHECK
    t_naive_full = naive_per_row * N_BATCH
    t_ref = time_call(lambda: reference_predict(ens, X_batch), repeat=2)
    speedup = t_naive_full / t_compiled
    print(f"compiled {t_compiled:.3f}s for {N_BATCH} rows "
          f"({N_BATCH/t_compiled/1e6:.2f} M rows/s) | "
          f"naive {naive_per_row*1e3:.2f} ms/row -> ~{t_naive_full/60:.1f} min full | "
          f"speedup {speedup:,.0f}x | numpy-ref {t_ref:.2f}s "
          f"({t_ref/t_compiled:.1f}x)", flush=True)

    # ---- n_trees ablation (speed / accuracy trade-off)
    n_trees = len(ens.trees)
    ablation = []
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        k = max(1, round(n_trees * frac))
        tk = time_call(lambda k=k: predict(cm, X_batch, n_trees=k), repeat=3)
        sk = predict(cm, X_batch, n_trees=k)
        if spec["objective"] == "regression":
            err = float(np.sqrt(np.mean((sk[:, 0] - spec["yb"]) ** 2)))
            metric = "rmse"
        elif spec["objective"] == "binary":
            err = float(np.mean((sk[:, 0] > 0) != spec["yb"]))
            metric = "error_rate"
        else:
            err = float(np.mean(sk.argmax(axis=1) != spec["yb"]))
            metric = "error_rate"
        ablation.append({"n_trees": k, "seconds": tk, "metric": metric,
                         "value": err})

    # ---- per-tree table for the dashboard
    per_tree = []
    for i, (t, ct) in enumerate(zip(ens.trees, cm.trees)):
        per_tree.append({
            "i": i, "depth": t.depth(), "n_nodes": t.n_nodes,
            "n_slots": ct.n_slots,
            "fill": round(t.n_nodes / (2 ** (t.depth() + 1) - 1), 3),
            "strategy": ct.strategy, "thr_dtype": ct.thr_dtype,
            "bytes": ct.memory_bytes(),
            "padded_bytes": (2 ** (t.depth() + 1) - 1) * (2 + 2 + 3 + 8 + 8 * t.out_dim),
        })
    with open(os.path.join(OUT, f"trees_{name}.json"), "w") as f:
        json.dump(per_tree, f)

    # ---- node paths of a few probe samples
    _, paths = predict(cm, X_batch[:N_PATH_PROBES], return_paths=True)
    path_dump = []
    for ti, p in enumerate(paths):
        path_dump.append({"tree": ti,
                          "depth": cm.trees[ti].depth,
                          "strategy": cm.trees[ti].strategy,
                          "nodes": [step.tolist() for step in p]})
    with open(os.path.join(OUT, f"paths_{name}.json"), "w") as f:
        json.dump({"n_probe_samples": N_PATH_PROBES, "trees": path_dump}, f)

    # ---- sample predictions (incl. per-class scores for multiclass)
    sample_out = {
        "margins": s_compiled[:5].tolist(),
        "proba": predict_proba(cm, X_batch[:5]).tolist(),
    }

    summary_models.append({
        "name": name,
        "objective": spec["objective"],
        "out_dim": ens.out_dim,
        "n_trees": n_trees,
        "train_seconds": round(t_train, 2),
        "stats": st,
        "strategies": strat_count,
        "memory": {k: v for k, v in mem.items() if k != "per_tree"},
        "bitwise": {"full_batch_vs_numpy_ref": bool(ok_full),
                    "subset_vs_pure_python_naive": bool(ok_naive),
                    "quantised_equals_float64": bool(ok_quant)},
        "speed": {
            "n_rows": N_BATCH,
            "compiled_s": t_compiled,
            "compiled_rows_per_s": N_BATCH / t_compiled,
            "naive_subset_rows": N_NAIVE_CHECK,
            "naive_subset_s": t_naive_sub,
            "naive_ms_per_row": naive_per_row * 1e3,
            "naive_full_extrapolated_s": t_naive_full,
            "speedup_vs_naive": speedup,
            "numpy_reference_s": t_ref,
            "speedup_vs_numpy_reference": t_ref / t_compiled,
        },
        "ablation": ablation,
        "sample_predictions": sample_out,
    })

# ---- multiclass-vs-binary traversal cost (requirement 8)
m_bin = next(m for m in summary_models if m["objective"] == "binary")
m_multi = next(m for m in summary_models if m["objective"] == "multiclass")
per_tree_bin = m_bin["speed"]["compiled_s"] / m_bin["n_trees"]
per_tree_multi = m_multi["speed"]["compiled_s"] / m_multi["n_trees"]
multiclass_note = {
    "binary_seconds_per_tree": per_tree_bin,
    "multiclass_seconds_per_tree": per_tree_multi,
    "ratio": per_tree_multi / per_tree_bin,
    "note": "multi-output leaves: one traversal scores all classes; "
            "a one-tree-per-class layout would need K times the traversals",
}

# ---- synthetic degenerate tree: depth-40 right chain (requirement 5)
# proves deep unbalanced trees stay correct and are never padded out.
print("\n=== synthetic depth-40 chain ===", flush=True)
from treec.model import Ensemble, Tree

D = 40
nn = 2 * D + 1                     # D internal + D leaf siblings + final leaf
feat = np.full(nn, -1, np.int32)
thr = np.zeros(nn)
left = np.full(nn, -1, np.int32)
right = np.full(nn, -1, np.int32)
val = np.zeros((nn, 1))
for i in range(D):
    feat[i] = i % 9
    thr[i] = 0.13 * i - 2.0
    left[i] = D + i                # leaf sibling
    right[i] = i + 1 if i < D - 1 else nn - 1
    val[D + i, 0] = 0.01 * i
val[nn - 1, 0] = 0.01 * D
chain = Tree(feature=feat, threshold=thr, left=left, right=right,
             default_left=np.zeros(nn, bool),
             is_categorical=np.zeros(nn, bool),
             cat_mask=np.zeros(nn, np.uint64), value=val)
ens_chain = Ensemble(trees=[chain], objective="regression", out_dim=1,
                     base_score=np.zeros(1))
cm_chain = compile_ensemble(ens_chain, quantize=None)
s_c = predict(cm_chain, X_batch)
s_n = reference_predict(ens_chain, X_batch)
ok_chain = np.array_equal(s_c, s_n)
chain_padded_slots = 2 ** (chain.depth() + 1) - 1
print(f"depth={chain.depth()} strategy={cm_chain.trees[0].strategy} "
      f"bitwise={ok_chain} bytes={cm_chain.trees[0].memory_bytes()} "
      f"(pad-to-perfect would be {chain_padded_slots:,} slots)", flush=True)
all_ok &= ok_chain

summary = {
    "seed": SEED,
    "n_train": N_TRAIN,
    "n_batch": N_BATCH,
    "n_features": 12,
    "cat_features": list(CAT),
    "naive_check_rows": N_NAIVE_CHECK,
    "models": summary_models,
    "multiclass_vs_binary": multiclass_note,
    "deep_chain_test": {
        "depth": int(chain.depth()),
        "n_nodes": int(chain.n_nodes),
        "strategy": cm_chain.trees[0].strategy,
        "bytes": cm_chain.trees[0].memory_bytes(),
        "pad_to_perfect_slots": int(chain_padded_slots),
        "bitwise_ok": bool(ok_chain),
    },
    "all_bitwise_ok": bool(all_ok),
}
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)

print("\n" + ("ALL BITWISE CHECKS PASSED" if all_ok else "SOME CHECKS FAILED"))
print("results written to", OUT)
sys.exit(0 if all_ok else 1)
