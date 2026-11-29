"""Fast unit tests for the compiler core (run: python3 tests/test_core.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from treec import (train, TrainParams, compile_ensemble, predict,
                   naive_predict, reference_predict)
from treec.model import Ensemble, Tree
from treec.compiler import STRAT_DENSE, STRAT_SPARSE

fails = []


def check(name, cond):
    print(f"  {name}: {'OK' if cond else 'FAIL'}")
    if not cond:
        fails.append(name)


print("missing-value default direction:")
# feature 0 splits at 0; NaN must follow the learned default side
rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 3))
X[:500, 0] = np.nan
y = (np.nan_to_num(X[:, 0]) + rng.normal(size=2000) * 0.01 > 0).astype(float)
ens = train(X, y, "binary", params=TrainParams(n_trees=5, max_depth=3, lr=0.5))
Xt = np.array([[np.nan, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]])
check("NaN follows default direction",
      np.array_equal(predict(compile_ensemble(ens), Xt), naive_predict(ens, Xt)))

print("categorical multi-category-to-one-side split:")
X = np.column_stack([rng.normal(size=2000), rng.integers(0, 8, 2000).astype(float)])
y = np.isin(X[:, 1], [1, 4, 6]).astype(float)  # subset of categories matters
ens = train(X, y, "binary", cat_features=(1,),
            params=TrainParams(n_trees=8, max_depth=4, lr=0.5))
has_cat_node = any(t.is_categorical.any() for t in ens.trees)
multi_cat = any(int(np.binary_repr(int(m)).count("1")) > 1
                for t in ens.trees for m in t.cat_mask[t.is_categorical])
Xt = np.column_stack([rng.normal(size=300), rng.integers(0, 8, 300).astype(float)])
check("categorical nodes learned", has_cat_node)
check("a node sends several categories to the same side", multi_cat)
cm = compile_ensemble(ens)
check("bitwise vs naive", np.array_equal(predict(cm, Xt), naive_predict(ens, Xt)))

print("strategy selection by tree shape:")
deep = Tree(feature=np.array([0, -1, 0, -1, -1], np.int32),
            threshold=np.array([0.5, 0, 0.5, 0, 0]),
            left=np.array([1, -1, 3, -1, -1], np.int32),
            right=np.array([2, -1, 4, -1, -1], np.int32),
            default_left=np.ones(5, bool), is_categorical=np.zeros(5, bool),
            cat_mask=np.zeros(5, np.uint64),
            value=np.array([[0.], [1.], [0.], [2.], [3.]]))
# depth-2 ragged tree (node 1 is a leaf, node 2 splits) -> fill 5/7 = 0.71
e = Ensemble(trees=[deep], objective="regression", out_dim=1,
             base_score=np.zeros(1))
cm = compile_ensemble(e)
check("ragged shallow tree -> dense_heap", cm.trees[0].strategy == STRAT_DENSE)
Xq = np.array([[0.1], [0.7], [0.9]])
check("dense_heap correct",
      np.array_equal(predict(cm, Xq), naive_predict(e, Xq)))

print("threshold quantisation preserves paths:")
rng = np.random.default_rng(3)
X = rng.normal(size=(4000, 4))
y = X[:, 0] + rng.normal(size=4000) * 0.1
ens = train(X, y, "regression", params=TrainParams(n_trees=10, max_depth=6, lr=0.3))
Xt = rng.normal(size=(5000, 4))
cm16 = compile_ensemble(ens, quantize="float16", verify_X=Xt)
cm64 = compile_ensemble(ens, quantize=None)
check("quantised == float64 on the batch",
      np.array_equal(predict(cm16, Xt), predict(cm64, Xt)))
check("some tree got compressed",
      any(t.thr_dtype in ("float16", "float32") for t in cm16.trees))
check("quantised memory <= float64 memory",
      cm16.memory_bytes() <= cm64.memory_bytes())

print("first-k trees prediction:")
s_full = predict(cm64, Xt)
s_k = predict(cm64, Xt, n_trees=4)
s_k_ref = naive_predict(ens, Xt, n_trees=4)
check("truncated == naive truncated", np.array_equal(s_k, s_k_ref))
check("truncated differs from full", not np.array_equal(s_k, s_full))

print("\n" + ("ALL OK" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)
