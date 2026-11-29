"""Validate importers against the real libraries (run: python3 tests/test_importers.py)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from treec import (import_xgboost, import_lightgbm, compile_ensemble,
                   predict, predict_proba, naive_predict, reference_predict)

rng = np.random.default_rng(7)
n = 3000
X = np.column_stack([
    rng.normal(size=n),
    rng.normal(size=n) * 3,
    rng.integers(0, 6, n).astype(float),
    rng.integers(0, 25, n).astype(float),
    rng.normal(size=n),
])
nan_mask = rng.random(X.shape) < 0.06
nan_mask[:, 2] = False  # keep categorical columns observed; NaN tested on numerics
nan_mask[:, 3] = False
X[nan_mask] = np.nan
yr = np.nan_to_num(X[:, 0]) * 2 - np.nan_to_num(X[:, 1]) + rng.normal(size=n)
yb = (yr > 0).astype(float)
ym = rng.integers(0, 4, n).astype(float)
Xt = rng.normal(size=(500, 5))
Xt[:, 2] = rng.integers(0, 6, 500)
Xt[:, 3] = rng.integers(0, 25, 500)
nm = rng.random(Xt.shape) < 0.06
nm[:, 2] = False
nm[:, 3] = False
Xt[nm] = np.nan

fails = []


def check(name, a, b, atol):
    ok = np.allclose(a, b, atol=atol, rtol=1e-6)
    print(f"  {name}: max|diff|={np.abs(a - b).max():.3e} {'OK' if ok else 'FAIL'}")
    if not ok:
        fails.append(name)


def check_bitwise(name, ens, cm, X):
    s1, s2, s3 = predict(cm, X), naive_predict(ens, X), reference_predict(ens, X)
    ok = np.array_equal(s1, s2) and np.array_equal(s1, s3)
    print(f"  {name} bitwise vs naive: {'OK' if ok else 'FAIL'}")
    if not ok:
        fails.append(name)


# ------------------------------------------------------------- xgboost
import xgboost as xgb
import pandas as pd

print("xgboost:")
df = pd.DataFrame(X, columns=list("abcde"))
df["c"] = df["c"].astype(int).astype("category")
df["d"] = df["d"].astype(int).astype("category")
dft = pd.DataFrame(Xt, columns=list("abcde"))
dft["c"] = dft["c"].astype(int).astype("category")
dft["d"] = dft["d"].astype(int).astype("category")

for obj, y, nc in [("reg:squarederror", yr, 0), ("binary:logistic", yb, 0),
                   ("multi:softprob", ym, 4)]:
    params = {"objective": obj, "max_depth": 5, "eta": 0.3,
              "max_cat_to_onehot": 1}
    if nc:
        params["num_class"] = nc
    bst = xgb.train(params, xgb.DMatrix(df, label=y, missing=np.nan,
                                        enable_categorical=True),
                    num_boost_round=15)
    ens = import_xgboost(bst)
    cm = compile_ensemble(ens, quantize="float16", verify_X=X)
    dm = xgb.DMatrix(dft, missing=np.nan, enable_categorical=True)
    ref_margin = np.asarray(bst.predict(dm, output_margin=True)).reshape(len(Xt), -1)
    check(f"xgb {obj} margin", predict(cm, Xt), ref_margin, atol=2e-3)
    check_bitwise(f"xgb {obj}", ens, cm, Xt)
    if obj == "binary:logistic":
        ref_p = np.asarray(bst.predict(dm))
        check("xgb binary proba", predict_proba(cm, Xt)[:, 1], ref_p, atol=2e-3)
    if nc:
        ref_p = np.asarray(bst.predict(dm)).reshape(len(Xt), nc)
        check("xgb softprob", predict_proba(cm, Xt), ref_p, atol=2e-3)

# ------------------------------------------------------------- lightgbm
import lightgbm as lgb

print("lightgbm:")
df2 = pd.DataFrame(X, columns=list("abcde"))
dft2 = pd.DataFrame(Xt, columns=list("abcde"))
for name, est, y, kw, raw_shape in [
    ("regression", lgb.LGBMRegressor, yr, {}, 1),
    ("binary", lgb.LGBMClassifier, yb, {}, 1),
    ("multiclass", lgb.LGBMClassifier, ym, {"objective": "multiclass"}, 4),
]:
    m = est(n_estimators=15, max_depth=5, learning_rate=0.3,
            min_child_samples=10, verbose=-1, **kw)
    m.fit(df2, y, categorical_feature=["c", "d"])
    ens = import_lightgbm(m.booster_)
    cm = compile_ensemble(ens, quantize="float16", verify_X=X)
    ref_margin = np.asarray(m.predict(dft2, raw_score=True)).reshape(len(Xt), -1)
    check(f"lgbm {name} margin", predict(cm, Xt), ref_margin, atol=1e-8)
    check_bitwise(f"lgbm {name}", ens, cm, Xt)

print("\n" + ("ALL OK" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)
