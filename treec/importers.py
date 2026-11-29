"""Import tree ensembles exported by common libraries.

  import_xgboost(source)   -- XGBoost Booster or saved model file
                              (regression / binary / multiclass, numeric +
                              categorical splits, missing directions)
  import_lightgbm(source)  -- LightGBM Booster or text model file

Both return a treec Ensemble.  Library-specific semantics are preserved:
XGBoost compares `x < threshold`, LightGBM compares `x <= threshold`
(leq flag), LightGBM's missing_type=Zero is kept via a nan_to_zero flag.
"""
from __future__ import annotations

import json

import numpy as np

from .model import Ensemble, Tree, MAX_CAT


# ------------------------------------------------------------------ xgboost
def _xgb_base_margin(obj_name: str, base: np.ndarray) -> np.ndarray:
    if obj_name in ("reg:squarederror", "reg:linear", "reg:pseudohubererror",
                    "binary:logitraw", "reg:absoluteerror"):
        return base
    if obj_name in ("binary:logistic", "reg:logistic"):
        return np.log(base / (1 - base))
    if obj_name in ("multi:softprob", "multi:softmax"):
        return base  # stored in margin space already
    if obj_name == "count:poisson":
        return np.log(base)
    raise ValueError(f"unsupported xgboost objective: {obj_name}")


def import_xgboost(source) -> Ensemble:
    """source: xgboost.Booster, or path to a saved model (.json/.ubj)."""
    import xgboost as xgb  # local import: treec does not hard-depend on it

    if isinstance(source, str):
        bst = xgb.Booster()
        bst.load_model(source)
    else:
        bst = source
    cfg = json.loads(bst.save_config())
    lmp = cfg["learner"]["learner_model_param"]
    obj_name = cfg["learner"]["objective"]["name"]
    num_class = int(lmp.get("num_class", 0))
    raw = lmp["base_score"]
    base = np.array(json.loads(raw) if raw.strip().startswith("[")
                    else [float(raw)], dtype=np.float64)
    if num_class > 1 and base.size == 1:
        base = np.repeat(base, num_class)
    base_margin = _xgb_base_margin(obj_name, base)

    if obj_name.startswith("multi:"):
        objective, out_dim = "multiclass", num_class
    elif obj_name.startswith("binary:"):
        objective, out_dim = "binary", 1
    else:
        objective, out_dim = "regression", 1

    names = bst.feature_names or [f"f{i}" for i in
                                  range(int(lmp["num_feature"]))]
    name2idx = {nm: i for i, nm in enumerate(names)}

    trees, target_cols = [], []
    for t, dump in enumerate(bst.get_dump(dump_format="json")):
        root = json.loads(dump)
        feat, thr, left, right, dflt, iscat, cmask, val = [], [], [], [], [], [], [], []

        def add():
            feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1)
            dflt.append(True); iscat.append(False); cmask.append(np.uint64(0))
            val.append(0.0)
            return len(feat) - 1

        # iterative build; map xgboost nodeid -> our id
        root_id = add()
        stack = [(root, root_id)]
        while stack:
            nd, my = stack.pop()
            if "leaf" in nd:
                val[my] = float(nd["leaf"])
                continue
            fidx = name2idx[nd["split"]]
            cond = nd["split_condition"]
            yes, no, miss = nd["yes"], nd["no"], nd["missing"]
            ch = {c["nodeid"]: c for c in nd["children"]}
            lid, rid = add(), add()
            feat[my] = fidx
            left[my], right[my] = lid, rid
            dflt[my] = (miss == yes)
            if isinstance(cond, list):          # categorical: listed -> yes(left)
                iscat[my] = True
                m = np.uint64(0)
                for c in cond:
                    ci = int(c)
                    if ci >= MAX_CAT:
                        raise ValueError(
                            f"categorical value {ci} >= {MAX_CAT} not supported")
                    m |= np.uint64(1) << np.uint64(ci)
                cmask[my] = m
            else:
                thr[my] = float(cond)
            stack.append((ch[yes], lid))
            stack.append((ch[no], rid))

        n = len(feat)
        trees.append(Tree(
            feature=np.asarray(feat, np.int32), threshold=np.asarray(thr),
            left=np.asarray(left, np.int32), right=np.asarray(right, np.int32),
            default_left=np.asarray(dflt, bool),
            is_categorical=np.asarray(iscat, bool),
            cat_mask=np.asarray(cmask, np.uint64),
            value=np.asarray(val, np.float64).reshape(n, 1),
            leq=False))
        target_cols.append((t % num_class,) if num_class > 1 else (0,))

    return Ensemble(trees=trees, objective=objective, out_dim=out_dim,
                    base_score=base_margin, target_cols=target_cols,
                    feature_names=list(names),
                    meta={"source": "xgboost", "xgb_objective": obj_name})


# ----------------------------------------------------------------- lightgbm
def import_lightgbm(source) -> Ensemble:
    """source: lightgbm.Booster, or path to a text model file."""
    if isinstance(source, str):
        text = open(source).read()
    else:  # Booster
        import tempfile, os
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            tmp = f.name
        source.save_model(tmp)
        with open(tmp) as f:
            text = f.read()
        os.unlink(tmp)

    head = text[:text.index("Tree=")]
    header = {}
    for line in head.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            header[k.strip()] = v.strip()
    obj_field = header.get("objective", "regression")
    obj_name = obj_field.split()[0]
    num_class = int(header.get("num_class", 1))
    if obj_name.startswith("multiclass"):
        objective, out_dim = "multiclass", num_class
    elif obj_name == "binary":
        objective, out_dim = "binary", 1
    elif obj_name.startswith(("regression", "l2", "l1", "huber", "poisson")):
        objective, out_dim = "regression", 1
    else:
        raise ValueError(f"unsupported lightgbm objective: {obj_name}")

    body = text[text.index("Tree="):text.index("end of trees")]
    trees, target_cols = [], []
    for t, block in enumerate(body.split("Tree=")[1:]):
        kv = {}
        for line in block.strip().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        nl = int(kv["num_leaves"])
        sf = [int(v) for v in kv["split_feature"].split()]
        thr = [float(v) for v in kv["threshold"].split()]
        dt = [int(v) for v in kv["decision_type"].split()]
        lc = [int(v) for v in kv["left_child"].split()]
        rc = [int(v) for v in kv["right_child"].split()]
        lv = [float(v) for v in kv["leaf_value"].split()]
        ncat = int(kv.get("num_cat", 0))
        cat_bound = [int(v) for v in kv.get("cat_boundaries", "0").split()]
        cat_thr = [int(v) for v in kv.get("cat_threshold", "").split()] if ncat else []

        feat, thrA, left, right = [], [], [], []
        dflt, iscat, cmask, ntz, val = [], [], [], [], []

        def add():
            feat.append(-1); thrA.append(0.0); left.append(-1); right.append(-1)
            dflt.append(True); iscat.append(False); cmask.append(np.uint64(0))
            ntz.append(False); val.append(0.0)
            return len(feat) - 1

        # lgbm refs: >=0 internal node, <0 leaf (~ref)
        id_of_internal, id_of_leaf = {}, {}

        def build(ref):
            if ref < 0:
                leaf_i = ~ref
                if leaf_i not in id_of_leaf:
                    my = add()
                    val[my] = lv[leaf_i]
                    id_of_leaf[leaf_i] = my
                return id_of_leaf[leaf_i]
            if ref in id_of_internal:
                return id_of_internal[ref]
            my = add()
            id_of_internal[ref] = my
            d = dt[ref]
            feat[my] = sf[ref]
            dflt[my] = bool((d >> 1) & 1)
            mtype = (d >> 2) & 3
            ntz[my] = (mtype == 1)          # Zero: NaN compares as 0.0
            if d & 1:                        # categorical
                iscat[my] = True
                ci = int(thr[ref])
                words = cat_thr[cat_bound[ci]:cat_bound[ci + 1]]
                m = 0
                for w_i, w in enumerate(words):
                    for b in range(32):
                        if (w >> b) & 1:
                            c = 32 * w_i + b
                            if c >= MAX_CAT:
                                raise ValueError(
                                    f"categorical value {c} >= {MAX_CAT} unsupported")
                            m |= 1 << c
                cmask[my] = np.uint64(m)
            else:
                thrA[my] = thr[ref]
            left[my] = build(lc[ref])
            right[my] = build(rc[ref])
            return my

        build(0)
        n = len(feat)
        trees.append(Tree(
            feature=np.asarray(feat, np.int32), threshold=np.asarray(thrA),
            left=np.asarray(left, np.int32), right=np.asarray(right, np.int32),
            default_left=np.asarray(dflt, bool),
            is_categorical=np.asarray(iscat, bool),
            cat_mask=np.asarray(cmask, np.uint64),
            value=np.asarray(val, np.float64).reshape(n, 1),
            leq=True, nan_to_zero=np.asarray(ntz, bool)))
        target_cols.append((t % num_class,) if num_class > 1 else (0,))

    return Ensemble(trees=trees, objective=objective, out_dim=out_dim,
                    base_score=np.zeros(out_dim), target_cols=target_cols,
                    feature_names=header.get("feature_names", "").split(),
                    meta={"source": "lightgbm", "lgbm_objective": obj_name})
