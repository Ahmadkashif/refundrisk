"""Score a boosted-tree model with numpy alone.

The model is stored as plain arrays in an .npz file, so loading it can never run
code (unlike a pickle) and does not depend on a scikit-learn version.
"""

import json

import numpy as np

FIELDS = ("feature", "threshold", "left", "right", "missing_left", "leaf", "value")


def pack(classifier, features, info):
    """Flatten a fitted HistGradientBoostingClassifier into arrays."""
    nodes = [stage[0].nodes for stage in classifier._predictors]
    starts = np.cumsum([0] + [len(n) for n in nodes])
    big = np.concatenate(nodes)
    if big["is_categorical"].any():
        raise ValueError("only numeric splits are supported")
    offset = np.repeat(starts[:-1], [len(n) for n in nodes])
    return {
        "feature": big["feature_idx"].astype(np.int16),
        "threshold": big["num_threshold"].astype(np.float32),
        "left": (big["left"] + offset).astype(np.int32),
        "right": (big["right"] + offset).astype(np.int32),
        "missing_left": big["missing_go_to_left"].astype(bool),
        "leaf": big["is_leaf"].astype(bool),
        "value": big["value"].astype(np.float32),
        "roots": starts[:-1].astype(np.int32),
        "bias": np.float64(np.ravel(classifier._baseline_prediction)[0]),
        "features": np.array(features),
        "info": np.array(json.dumps(info)),
    }


def load(path):
    with np.load(path, allow_pickle=False) as z:
        model = {k: z[k] for k in z.files}
    model["info"] = json.loads(str(model["info"]))
    model["features"] = [str(f) for f in model["features"]]
    return model


def predict(model, x, chunk=20000):
    """Probability of a refund trigger for each row of `x`."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] != len(model["features"]):
        raise ValueError(f"expected {len(model['features'])} features, got {x.shape[1]}")
    out = np.empty(len(x))
    for i in range(0, len(x), chunk):
        out[i : i + chunk] = _score(model, x[i : i + chunk])
    return 1 / (1 + np.exp(-out))


def _score(m, x):
    total = np.full(len(x), float(m["bias"]))
    rows = np.arange(len(x))
    for root in m["roots"]:
        at = np.full(len(x), root)
        active = rows[~m["leaf"][at]]
        while len(active):
            node = at[active]
            v = x[active, m["feature"][node]]
            left = np.where(np.isnan(v), m["missing_left"][node], v <= m["threshold"][node])
            at[active] = np.where(left, m["left"][node], m["right"][node])
            active = active[~m["leaf"][at[active]]]
        total += m["value"][at]
    return total
