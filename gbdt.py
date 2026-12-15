"""Pure-numpy evaluation of a LightGBM model dumped with Booster.dump_model() (JSON).

Keeps lightgbm out of processes that load torch: on macOS the two OpenMP runtimes segfault together.
Supports numerical '<=' splits on finite inputs, which is all ranker.py trains.
"""

import json
from pathlib import Path

import numpy as np


def load(path: Path) -> list[dict]:
    model = json.loads(Path(path).read_text())
    return [t["tree_structure"] for t in model["tree_info"]]


def predict(trees: list[dict], x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)  # LightGBM compares in double; float32 would round thresholds
    assert np.isfinite(x).all(), "gbdt.predict expects finite features"
    out = np.zeros(len(x))
    for tree in trees:
        stack = [(tree, np.arange(len(x)))]
        while stack:
            node, idx = stack.pop()
            if "leaf_value" in node:
                out[idx] += node["leaf_value"]
                continue
            assert node["decision_type"] == "<=", node["decision_type"]
            left = x[idx, node["split_feature"]] <= node["threshold"]
            stack.append((node["left_child"], idx[left]))
            stack.append((node["right_child"], idx[~left]))
    return out
