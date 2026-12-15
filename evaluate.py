"""Score solution.predict on the np-examples validation split (MRR@25 on inchikey14).

Two library masks, same queries and pool:
  hidden  cache/         every spectrum of the truth structures removed from the library
  class2  cache/class2/  only the np-examples spectra removed; truths keep other-library spectra
Primary metric mrr = mean of the two (the test mixes both situations); per-mask values reported.

solution.predict(queries: DataFrame, cache: Path) -> dict[molecule_id, list[key14]]
Ranked lists; duplicates collapse to their first occurrence; only the first 25 count.
"""

import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import solution

CACHE = Path("cache")
MASKS = {"hidden": CACHE, "class2": CACHE / "class2"}


def ranks_for(preds: dict, labels: pd.DataFrame) -> np.ndarray:
    missing = set(labels.molecule_id) - set(preds)
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} molecules without predictions")
    ranks = []
    for mol, truth in zip(labels.molecule_id, labels.key14):
        ranked = list(dict.fromkeys(preds[mol]))[:25]
        ranks.append(ranked.index(truth) + 1 if truth in ranked else 0)
    return np.array(ranks)


def main() -> int:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    queries = pd.read_parquet(CACHE / "val_queries.parquet")
    labels = pd.read_parquet(CACHE / "labels" / "val_labels.parquet")
    t0 = time.time()
    stats = {}
    for name, cache in MASKS.items():
        r = ranks_for(solution.predict(queries, cache), labels)
        stats[name] = {"mrr": np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0).mean(), "top1": (r == 1).mean(),
                       "hit10": ((r > 0) & (r <= 10)).mean(), "hit25": (r > 0).mean()}
    seconds = time.time() - t0

    for metric in ("mrr", "top1", "hit10", "hit25"):
        print(f"METRIC {metric}={np.mean([s[metric] for s in stats.values()]):.5f}")
    for name, s in stats.items():
        print(f"METRIC mrr_{name}={s['mrr']:.5f}")
        print(f"METRIC top1_{name}={s['top1']:.5f}")
    print(f"METRIC seconds={seconds:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
