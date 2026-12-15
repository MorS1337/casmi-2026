"""Spectral library construction shared by prepare.py (validation) and the Kaggle driver.

No RDKit dependency: runs inside the offline Kaggle image.
"""

import os
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TOPK = 128


@numba.njit(cache=True)
def topk_csr(offsets, mz, it, keep_row, k):
    """Keep the k most intense peaks of each kept row (m/z order preserved); CSR in, CSR out."""
    n = len(offsets) - 1
    out_off = np.zeros(n + 1, np.int64)
    for i in range(n):
        m = offsets[i + 1] - offsets[i] if keep_row[i] else 0
        out_off[i + 1] = out_off[i] + min(m, k)
    out_mz = np.empty(out_off[-1], np.float32)
    out_it = np.empty(out_off[-1], np.float32)
    for i in range(n):
        if not keep_row[i]:
            continue
        a, b = offsets[i], offsets[i + 1]
        o = out_off[i]
        if b - a <= k:
            idx = np.arange(a, b)
        else:
            idx = a + np.argsort(-it[a:b], kind="mergesort")[:k]
            idx = np.sort(idx)
        for j in range(len(idx)):
            out_mz[o + j] = mz[idx[j]]
            out_it[o + j] = it[idx[j]]
    return out_off, out_mz, out_it


def row_group_peaks(table):
    """(offsets, mz, intensity) as float64 numpy arrays for one pyarrow row group."""
    mz_col = table.column("ms2_mzs").combine_chunks()
    it_col = table.column("ms2_normalized_intensities").combine_chunks()
    o = mz_col.offsets.to_numpy().astype(np.int64)
    o -= o[0]
    return (o, mz_col.flatten().to_numpy().astype(np.float64),
            it_col.flatten().to_numpy().astype(np.float64))


KAGGLE_INPUT = Path("/kaggle/input")
LIBRARY_META = ["adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev", "ingest_lib"]


def locate(env: str, name: str) -> Path:
    """Path from env var, else the first file called `name` under /kaggle/input."""
    if env in os.environ:
        return Path(os.environ[env])
    hits = sorted(KAGGLE_INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {KAGGLE_INPUT}")
    return hits[0]


def write_library(train: Path, pool_keys: np.ndarray, out_dir: Path, holdout_lib: str | None = None,
                  holdout_keys: frozenset[str] = frozenset()) -> int:
    """Train spectra → out_dir/library_meta.parquet + library_peaks.npz (cache format).

    pool_keys: sorted key14 array of pool.parquet (row order = pool_idx).
    holdout_lib: drop every spectrum (any library) of the structures in this ingest_lib, e.g.
    "enveda-np-examples" to train models that stay leak-free on the validation split.
    holdout_keys: also drop every spectrum of these structures (e.g. the ranker split).
    """
    pf = pq.ParquetFile(train)
    meta = pf.read(columns=["inchikey14", "ingest_lib", *LIBRARY_META]).to_pandas()
    held = set(holdout_keys)
    if holdout_lib is not None:
        held |= set(meta.inchikey14[meta.ingest_lib == holdout_lib])
    keep = ~meta.inchikey14.isin(held).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    pool_idx = np.searchsorted(pool_keys, meta.inchikey14.to_numpy())
    assert (pool_keys[np.minimum(pool_idx, len(pool_keys) - 1)] == meta.inchikey14.to_numpy()).all()

    offs, mzs, its = [np.zeros(1, np.int64)], [], []
    row0 = 0
    for g in range(pf.num_row_groups):
        o, mz, it = row_group_peaks(pf.read_row_group(g, columns=["ms2_mzs", "ms2_normalized_intensities"]))
        k = keep[row0:row0 + len(o) - 1]
        oo, om, oi = topk_csr(o, mz, it, k, TOPK)
        offs.append(oo[1:][k] + offs[-1][-1])
        mzs.append(om)
        its.append(oi)
        row0 += len(o) - 1
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "library_peaks.npz", offsets=np.concatenate(offs),
             mz=np.concatenate(mzs), intensity=np.concatenate(its))
    lib = meta[LIBRARY_META].copy()
    lib.insert(0, "pool_idx", pool_idx)
    lib.to_parquet(out_dir / "library_meta.parquet", index=False)
    return len(meta)
