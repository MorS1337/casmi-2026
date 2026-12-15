"""Build the validation cache from train.parquet + COCONUT (run once; deterministic).

Split (np-examples, "structure known, spectra unseen"; also the class-3 situation, since
249/250 truths exist in COCONUT as spectrum-less candidates):
  queries  = every enveda-np-examples spectrum (250 structures, timsTOF, host-measured)
  pool     = every distinct train structure ∪ every COCONUT structure (inchikey14), the
             same candidate space a submission searches (~62% spectrum-less)
  library  = every train spectrum except those of the 250 query structures       (cache/)
  class2   = every train spectrum except the np-examples spectra themselves      (cache/class2/)
             (truths keep their riken/gnps/... spectra: test class 2, structure known elsewhere)

Outputs in cache/:
  VERSION                 cache format/split version (autoresearch.sh requires version 3)
  pool.parquet            key14, smiles, mass (RDKit exact mass); sorted by key14
  pool_fp.npy             uint8 [n_pool, 256] packed Morgan r=2 2048-bit fingerprints
  library_meta.parquet    one row per library spectrum (pool_idx, adduct, mode, ...)
  library_peaks.npz       CSR peaks (top-128 by intensity, m/z sorted): offsets, mz, intensity
  val_queries.parquet     test.parquet-shaped queries with molecule_id
  labels/val_labels.parquet  molecule_id -> key14 (evaluate.py only)
"""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from library import TOPK, row_group_peaks, topk_csr

RDLogger.DisableLog("rdApp.*")

VERSION = "3"
TRAIN = Path("train.parquet")
COCONUT = Path("external/coconut_csv_lite-10-2026.csv")
COCONUT_URL = "https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip"
CACHE = Path("cache")
VAL_LIB = "enveda-np-examples"
META_COLS = [
    "ingest_lib", "inchikey14", "adduct", "ionization_mode", "instrument_type",
    "precursor_mz", "collision_energy_orig", "collision_energy_ev",
    "collision_energy_orig_units", "base_peak_intensity",
]


def featurize(smiles: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RDKit InChIKey14 (None if unparseable), exact mass, packed Morgan r2 2048 per SMILES."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    keys = np.full(len(smiles), None, object)
    mass = np.full(len(smiles), np.nan)
    fps = np.zeros((len(smiles), 256), np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        keys[i] = Chem.MolToInchiKey(mol)[:14] or None
        mass[i] = rdMolDescriptors.CalcExactMolWt(mol)
        fps[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
    return keys, mass, fps


def build_pool(meta: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Train structures (host key14) plus COCONUT structures not already present, sorted by key14."""
    train = (meta.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]]
             .rename(columns={"inchikey14": "key14", "normalized_smiles": "smiles"}))
    _, train_mass, train_fps = featurize(train.smiles)
    train["mass"] = train_mass

    if not COCONUT.exists():
        raise SystemExit(f"missing {COCONUT}: download and unzip {COCONUT_URL} into {COCONUT.parent}/")
    coco = pd.read_csv(COCONUT, usecols=["canonical_smiles"]).rename(columns={"canonical_smiles": "smiles"})
    coco_keys, coco_mass, coco_fps = featurize(coco.smiles)
    coco["key14"], coco["mass"] = coco_keys, coco_mass
    new = coco.key14.notna().to_numpy() & ~coco.key14.isin(set(train.key14)).to_numpy()
    new &= ~coco.key14.duplicated().to_numpy()
    print(f"COCONUT {len(coco)} rows, {coco.key14.isna().sum()} unparseable, {new.sum()} new structures")

    pool = pd.concat([train, coco.loc[new, ["key14", "smiles", "mass"]]], ignore_index=True)
    fps = np.concatenate([train_fps, coco_fps[new]])
    order = np.argsort(pool.key14.to_numpy(), kind="stable")
    pool = pool.iloc[order].reset_index(drop=True)
    print(f"pool {len(pool)} structures ({len(train)} train), {pool.mass.isna().sum()} without mass")
    return pool, fps[order]


def main():
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    (CACHE / "labels").mkdir(exist_ok=True)
    pf = pq.ParquetFile(TRAIN)
    meta = pf.read(columns=META_COLS + ["normalized_smiles"]).to_pandas()
    print(f"meta {len(meta)} rows {time.time() - t0:.0f}s")

    pool, fps = build_pool(meta)
    np.save(CACHE / "pool_fp.npy", fps)
    pool.to_parquet(CACHE / "pool.parquet", index=False)
    print(f"pool done {time.time() - t0:.0f}s")

    is_val = (meta.ingest_lib == VAL_LIB).to_numpy()
    # Mask "hidden": every spectrum of the truth structures leaves the library (class-3-like).
    # Mask "class2": only the np-examples spectra leave; the truths' other-library spectra stay,
    # as for a test molecule whose structure is known from another instrument.
    masks = {CACHE: ~meta.inchikey14.isin(set(meta.inchikey14[is_val])).to_numpy(),
             CACHE / "class2": ~is_val}
    for d, m in masks.items():
        print(f"library {d}: {m.sum()} / {len(meta)} spectra")

    # Library peaks (top-K) per mask and full query peaks, streamed per row group.
    csr = {d: ([np.zeros(1, np.int64)], [], []) for d in masks}
    q_tables = []
    row0 = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["ms2_mzs", "ms2_normalized_intensities"])
        n = t.num_rows
        o, mz, it = row_group_peaks(t)
        for d, m in masks.items():
            offs, mzs, its = csr[d]
            keep = m[row0:row0 + n]
            oo, om, oi = topk_csr(o, mz, it, keep, TOPK)
            offs.append(oo[1:][keep] + offs[-1][-1])
            mzs.append(om)
            its.append(oi)
        qmask = is_val[row0:row0 + n]
        if qmask.any():
            q_tables.append(t.filter(pa.array(qmask)).append_column(
                "row", pa.array(np.nonzero(qmask)[0] + row0)))
        row0 += n
        print(f"  row group {g + 1}/{pf.num_row_groups} {time.time() - t0:.0f}s")

    key_to_idx = pd.Series(np.arange(len(pool)), index=pool.key14)
    for d, m in masks.items():
        d.mkdir(exist_ok=True)
        if d != CACHE:
            for name in ("pool.parquet", "pool_fp.npy"):
                (d / name).unlink(missing_ok=True)
                (d / name).symlink_to(Path("..") / name)
        offs, mzs, its = csr[d]
        offsets = np.concatenate(offs)
        np.savez(d / "library_peaks.npz", offsets=offsets,
                 mz=np.concatenate(mzs), intensity=np.concatenate(its))
        lib = meta.loc[m, META_COLS].reset_index(drop=True)
        lib.insert(0, "pool_idx", key_to_idx[lib.inchikey14].to_numpy())
        lib = lib.drop(columns="inchikey14")
        lib.to_parquet(d / "library_meta.parquet", index=False)
        assert len(offsets) == len(lib) + 1

    # Queries shaped like test.parquet; molecule ids opaque.
    q = pa.concat_tables(q_tables).to_pandas()
    qm = meta.iloc[q.row.to_numpy()].reset_index(drop=True)
    mol_id = qm.inchikey14.map(lambda k: "v_" + hashlib.md5(("mol" + k).encode()).hexdigest()[:6])
    queries = pd.DataFrame({
        "molecule_id": mol_id,
        "spectrum_id": ["vs_%05d" % i for i in range(len(qm))],
        "ms2_mzs": q.ms2_mzs, "ms2_normalized_intensities": q.ms2_normalized_intensities,
        "base_peak_intensity": qm.base_peak_intensity, "adduct": qm.adduct,
        "ionization_mode": qm.ionization_mode, "instrument_type": qm.instrument_type,
        "precursor_mz": qm.precursor_mz, "collision_energy_orig": qm.collision_energy_orig,
        "collision_energy_ev": qm.collision_energy_ev,
        "collision_energy_orig_units": qm.collision_energy_orig_units,
    })
    queries.to_parquet(CACHE / "val_queries.parquet", index=False)
    labels = (pd.DataFrame({"molecule_id": mol_id, "key14": qm.inchikey14})
              .drop_duplicates().sort_values("molecule_id"))
    assert labels.molecule_id.is_unique
    labels.to_parquet(CACHE / "labels" / "val_labels.parquet", index=False)
    print(f"queries {len(queries)} spectra / {len(labels)} molecules; done {time.time() - t0:.0f}s")
    (CACHE / "VERSION").write_text(VERSION + "\n")


if __name__ == "__main__":
    main()
