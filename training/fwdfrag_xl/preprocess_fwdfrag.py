#!/usr/bin/env python3
"""Fast parallel preprocessor for FwdFrag-XL-55M.

Precomputes MAGMa v2 bond-cleavage subgraphs (max 255 frags/mol) + 2D graphs for ALL ~275k
unique canonical molecules in ~90-180s on 16+ CPUs, streams all ~2.5M spectra into compact CSR
arrays (~1.2 GB total RAM), strictly enforces ZERO leak on R1 clean127/partb66, and builds
r1_fwdfrag_cache.pt for fast live OOD RAW R1 evaluation!
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

import magma_v2_kit as mk
import v6_phys_kit as kit6

NP_RICH_LIBS = frozenset(("riken", "gnps", "enveda-np-examples", "extlib"))

_TAUT = None


def _canon_ik14(smi: str) -> str | None:
    global _TAUT
    if _TAUT is None:
        _TAUT = rdMolStandardize.TautomerEnumerator()
        _TAUT.SetMaxTautomers(32)
        _TAUT.SetMaxTransforms(32)
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    if m is None:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        try:
            m = _TAUT.Canonicalize(m)
        except Exception:
            pass
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def _mol_worker(args):
    raw_ik, smi = args
    canon_ik = _canon_ik14(smi)
    if not canon_ik:
        return None
    g = kit6.smiles_to_graph(smi, max_atoms=96)
    if g is None:
        return None
    fi = mk.enumerate_cleavage_v2(smi, max_frags_out=255, return_masks=True)
    if fi is None or len(fi["mass"]) == 0:
        return None
    return (
        raw_ik,
        canon_ik,
        g,
        int(fi["n_atoms"]),
        float(fi["tot_mass"]),
        fi["mass"].astype(np.float32, copy=False),
        fi["cost"].astype(np.float16, copy=False),
        fi["depth"].astype(np.uint8, copy=False),
        fi["mask_lo"].astype(np.uint64, copy=False),
        fi["mask_hi"].astype(np.uint32, copy=False),
    )


def _r1_cand_worker(smi: str):
    g = kit6.smiles_to_graph(smi, max_atoms=96)
    fi = mk.enumerate_cleavage_v2(smi, max_frags_out=255, return_masks=True)
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    if g is None or fi is None or m is None:
        return None
    elem = np.array([kit6.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in m.GetAtoms()][: int(fi["n_atoms"])], dtype=np.uint8)
    return g, fi, elem


def _extract_top_peaks(mz_arr, it_arr, max_peaks: int = 128):
    mz = kit6.array_value(mz_arr)
    it = kit6.array_value(it_arr)
    if len(mz) != len(it) or len(mz) < 3:
        return None
    ok = np.isfinite(mz) & np.isfinite(it) & (mz >= 40.0) & (it > 0.0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return None
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    if len(mz) > max_peaks:
        sel = np.argsort(-it, kind="stable")[:max_peaks]
        mz, it = mz[sel], it[sel]
    ord_m = np.argsort(mz, kind="stable")
    mz, it = mz[ord_m], it[ord_m]
    return mz.astype(np.float32, copy=False), it.astype(np.float16, copy=False)


def build_r1_fwdfrag_cache(r1_dir: Path, out_path: Path, workers: int = 8):
    t0 = time.time()
    st = pickle.load(open(r1_dir / "c2_state.pkl", "rb"))
    top25_by_mid = st["_top25_by_mid"]
    slices = json.load(open(r1_dir / "slices.json"))
    slices["np_clean58"] = sorted(set(slices["clean127"]) & set(slices["npA"]))
    keys_map = json.load(open(r1_dir / "keys.json"))
    truth_keys = json.load(open(r1_dir / "truth_keys.json"))

    uniq_smis = sorted({s for cs in top25_by_mid.values() for s in cs})
    with mp.Pool(processes=workers) as pool:
        res_l = pool.map(_r1_cand_worker, uniq_smis, chunksize=64)

    gcache, fcache, elcache = {}, {}, {}
    for s, res in zip(uniq_smis, res_l):
        if res is not None:
            gcache[s], fcache[s], elcache[s] = res

    df = pd.read_parquet(r1_dir / "effective_query_spectra.parquet")
    qgroups = {}
    for mid, grp in df.groupby("molecule_id"):
        mid_s = str(mid)
        if mid_s not in top25_by_mid:
            continue
        cgroups = collections.defaultdict(list)
        for r in list(grp.itertuples(index=False))[:32]:
            try:
                prec = float(r.precursor_mz)
                if not np.isfinite(prec) or prec <= 0:
                    continue
                mz = kit6.array_value(r.ms2_mzs).astype(np.float64)
                it = kit6.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = kit6.adduct_to_index(ad)
                pol_f = kit6.parse_pol(getattr(r, "ionization_mode", ""), ad)
                pol_i = 1 if pol_f >= 0.0 else -1
                cev, cek = kit6.parse_ce(getattr(r, "collision_energy_ev", None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            except Exception:
                continue
        if cgroups:
            qgroups[mid_s] = dict(cgroups)

    cache = {
        "top25_by_mid": top25_by_mid,
        "slices": slices,
        "keys_map": keys_map,
        "truth_keys": truth_keys,
        "gcache": gcache,
        "fcache": fcache,
        "elcache": elcache,
        "qgroups": qgroups,
    }
    torch.save(cache, out_path)
    print(f"[r1_fwdfrag_cache] {len(qgroups)}/{len(top25_by_mid)} mols, {len(gcache)}/{len(uniq_smis)} valid cands in {time.time()-t0:.1f}s", flush=True)


def _stream_rg_worker(args):
    train_pq, rg, raw_to_mol_idx, ad_to_id = args
    pf = pq.ParquetFile(str(train_pq))
    cols = [
        "inchikey14",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "precursor_mz",
        "adduct",
        "ionization_mode",
        "collision_energy_ev",
        "ingest_lib",
    ]
    tab = pf.read_row_group(rg, columns=cols)
    mz_c, it_c = [], []
    lens, mols, precs, aids, ad_sids, pols, ces, ceks, tiers = [], [], [], [], [], [], [], [], []
    for ik, mz_a, it_a, pr, ad, pl, ce_v, lib in zip(
        tab.column("inchikey14").to_pylist(),
        tab.column("ms2_mzs").to_pylist(),
        tab.column("ms2_normalized_intensities").to_pylist(),
        tab.column("precursor_mz").to_pylist(),
        tab.column("adduct").to_pylist(),
        tab.column("ionization_mode").to_pylist(),
        tab.column("collision_energy_ev").to_pylist(),
        tab.column("ingest_lib").to_pylist(),
    ):
        mi = raw_to_mol_idx.get(ik)
        if mi is None or pr is None:
            continue
        try:
            prf = float(pr)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(prf) or prf <= 50.0:
            continue
        pk = _extract_top_peaks(mz_a, it_a, max_peaks=128)
        if pk is None:
            continue
        m_arr, i_arr = pk
        ad_s = kit6.canonical_adduct(str(ad or ""))
        aid = kit6.adduct_to_index(ad_s)
        asid = ad_to_id.get(ad_s, 0)
        pol_f = kit6.parse_pol(pl, ad_s)
        pol_i = 1 if pol_f >= 0.0 else -1
        ce_f, cek_f = kit6.parse_ce(ce_v)
        lib_s = str(lib or "")
        t_i = 0 if lib_s == "enveda-180" else (2 if lib_s in NP_RICH_LIBS else 1)

        mz_c.append(m_arr)
        it_c.append(i_arr)
        lens.append(len(m_arr))
        mols.append(mi)
        precs.append(prf)
        aids.append(aid)
        ad_sids.append(asid)
        pols.append(pol_i)
        ces.append(float(np.clip(ce_f, 0.0, 200.0)))
        ceks.append(1 if cek_f > 0.5 else 0)
        tiers.append(t_i)

    return (
        np.concatenate(mz_c) if mz_c else np.zeros(0, dtype=np.float32),
        np.concatenate(it_c) if it_c else np.zeros(0, dtype=np.float16),
        np.array(lens, dtype=np.int32),
        np.array(mols, dtype=np.int32),
        np.array(precs, dtype=np.float32),
        np.array(aids, dtype=np.uint8),
        np.array(ad_sids, dtype=np.uint8),
        np.array(pols, dtype=np.int8),
        np.array(ces, dtype=np.float16),
        np.array(ceks, dtype=np.uint8),
        np.array(tiers, dtype=np.uint8),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", type=Path, required=True)
    ap.add_argument("--r1-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(16, max(4, (mp.cpu_count() or 8) - 1)))
    args = ap.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    slices = json.load(open(args.r1_dir / "slices.json"))
    truth_keys = json.load(open(args.r1_dir / "truth_keys.json"))
    clean_r1_mids = set(slices["clean127"]) | set(slices["partb66"])
    clean_r1_ik14 = {str(truth_keys[m]) for m in clean_r1_mids if m in truth_keys and truth_keys[m]}

    build_r1_fwdfrag_cache(args.r1_dir, args.out_dir / "r1_fwdfrag_cache.pt", workers=args.workers)

    # 1. Scan unique molecules in train.parquet
    t0 = time.time()
    raw_ik_to_smi = {}
    pf = pq.ParquetFile(str(args.train_parquet))
    for rg in range(pf.num_row_groups):
        tab = pf.read_row_group(rg, columns=["inchikey14", "normalized_smiles"])
        for ik, smi in zip(tab.column("inchikey14").to_pylist(), tab.column("normalized_smiles").to_pylist()):
            if ik and smi and ik not in raw_ik_to_smi and ik not in clean_r1_ik14:
                raw_ik_to_smi[ik] = smi
    print(f"[scan] {len(raw_ik_to_smi)} unique raw ik14 in {time.time()-t0:.1f}s", flush=True)

    # 2. Parallel 2D graph + MAGMa v2 cleavage enumeration for ALL ~275k molecules!
    t0 = time.time()
    items = sorted(raw_ik_to_smi.items())
    canon_to_mol_idx = {}
    raw_to_mol_idx = {}

    a_feat_l, e_src_l, e_dst_l, e_feat_l = [], [], [], []
    a_lens, e_lens = [], []
    f_mass_l, f_cost_l, f_depth_l, f_mlo_l, f_mhi_l = [], [], [], [], []
    f_lens, n_atoms_l, tot_mass_l = [], [], []
    n_excl = 0

    with mp.Pool(processes=args.workers) as pool:
        for done_i, res in enumerate(pool.imap(_mol_worker, items, chunksize=128), 1):
            if res is None:
                continue
            raw_ik, canon_ik, g, na, tm, fm, fc, fd, mlo, mhi = res
            if canon_ik in clean_r1_ik14:
                n_excl += 1
                continue
            idx = canon_to_mol_idx.get(canon_ik)
            if idx is None:
                idx = len(a_lens)
                canon_to_mol_idx[canon_ik] = idx
                af, es, ed, ef = g
                a_feat_l.append(af)
                a_lens.append(af.shape[0])
                e_src_l.append(es)
                e_dst_l.append(ed)
                e_feat_l.append(ef)
                e_lens.append(len(es))
                f_mass_l.append(fm)
                f_cost_l.append(fc)
                f_depth_l.append(fd)
                f_mlo_l.append(mlo)
                f_mhi_l.append(mhi)
                f_lens.append(len(fm))
                n_atoms_l.append(na)
                tot_mass_l.append(tm)
            raw_to_mol_idx[raw_ik] = idx
            if done_i % 50000 == 0:
                print(f"[cleave] {done_i}/{len(items)} -> M={len(a_lens)} ({time.time()-t0:.1f}s)", flush=True)

    M = len(a_lens)
    print(f"[cleave done] M={M} (excl={n_excl}) in {time.time()-t0:.1f}s", flush=True)

    a_ptr = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(a_lens, out=a_ptr[1:])
    e_ptr = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(e_lens, out=e_ptr[1:])
    f_ptr = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(f_lens, out=f_ptr[1:])

    np.save(args.out_dir / "mol_atom_ptr.npy", a_ptr)
    np.save(args.out_dir / "mol_atom_feat.npy", np.concatenate(a_feat_l, axis=0))
    np.save(args.out_dir / "mol_edge_ptr.npy", e_ptr)
    np.save(args.out_dir / "mol_edge_src.npy", np.concatenate(e_src_l, axis=0))
    np.save(args.out_dir / "mol_edge_dst.npy", np.concatenate(e_dst_l, axis=0))
    np.save(args.out_dir / "mol_edge_feat.npy", np.concatenate(e_feat_l, axis=0))
    np.save(args.out_dir / "mol_frag_ptr.npy", f_ptr)
    np.save(args.out_dir / "mol_frag_mass.npy", np.concatenate(f_mass_l, axis=0))
    np.save(args.out_dir / "mol_frag_cost.npy", np.concatenate(f_cost_l, axis=0))
    np.save(args.out_dir / "mol_frag_depth.npy", np.concatenate(f_depth_l, axis=0))
    np.save(args.out_dir / "mol_frag_mlo.npy", np.concatenate(f_mlo_l, axis=0))
    np.save(args.out_dir / "mol_frag_mhi.npy", np.concatenate(f_mhi_l, axis=0))
    np.save(args.out_dir / "mol_n_atoms.npy", np.array(n_atoms_l, dtype=np.uint8))
    np.save(args.out_dir / "mol_tot_mass.npy", np.array(tot_mass_l, dtype=np.float32))
    del a_feat_l, e_src_l, e_dst_l, e_feat_l, f_mass_l, f_cost_l, f_depth_l, f_mlo_l, f_mhi_l

    # 3. Stream all spectra in parallel
    t0 = time.time()
    ad_vocab = [""] + list(kit6.ADDUCTS_V4)
    ad_to_id = {a: i for i, a in enumerate(ad_vocab)}
    (args.out_dir / "ad_vocab.json").write_text(json.dumps(ad_vocab))

    n_rg = pf.num_row_groups
    rg_args = [(args.train_parquet, rg, raw_to_mol_idx, ad_to_id) for rg in range(n_rg)]
    with mp.Pool(processes=min(8, args.workers)) as pool:
        results = pool.map(_stream_rg_worker, rg_args)

    spec_mz = np.concatenate([r[0] for r in results])
    spec_it = np.concatenate([r[1] for r in results])
    spec_lens = np.concatenate([r[2] for r in results])
    spec_mol = np.concatenate([r[3] for r in results])
    spec_prec = np.concatenate([r[4] for r in results])
    spec_aid = np.concatenate([r[5] for r in results])
    spec_asid = np.concatenate([r[6] for r in results])
    spec_pol = np.concatenate([r[7] for r in results])
    spec_ce = np.concatenate([r[8] for r in results])
    spec_cek = np.concatenate([r[9] for r in results])
    spec_tier = np.concatenate([r[10] for r in results])
    del results

    S = len(spec_mol)
    spec_ptr = np.zeros(S + 1, dtype=np.int64)
    np.cumsum(spec_lens, out=spec_ptr[1:])
    print(f"[stream parallel] S={S} spectra, peaks={len(spec_mz)} in {time.time()-t0:.1f}s", flush=True)

    np.save(args.out_dir / "spec_ptr.npy", spec_ptr)
    np.save(args.out_dir / "spec_mz.npy", spec_mz)
    np.save(args.out_dir / "spec_it.npy", spec_it)
    np.save(args.out_dir / "spec_mol.npy", spec_mol)
    np.save(args.out_dir / "spec_prec.npy", spec_prec)
    np.save(args.out_dir / "spec_aid.npy", spec_aid)
    np.save(args.out_dir / "spec_asid.npy", spec_asid)
    np.save(args.out_dir / "spec_pol.npy", spec_pol)
    np.save(args.out_dir / "spec_ce.npy", spec_ce)
    np.save(args.out_dir / "spec_cek.npy", spec_cek)
    np.save(args.out_dir / "spec_tier.npy", spec_tier)

    # Per-molecule CSR indices + tier
    order_all = np.argsort(spec_mol, kind="mergesort").astype(np.int32)
    counts_all = np.bincount(spec_mol, minlength=M)
    mol_spec_ptr = np.zeros(M + 1, dtype=np.int32)
    np.cumsum(counts_all, out=mol_spec_ptr[1:])

    real_idx = np.nonzero(spec_tier > 0)[0].astype(np.int32)
    real_mols = spec_mol[real_idx]
    r_ord = np.argsort(real_mols, kind="mergesort")
    mol_real_idx = real_idx[r_ord]
    counts_real = np.bincount(real_mols, minlength=M)
    mol_real_ptr = np.zeros(M + 1, dtype=np.int32)
    np.cumsum(counts_real, out=mol_real_ptr[1:])

    mol_tier = np.zeros(M, dtype=np.uint8)
    np.maximum.at(mol_tier, spec_mol, spec_tier)

    np.save(args.out_dir / "mol_spec_ptr.npy", mol_spec_ptr)
    np.save(args.out_dir / "mol_spec_idx.npy", order_all)
    np.save(args.out_dir / "mol_real_ptr.npy", mol_real_ptr)
    np.save(args.out_dir / "mol_real_idx.npy", mol_real_idx)
    np.save(args.out_dir / "mol_tier.npy", mol_tier)

    meta = {
        "n_mols": M,
        "n_valid_mols": int((counts_all > 0).sum()),
        "n_tier0_e180": int((mol_tier == 0).sum()),
        "n_tier1_real": int((mol_tier == 1).sum()),
        "n_tier2_np_rich": int((mol_tier == 2).sum()),
        "n_spectra": S,
        "n_frags_total": int(f_ptr[-1]),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[DONE] {json.dumps(meta)} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
