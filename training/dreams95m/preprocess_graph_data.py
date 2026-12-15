#!/usr/bin/env python3
"""Fast 16-CPU preprocessor for DreaMS-Graph-95M (2D molecular graphs + Morgan/MACCS/Phys + 2.54M spectra).

Builds deterministic cache_graph/ in ~90-120s on 16 CPUs with:
  - Compact CSR 2D graphs for all ~274k unique canonical molecules (~100 MB RAM!)
  - Per-molecule library tier (0=enveda-180 synthetic, 1=real metabolomics, 2=NP-rich riken/gnps/enveda-np)
  - Strict ZERO leak against R1 clean127/partb66
  - Pre-featurized R1 eval graph cache (r1_graph_eval_cache.pt) for 0.6s live OOD evaluation!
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

from dreams_graph import MAX_GRAPH_ATOMS, smiles_to_graph_arrays
from mol_featurizer import (
    adduct_to_index,
    array_value,
    featurize_smiles,
    parse_ce,
    parse_pol,
    spec_to_dreams_tensor,
)

NP_RICH_LIBS = frozenset(("riken", "gnps", "enveda-np-examples", "extlib"))


def _featurize_with_graph(args):
    raw_ik14, smi = args
    res = featurize_smiles(smi, canonicalize_tautomer=True)
    if res is None:
        return None
    fp_p, mac_p, phys21, mass, form, canon_ik14 = res
    gr = smiles_to_graph_arrays(smi, max_atoms=MAX_GRAPH_ATOMS)
    if gr is None:
        return None
    return raw_ik14, canon_ik14, fp_p, mac_p, phys21, mass, form, gr


def _featurize_r1_cand(smi: str):
    res = featurize_smiles(smi, canonicalize_tautomer=True)
    gr = smiles_to_graph_arrays(smi, max_atoms=MAX_GRAPH_ATOMS)
    if res is None or gr is None:
        return None
    return res[0], res[1], res[2], gr


def _pack_graphs_to_csr(graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]):
    M = len(graphs)
    atom_ptr = np.zeros(M + 1, dtype=np.int64)
    edge_ptr = np.zeros(M + 1, dtype=np.int64)
    for i, (af, es, ed, ef) in enumerate(graphs):
        atom_ptr[i + 1] = atom_ptr[i] + af.shape[0]
        edge_ptr[i + 1] = edge_ptr[i] + len(es)
    atom_feat = np.concatenate([g[0] for g in graphs], axis=0) if atom_ptr[-1] > 0 else np.zeros((1, 8), dtype=np.uint8)
    edge_src = np.concatenate([g[1] for g in graphs], axis=0) if edge_ptr[-1] > 0 else np.zeros(0, dtype=np.uint8)
    edge_dst = np.concatenate([g[2] for g in graphs], axis=0) if edge_ptr[-1] > 0 else np.zeros(0, dtype=np.uint8)
    edge_feat = np.concatenate([g[3] for g in graphs], axis=0) if edge_ptr[-1] > 0 else np.zeros(0, dtype=np.uint8)
    return atom_ptr, atom_feat, edge_ptr, edge_src, edge_dst, edge_feat


def _extract_top_peaks(mz_arr, it_arr, max_peaks: int = 100):
    mz = array_value(mz_arr)
    it = array_value(it_arr)
    if len(mz) != len(it) or len(mz) < 2:
        return None
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 2:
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


def build_r1_graph_cache(r1_dir: Path, out_path: Path, n_peaks: int = 100, neg_shift: bool = True, workers: int = 8):
    t0 = time.time()
    st = pickle.load(open(r1_dir / "c2_state.pkl", "rb"))
    top25_by_mid = st["_top25_by_mid"]
    slices = json.load(open(r1_dir / "slices.json"))
    slices["np_clean58"] = sorted(set(slices["clean127"]) & set(slices["npA"]))
    keys_map = json.load(open(r1_dir / "keys.json"))
    truth_keys = json.load(open(r1_dir / "truth_keys.json"))

    uniq_smis = sorted({s for cs in top25_by_mid.values() for s in cs})
    with mp.Pool(processes=workers) as pool:
        feats = pool.map(_featurize_r1_cand, uniq_smis, chunksize=64)

    smi_to_idx = {}
    fp_list, mac_list, phys_list, gr_list = [], [], [], []
    for s, res in zip(uniq_smis, feats):
        if res is not None:
            fp_p, mac_p, phys21, gr = res
            smi_to_idx[s] = len(fp_list)
            fp_list.append(fp_p)
            mac_list.append(mac_p)
            phys_list.append(phys21)
            gr_list.append(gr)

    a_ptr, a_feat, e_ptr, e_src, e_dst, e_feat = _pack_graphs_to_csr(gr_list)

    df = pd.read_parquet(r1_dir / "effective_query_spectra.parquet")
    spec_tensors, spec_ad, spec_pol, spec_ce, spec_cek, spec_mids = [], [], [], [], [], []
    for r in df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in top25_by_mid:
            continue
        prec = float(r.precursor_mz)
        if not math.isfinite(prec) or prec <= 0.0:
            continue
        mz = array_value(r.ms2_mzs)
        it = array_value(r.ms2_normalized_intensities)
        if len(mz) != len(it) or len(mz) < 2:
            continue
        ad_str = str(getattr(r, "adduct", "") or "")
        pol = parse_pol(getattr(r, "ionization_mode", ""), ad_str)
        ce, cek = parse_ce(getattr(r, "collision_energy_ev", None))
        tens = spec_to_dreams_tensor(mz, it, prec, pol, n_peaks=n_peaks, neg_shift=neg_shift, aug=False)
        spec_tensors.append(tens)
        spec_ad.append(adduct_to_index(ad_str))
        spec_pol.append(pol)
        spec_ce.append(ce)
        spec_cek.append(cek)
        spec_mids.append(mid)

    cache = {
        "top25_by_mid": top25_by_mid,
        "slices": slices,
        "keys_map": keys_map,
        "truth_keys": truth_keys,
        "smi_to_idx": smi_to_idx,
        "cand_fp_packed": np.stack(fp_list, axis=0),
        "cand_maccs_packed": np.stack(mac_list, axis=0),
        "cand_phys": np.stack(phys_list, axis=0),
        "cand_atom_ptr": a_ptr,
        "cand_atom_feat": a_feat,
        "cand_edge_ptr": e_ptr,
        "cand_edge_src": e_src,
        "cand_edge_dst": e_dst,
        "cand_edge_feat": e_feat,
        "spec_tensors": np.stack(spec_tensors, axis=0),
        "spec_ad": np.array(spec_ad, dtype=np.int64),
        "spec_pol": np.array(spec_pol, dtype=np.float32),
        "spec_ce": np.array(spec_ce, dtype=np.float32),
        "spec_cek": np.array(spec_cek, dtype=np.float32),
        "spec_mids": spec_mids,
    }
    torch.save(cache, out_path)
    print(f"[r1_graph_cache] {len(top25_by_mid)} mols, {len(spec_mids)} specs, {len(fp_list)} valid cands in {time.time()-t0:.1f}s", flush=True)


def _stream_rg_worker(args):
    train_pq, rg, raw_to_mol_idx, max_peaks = args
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
    lens, mols, precs, ads, pols, ces, ceks, tiers = [], [], [], [], [], [], [], []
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
        if not math.isfinite(prf) or prf <= 0.0:
            continue
        pk = _extract_top_peaks(mz_a, it_a, max_peaks=max_peaks)
        if pk is None:
            continue
        m_arr, i_arr = pk
        ad_s = str(ad or "")
        p_i = parse_pol(pl, ad_s)
        ce_f, cek_f = parse_ce(ce_v)
        lib_s = str(lib or "")
        t_i = 0 if lib_s == "enveda-180" else (2 if lib_s in NP_RICH_LIBS else 1)
        mz_c.append(m_arr)
        it_c.append(i_arr)
        lens.append(len(m_arr))
        mols.append(mi)
        precs.append(prf)
        ads.append(adduct_to_index(ad_s))
        pols.append(p_i)
        ces.append(ce_f)
        ceks.append(1 if cek_f > 0.5 else 0)
        tiers.append(t_i)
    return (
        np.concatenate(mz_c) if mz_c else np.zeros(0, dtype=np.float32),
        np.concatenate(it_c) if it_c else np.zeros(0, dtype=np.float16),
        np.array(lens, dtype=np.int32),
        np.array(mols, dtype=np.int32),
        np.array(precs, dtype=np.float32),
        np.array(ads, dtype=np.uint8),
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
    ap.add_argument("--max-peaks", type=int, default=100)
    args = ap.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    slices = json.load(open(args.r1_dir / "slices.json"))
    truth_keys = json.load(open(args.r1_dir / "truth_keys.json"))
    clean_r1_mids = set(slices["clean127"]) | set(slices["partb66"])
    clean_r1_ik14 = {str(truth_keys[m]) for m in clean_r1_mids if m in truth_keys and truth_keys[m]}

    build_r1_graph_cache(args.r1_dir, args.out_dir / "r1_graph_eval_cache.pt", n_peaks=args.max_peaks, workers=args.workers)

    # 1. Scan unique molecules
    t0 = time.time()
    raw_ik_to_smi = {}
    pf = pq.ParquetFile(str(args.train_parquet))
    for rg in range(pf.num_row_groups):
        tab = pf.read_row_group(rg, columns=["inchikey14", "normalized_smiles"])
        for ik, smi in zip(tab.column("inchikey14").to_pylist(), tab.column("normalized_smiles").to_pylist()):
            if ik and smi and ik not in raw_ik_to_smi and ik not in clean_r1_ik14:
                raw_ik_to_smi[ik] = smi
    print(f"[scan] {len(raw_ik_to_smi)} unique raw ik14 in {time.time()-t0:.1f}s", flush=True)

    # 2. Parallel RDKit + 2D Graph featurization
    t0 = time.time()
    items = sorted(raw_ik_to_smi.items())
    canon_to_mol_idx = {}
    raw_to_mol_idx = {}
    fp_list, mac_list, phys_list, mass_list, form_list, gr_list = [], [], [], [], [], []
    n_excl = 0

    with mp.Pool(processes=args.workers) as pool:
        for res in pool.imap(_featurize_with_graph, items, chunksize=256):
            if res is None:
                continue
            raw_ik, canon_ik, fp_p, mac_p, phys21, mass, form, gr = res
            if canon_ik in clean_r1_ik14:
                n_excl += 1
                continue
            idx = canon_to_mol_idx.get(canon_ik)
            if idx is None:
                idx = len(fp_list)
                canon_to_mol_idx[canon_ik] = idx
                fp_list.append(fp_p)
                mac_list.append(mac_p)
                phys_list.append(phys21)
                mass_list.append(mass)
                form_list.append(form)
                gr_list.append(gr)
            raw_to_mol_idx[raw_ik] = idx

    M = len(fp_list)
    print(f"[featurize+graph] M={M} (clean_r1_excluded={n_excl}) in {time.time()-t0:.1f}s", flush=True)

    a_ptr, a_feat, e_ptr, e_src, e_dst, e_feat = _pack_graphs_to_csr(gr_list)
    np.save(args.out_dir / "mol_atom_ptr.npy", a_ptr)
    np.save(args.out_dir / "mol_atom_feat.npy", a_feat)
    np.save(args.out_dir / "mol_edge_ptr.npy", e_ptr)
    np.save(args.out_dir / "mol_edge_src.npy", e_src)
    np.save(args.out_dir / "mol_edge_dst.npy", e_dst)
    np.save(args.out_dir / "mol_edge_feat.npy", e_feat)
    del gr_list

    # Formula groups & mass order
    form_to_id = {}
    mol_form_id = np.empty(M, dtype=np.int32)
    form_groups = collections.defaultdict(list)
    for i, f in enumerate(form_list):
        fid = form_to_id.get(f)
        if fid is None:
            fid = len(form_to_id)
            form_to_id[f] = fid
        mol_form_id[i] = fid
        form_groups[fid].append(i)
    F_cnt = len(form_to_id)
    form_ptr = np.zeros(F_cnt + 1, dtype=np.int32)
    form_mols = np.empty(M, dtype=np.int32)
    pos = 0
    for fid in range(F_cnt):
        g = form_groups[fid]
        form_ptr[fid] = pos
        form_mols[pos : pos + len(g)] = g
        pos += len(g)
    form_ptr[F_cnt] = pos

    mol_mass = np.array(mass_list, dtype=np.float32)
    mass_order = np.argsort(mol_mass, kind="mergesort").astype(np.int32)
    mol_mass_rank = np.empty(M, dtype=np.int32)
    mol_mass_rank[mass_order] = np.arange(M, dtype=np.int32)

    np.save(args.out_dir / "mol_fp_packed.npy", np.stack(fp_list, axis=0))
    np.save(args.out_dir / "mol_maccs_packed.npy", np.stack(mac_list, axis=0))
    np.save(args.out_dir / "mol_phys.npy", np.stack(phys_list, axis=0).astype(np.float16))
    np.save(args.out_dir / "mol_mass.npy", mol_mass)
    np.save(args.out_dir / "mol_form_id.npy", mol_form_id)
    np.save(args.out_dir / "form_ptr.npy", form_ptr)
    np.save(args.out_dir / "form_mols.npy", form_mols)
    np.save(args.out_dir / "mass_order.npy", mass_order)
    np.save(args.out_dir / "mol_mass_rank.npy", mol_mass_rank)
    del fp_list, mac_list, phys_list, mass_list, form_list, form_groups

    # 3. Parallel row-group streaming of all 2.54M spectra (~30s on 16 CPUs!)
    t0 = time.time()
    n_rg = pf.num_row_groups
    stream_workers = min(8, args.workers)
    rg_args = [(args.train_parquet, rg, raw_to_mol_idx, args.max_peaks) for rg in range(n_rg)]
    with mp.Pool(processes=stream_workers) as pool:
        results = pool.map(_stream_rg_worker, rg_args)

    spec_mz = np.concatenate([r[0] for r in results])
    spec_it = np.concatenate([r[1] for r in results])
    spec_lens = np.concatenate([r[2] for r in results])
    spec_mol = np.concatenate([r[3] for r in results])
    spec_prec = np.concatenate([r[4] for r in results])
    spec_ad = np.concatenate([r[5] for r in results])
    spec_pol = np.concatenate([r[6] for r in results])
    spec_ce = np.concatenate([r[7] for r in results])
    spec_cek = np.concatenate([r[8] for r in results])
    spec_tier = np.concatenate([r[9] for r in results])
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
    np.save(args.out_dir / "spec_ad.npy", spec_ad)
    np.save(args.out_dir / "spec_pol.npy", spec_pol)
    np.save(args.out_dir / "spec_ce.npy", spec_ce)
    np.save(args.out_dir / "spec_cek.npy", spec_cek)
    np.save(args.out_dir / "spec_tier.npy", spec_tier)

    # Per-molecule CSR indices (all + real non-e180) + per-molecule max tier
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
        "n_atoms_total": int(a_ptr[-1]),
        "n_edges_total": int(e_ptr[-1]),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[DONE] {json.dumps(meta)} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
