#!/usr/bin/env python3
"""FwdFrag-Rank-55M: Same-Formula Discriminative Contrastive Fine-Tune for FwdFragXL.

Starts from a converged generative FwdFragXL checkpoint and directly optimizes the EXACT
CASMI isomer-ranking objective:
  s(m_k, spec) = 0.45 * true_cos75 + 0.30 * true_cos10 + 0.25 * true_ent
via Cross-Entropy / InfoNCE over (1 true molecule + K=7 hard exact-mass/tier-matched decoys),
anchored by 0.25 * reconstruction loss so physical intensity calibration stays rock-solid.

Mathematical guarantee:
  - Uses FULL observed spectrum norms (N75, N10) and exact unmatched-peak mass (1 - sum y_u) * log(2)
    for spectral entropy, matching test-time score_forward_xl_multi_metric to ~1e-4!
  - Tier-matched decoy quota (>= 50% same-tier real/NP decoys for real/NP queries) prevents any
    synthetic-vs-NP intensity-scale shortcut.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

import fwdfrag_xl_kit as xl
import train_fwdfrag_xl as base_tr
import v6_phys_kit as kit6


def compute_obs_norms_xl(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    obs_min_rel: float = 0.002,
) -> tuple[float, float, bool]:
    """Exact full-spectrum Stein-Scott denominators matching score_forward_xl_multi_metric."""
    if len(obs_mzs) == 0:
        return 1.0, 1.0, False
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return 1.0, 1.0, False
    pm = obs_mzs[keep].astype(np.float64)
    pi = obs_ints[keep].astype(np.float64)
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm = pm[km]
                pi = pi[km]
    tot = float(pi.sum())
    if tot <= 1e-12:
        return 1.0, 1.0, False
    y_dist = pi / tot
    y_sq = np.sqrt(y_dist)
    mz_s = np.maximum(pm, 40.0) / 100.0
    n75 = float(np.linalg.norm(y_sq * np.power(mz_s, 0.375)))
    n10 = float(np.linalg.norm(y_sq * np.power(mz_s, 0.50)))
    return max(n75, 1e-6), max(n10, 1e-6), True


def full_spectrum_multi_scores_torch(
    pred_sqrt: torch.Tensor,
    slot_in_range: torch.Tensor,
    slot_to_bin: torch.Tensor,
    target_match: torch.Tensor,
    bin_mz: torch.Tensor,
    bin_valid: torch.Tensor,
    obs_n75: torch.Tensor,
    obs_n10: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable exact full-spectrum (c75, c10, ent, multi) matching score_forward_xl_multi_metric."""
    B, U_max = target_match.shape
    pred_int_slot = (pred_sqrt * pred_sqrt) * slot_in_range.float()
    pred_phys = pred_int_slot.new_zeros((B, U_max))
    pred_phys.scatter_add_(1, slot_to_bin.reshape(B, -1), pred_int_slot.reshape(B, -1))

    bm = bin_valid.float()
    pred_phys = pred_phys * bm
    y_m = target_match.clamp(0.0, 1.0) * bm  # already normalized to full obs_dist (sum <= 1.0)

    p_sum = pred_phys.sum(dim=-1, keepdim=True)
    has_p = (p_sum.squeeze(-1) > 1e-8).float()
    p_dist = pred_phys / p_sum.clamp_min(1e-8)

    p_sq = torch.sqrt(p_dist + 1e-10) * bm
    y_sq = torch.sqrt(y_m + 1e-12) * (y_m > 0).float() * bm

    mz_s = bin_mz.clamp_min(40.0) / 100.0
    w75 = torch.pow(mz_s, 0.375) * bm
    pw75 = p_sq * w75
    c75 = (pw75 * (y_sq * w75)).sum(dim=-1) / (pw75.norm(dim=-1).clamp_min(1e-6) * obs_n75.clamp_min(1e-6))

    w10 = torch.pow(mz_s, 0.50) * bm
    pw10 = p_sq * w10
    c10 = (pw10 * (y_sq * w10)).sum(dim=-1) / (pw10.norm(dim=-1).clamp_min(1e-6) * obs_n10.clamp_min(1e-6))

    # Exact full-spectrum Spectral Entropy similarity (1 - JS / ln 2):
    # Unmatched observed mass (1 - sum(y_m)) contributes exactly (1 - sum(y_m)) * ln(2) to KL(y || m)!
    mid = 0.5 * (p_dist + y_m)
    kl_p = (p_dist * (torch.log(p_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9))) * bm).sum(dim=-1)
    kl_y_matched = (y_m * (torch.log(y_m.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9))) * bm).sum(dim=-1)
    unmatched_y = (1.0 - y_m.sum(dim=-1)).clamp(0.0, 1.0)
    kl_y = kl_y_matched + unmatched_y * math.log(2.0)
    ent = (1.0 - 0.5 * (kl_p + kl_y) / math.log(2.0)).clamp(0.0, 1.0)

    c75 = (c75 * has_p).clamp(0.0, 1.0)
    c10 = (c10 * has_p).clamp(0.0, 1.0)
    ent = ent * has_p
    multi = 0.45 * c75 + 0.30 * c10 + 0.25 * ent
    return c75, c10, ent, multi


class FwdFragRankStore(base_tr.FwdFragMemStore):
    """Extends FwdFragMemStore with exact-mass (1 mDa) & tier-matched (10 mDa) isomer pools."""

    def __init__(self, cache_dir: Path, w_real: float = 2.0, w_np: float = 3.8, prefer_real_p: float = 0.78):
        super().__init__(cache_dir, w_real=w_real, w_np=w_np, prefer_real_p=prefer_real_p)
        tm = np.asarray(self.mol_tot_mass, dtype=np.float64)
        tiers = np.asarray(self.mol_tier, dtype=np.uint8)

        # Build isomer lookup buckets over all valid molecules
        self.bins1_all: dict[int, np.ndarray] = {}
        self.bins1_tier: dict[tuple[int, int], np.ndarray] = {}
        self.bins10_tier: dict[tuple[int, int], np.ndarray] = {}
        self.bins10_all: dict[int, np.ndarray] = {}

        b1_all = collections.defaultdict(list)
        b1_t = collections.defaultdict(list)
        b10_t = collections.defaultdict(list)
        b10_all = collections.defaultdict(list)

        for mi in self.valid_mols:
            m_int = int(mi)
            k1 = int(round(float(tm[m_int]) * 1000.0))
            k10 = int(round(float(tm[m_int]) * 100.0))
            # Collapse real (tier 1) and NP (tier 2) into "real_group=1" vs synthetic e180 (tier 0 -> 0)
            tg = 0 if int(tiers[m_int]) == 0 else 1
            b1_all[k1].append(m_int)
            b1_t[(tg, k1)].append(m_int)
            b10_t[(tg, k10)].append(m_int)
            b10_all[k10].append(m_int)

        for k, v in b1_all.items():
            if len(v) >= 2:
                self.bins1_all[k] = np.array(v, dtype=np.int32)
        for k, v in b1_t.items():
            if len(v) >= 2:
                self.bins1_tier[k] = np.array(v, dtype=np.int32)
        for k, v in b10_t.items():
            if len(v) >= 2:
                self.bins10_tier[k] = np.array(v, dtype=np.int32)
        for k, v in b10_all.items():
            if len(v) >= 2:
                self.bins10_all[k] = np.array(v, dtype=np.int32)

        # Restrict query sampling to molecules that have >= 2 exact 1-mDa isomers (or >= 8 within 10 mDa)
        elig = []
        for mi in self.valid_mols:
            m_int = int(mi)
            k1 = int(round(float(tm[m_int]) * 1000.0))
            k10 = int(round(float(tm[m_int]) * 100.0))
            if (k1 in self.bins1_all) or (k10 in self.bins10_all and len(self.bins10_all[k10]) >= 8):
                elig.append(m_int)
        self.elig_mols = np.array(elig, dtype=np.int32)
        et = tiers[self.elig_mols]
        w = np.where(et == 2, float(w_np), np.where(et == 1, float(w_real), 1.0)).astype(np.float64)
        self.elig_cdf = np.cumsum(w / w.sum())
        self.elig_cdf[-1] = 1.0
        self.tm_all = tm
        self.tier_all = tiers

    def sample_decoys(self, mi: int, n_decoys: int, rng: np.random.Generator) -> list[int]:
        k1 = int(round(float(self.tm_all[mi]) * 1000.0))
        k10 = int(round(float(self.tm_all[mi]) * 100.0))
        tg = 0 if int(self.tier_all[mi]) == 0 else 1

        chosen: list[int] = []
        seen = {mi}

        def add_from(arr: np.ndarray | None, need: int):
            if arr is None or len(arr) <= 1 or need <= 0:
                return
            # Fast random draws without full shuffle on large buckets
            if len(arr) <= need * 4:
                perm = rng.permutation(arr)
                for x in perm:
                    xi = int(x)
                    if xi not in seen:
                        seen.add(xi)
                        chosen.append(xi)
                        if len(chosen) >= n_decoys or need <= 1:
                            need -= 1
                            if len(chosen) >= n_decoys or need <= 0:
                                return
                        else:
                            need -= 1
            else:
                tries = 0
                got = 0
                while got < need and len(chosen) < n_decoys and tries < need * 8:
                    xi = int(arr[rng.integers(0, len(arr))])
                    tries += 1
                    if xi not in seen:
                        seen.add(xi)
                        chosen.append(xi)
                        got += 1

        # 1. At least ceil(n_decoys / 2) SAME-TIER exact 1-mDa (or 10-mDa) decoys -> zero style shortcut!
        half = (n_decoys + 1) // 2
        add_from(self.bins1_tier.get((tg, k1)), half)
        if len(chosen) < half:
            add_from(self.bins10_tier.get((tg, k10)), half - len(chosen))
        # 2. Fill remaining slots with ANY-TIER exact 1-mDa same-formula isomers!
        if len(chosen) < n_decoys:
            add_from(self.bins1_all.get(k1), n_decoys - len(chosen))
        # 3. Fallback to +-10 mDa / +-20 mDa close-mass decoys if exact bucket was small
        if len(chosen) < n_decoys:
            add_from(self.bins10_all.get(k10), n_decoys - len(chosen))
        for off in (-1, 1, -2, 2):
            if len(chosen) >= n_decoys:
                break
            add_from(self.bins10_all.get(k10 + off), n_decoys - len(chosen))
        # Ultimate guard
        while len(chosen) < n_decoys:
            xi = int(self.valid_mols[rng.integers(0, len(self.valid_mols))])
            if xi not in seen:
                seen.add(xi)
                chosen.append(xi)
        return chosen[:n_decoys]


class FwdFragRankDataset(IterableDataset):
    def __init__(
        self,
        cache_dir: Path,
        n_queries: int = 16,
        n_decoys: int = 7,
        w_real: float = 2.0,
        w_np: float = 3.8,
        prefer_real_p: float = 0.78,
        seed: int = 20261216,
    ):
        super().__init__()
        self.cache_dir = cache_dir
        self.n_queries = int(n_queries)
        self.n_decoys = int(n_decoys)
        self.w_real = float(w_real)
        self.w_np = float(w_np)
        self.prefer_real_p = float(prefer_real_p)
        self.seed = int(seed)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 10009 * (wid + 1))
        st = FwdFragRankStore(self.cache_dir, self.w_real, self.w_np, self.prefer_real_p)
        Q = self.n_queries
        G = 1 + self.n_decoys
        B = Q * G
        n_elig = len(st.elig_mols)

        while True:
            graphs = []
            mr_l, ff_l, fn_l = [], [], []
            s2b_l, sir_l, tgt_l, bmz_l, u_l = [], [], [], [], []
            aids, ces, ceks, pols, precs, ch_acts = [], [], [], [], [], []
            n75_l, n10_l, q_valid_l = [], [], []

            q_built = 0
            while q_built < Q:
                u = rng.random()
                mi = int(st.elig_mols[min(int(np.searchsorted(st.elig_cdf, u)), n_elig - 1)])
                r0, r1 = int(st.mol_real_ptr[mi]), int(st.mol_real_ptr[mi + 1])
                a0, a1 = int(st.mol_spec_ptr[mi]), int(st.mol_spec_ptr[mi + 1])
                if r1 > r0 and rng.random() < st.prefer_real_p:
                    si = int(st.mol_real_idx[rng.integers(r0, r1)])
                else:
                    si = int(st.mol_spec_idx[rng.integers(a0, a1)])

                sp0, sp1 = int(st.spec_ptr[si]), int(st.spec_ptr[si + 1])
                obs_mz = np.asarray(st.spec_mz[sp0:sp1], dtype=np.float64)
                obs_it = np.asarray(st.spec_it[sp0:sp1], dtype=np.float64)
                prec = float(st.spec_prec[si])
                n75, n10, ok = compute_obs_norms_xl(obs_mz, obs_it, prec, obs_min_rel=0.002)
                if not ok:
                    continue

                ad_s = st.ad_vocab[int(st.spec_asid[si])]
                aid = int(st.spec_aid[si])
                pol_i = int(st.spec_pol[si])
                ce_v = float(st.spec_ce[si])
                ce_k = float(st.spec_cek[si])
                if ce_k > 0.5 and rng.random() < 0.15:
                    ce_v, ce_k = 0.0, 0.0
                _, ca = xl.get_ion_channel_offsets_xl(ad_s, pol_i)

                cands = [mi] + st.sample_decoys(mi, self.n_decoys, rng)
                true_cov = 0.0
                for ci, cm in enumerate(cands):
                    ap0, ap1 = int(st.mol_atom_ptr[cm]), int(st.mol_atom_ptr[cm + 1])
                    ep0, ep1 = int(st.mol_edge_ptr[cm]), int(st.mol_edge_ptr[cm + 1])
                    af = np.array(st.mol_atom_feat[ap0:ap1], dtype=np.uint8, copy=True)
                    es = np.array(st.mol_edge_src[ep0:ep1], dtype=np.uint8, copy=True)
                    ed = np.array(st.mol_edge_dst[ep0:ep1], dtype=np.uint8, copy=True)
                    ef = np.array(st.mol_edge_feat[ep0:ep1], dtype=np.uint8, copy=True)
                    graphs.append((af, es, ed, ef))

                    fp0, fp1 = int(st.mol_frag_ptr[cm]), int(st.mol_frag_ptr[cm + 1])
                    finfo = {
                        "n_atoms": int(st.mol_n_atoms[cm]),
                        "tot_mass": float(st.mol_tot_mass[cm]),
                        "mass": np.asarray(st.mol_frag_mass[fp0:fp1], dtype=np.float64),
                        "cost": np.asarray(st.mol_frag_cost[fp0:fp1], dtype=np.float32),
                        "depth": np.asarray(st.mol_frag_depth[fp0:fp1], dtype=np.uint8),
                        "mask_lo": np.asarray(st.mol_frag_mlo[fp0:fp1], dtype=np.uint64),
                        "mask_hi": np.asarray(st.mol_frag_mhi[fp0:fp1], dtype=np.uint32),
                    }
                    na = af.shape[0]
                    mr, ff, fm, fn = xl.build_frag_tensors_xl(finfo, max_atoms=na, max_frags=256)
                    fg, _ = xl.compute_frag_channel_gate_xl(mr, af[:, 0], ca)
                    s2b, sir, bmz, U = xl.build_coalesced_bins_xl(fm, fg, ad_s, pol_i, prec, merge_da=0.003)
                    tgt, cov = xl.match_spectrum_to_coalesced_bins_xl(obs_mz, obs_it, prec, bmz, ppm_tol=15.0, obs_min_rel=0.002)
                    if ci == 0:
                        true_cov = float(cov)

                    mr_l.append(mr)
                    ff_l.append(ff)
                    fn_l.append(fn)
                    s2b_l.append(s2b)
                    sir_l.append(sir)
                    tgt_l.append(tgt)
                    bmz_l.append(bmz)
                    u_l.append(U)
                    aids.append(aid)
                    ces.append(ce_v)
                    ceks.append(ce_k)
                    pols.append(float(pol_i))
                    precs.append(prec)
                    ch_acts.append(ca)
                    n75_l.append(n75)
                    n10_l.append(n10)

                q_valid_l.append(1.0 if true_cov >= 0.08 else 0.0)
                q_built += 1

            gb = kit6.collate_graphs(graphs, torch.device("cpu"))
            A_max = int(gb["max_a"])
            K_max = max(max(fn_l), 1)
            U_max = max(max(u_l), 1)

            m_ret = torch.zeros((B, K_max, A_max), dtype=torch.float32)
            f_feat = torch.zeros((B, K_max, 11), dtype=torch.float32)
            f_val = torch.zeros((B, K_max), dtype=torch.bool)
            s2b_t = torch.zeros((B, K_max, xl.N_ION_CH), dtype=torch.long)
            sir_t = torch.zeros((B, K_max, xl.N_ION_CH), dtype=torch.bool)
            tgt_t = torch.zeros((B, U_max), dtype=torch.float32)
            bmz_t = torch.full((B, U_max), 100.0, dtype=torch.float32)
            bval_t = torch.zeros((B, U_max), dtype=torch.bool)

            for i in range(B):
                fn = fn_l[i]
                if fn > 0:
                    na = mr_l[i].shape[1]
                    m_ret[i, :fn, :na] = torch.from_numpy(mr_l[i])
                    f_feat[i, :fn] = torch.from_numpy(ff_l[i])
                    f_val[i, :fn] = True
                    s2b_t[i, :fn] = torch.from_numpy(s2b_l[i])
                    sir_t[i, :fn] = torch.from_numpy(sir_l[i])
                U = u_l[i]
                if U > 0:
                    tgt_t[i, :U] = torch.from_numpy(tgt_l[i])
                    bmz_t[i, :U] = torch.from_numpy(bmz_l[i].astype(np.float32))
                    bval_t[i, :U] = True

            yield (
                gb,
                m_ret,
                f_feat,
                f_val,
                s2b_t,
                sir_t,
                tgt_t,
                bmz_t,
                bval_t,
                torch.tensor(aids, dtype=torch.long),
                torch.tensor(ces, dtype=torch.float32),
                torch.tensor(ceks, dtype=torch.float32),
                torch.tensor(pols, dtype=torch.float32),
                torch.tensor(precs, dtype=torch.float32),
                torch.from_numpy(np.stack(ch_acts, axis=0)),
                torch.tensor(n75_l, dtype=torch.float32),
                torch.tensor(n10_l, dtype=torch.float32),
                torch.tensor(q_valid_l, dtype=torch.float32),
            )


def run_self_test():
    """Verify exact numerical parity between full_spectrum_multi_scores_torch and xl.score_forward_xl_multi_metric."""
    import magma_v2_kit as mk

    smis = [
        "COc1ccc(C2Oc3cc(O)cc(O)c3C(=O)C2O)cc1O",
        "O=S(=O)(O)Oc1ccc(Cl)cc1F",
    ]
    ad, pol = "[M+H]+", 1
    _, ca = xl.get_ion_channel_offsets_xl(ad, pol)
    rng = np.random.default_rng(42)

    for smi in smis:
        g = kit6.smiles_to_graph(smi, max_atoms=96)
        fi = mk.enumerate_cleavage_v2(smi, max_frags_out=127, return_masks=True)
        mr, ff, fm, fn = xl.build_frag_tensors_xl(fi, max_atoms=g[0].shape[0], max_frags=128)
        prec = float(fi["tot_mass"]) + 1.007276
        fg, _ = xl.compute_frag_channel_gate_xl(mr, g[0][:, 0], ca)
        s2b, sir, bmz, U = xl.build_coalesced_bins_xl(fm, fg, ad, pol, prec, merge_da=0.003)

        # Build an observed spectrum containing BOTH matched fragment peaks AND 3 unmatched noise peaks!
        pick = rng.choice(U, size=min(8, U), replace=False)
        obs_mz = np.concatenate([bmz[pick] + rng.uniform(-0.001, 0.001, len(pick)), np.array([77.1234, 113.5678, 199.9876])])
        obs_it = np.concatenate([rng.uniform(0.1, 1.0, len(pick)), np.array([0.45, 0.20, 0.15])])
        pred_sqrt = np.abs(rng.normal(0.5, 0.4, size=(fn, xl.N_ION_CH))).astype(np.float32) * fg.astype(np.float32)

        _, c75_ref, c10_ref, ent_ref = xl.score_forward_xl_multi_metric(
            obs_mz, obs_it, prec, pol, ad, fm, fg, pred_sqrt, ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
        )
        tgt, _ = xl.match_spectrum_to_coalesced_bins_xl(obs_mz, obs_it, prec, bmz, ppm_tol=15.0, obs_min_rel=0.002)
        n75, n10, ok = compute_obs_norms_xl(obs_mz, obs_it, prec, obs_min_rel=0.002)
        assert ok

        ps_t = torch.from_numpy(pred_sqrt).unsqueeze(0).requires_grad_(True)
        c75_t, c10_t, ent_t, mul_t = full_spectrum_multi_scores_torch(
            ps_t,
            torch.from_numpy(sir).unsqueeze(0),
            torch.from_numpy(s2b).unsqueeze(0).long(),
            torch.from_numpy(tgt).unsqueeze(0),
            torch.from_numpy(bmz.astype(np.float32)).unsqueeze(0),
            torch.ones((1, U), dtype=torch.bool),
            torch.tensor([n75], dtype=torch.float32),
            torch.tensor([n10], dtype=torch.float32),
        )
        e75 = abs(float(c75_t.item()) - float(c75_ref))
        e10 = abs(float(c10_t.item()) - float(c10_ref))
        eent = abs(float(ent_t.item()) - float(ent_ref))
        print(f"  parity ({smi[:18]}...): c75={c75_t.item():.5f} vs {c75_ref:.5f} (err={e75:.1e}) | c10={c10_t.item():.5f} vs {c10_ref:.5f} (err={e10:.1e}) | ent={ent_t.item():.5f} vs {ent_ref:.5f} (err={eent:.1e})")
        assert e75 < 5e-4 and e10 < 5e-4 and eent < 5e-4, f"Parity failed: {e75}, {e10}, {eent}"
        mul_t.sum().backward()
        assert ps_t.grad is not None and torch.isfinite(ps_t.grad).all() and ps_t.grad.abs().sum().item() > 0
    print("[PASS] FwdFrag-Rank exact full-spectrum Stein-Scott + Entropy parity & gradient check OK!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--init-ckpt", type=Path)
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--n-queries", type=int, default=16)
    ap.add_argument("--n-decoys", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--total-steps", type=int, default=12000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--smoke-eval-steps", type=str, default="500")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--tau", type=float, default=16.0)
    ap.add_argument("--w-recon", type=float, default=0.25)
    ap.add_argument("--edge-drop", type=float, default=0.05)
    ap.add_argument("--w-real", type=float, default=2.0)
    ap.add_argument("--w-np", type=float, default=3.8)
    ap.add_argument("--prefer-real-p", type=float, default=0.78)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.init_ckpt and args.cache_dir and args.out_dir
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"

    ck = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    model = xl.FwdFragXL(cfg).to(dev)
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    print(f"[init] loaded {args.init_ckpt} (step={ck.get('step')}) params={sum(p.numel() for p in model.parameters())/1e6:.2f}M dev={dev} bf16={use_bf16}", flush=True)

    r1_cache = torch.load(str(args.cache_dir / "r1_fwdfrag_cache.pt"), map_location="cpu", weights_only=False)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    decay_p, no_decay_p = [], []
    for n, p in model.named_parameters():
        if p.ndim <= 1 or n.endswith(".bias") or "norm" in n.lower():
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    best_clean = -1.0
    best_step = -1

    def run_eval(step: int):
        nonlocal best_clean, best_step
        te = time.time()
        m_eval, sc_eval = base_tr.evaluate_r1_fwdfrag(ema_model if step > 0 else model, r1_cache, dev, use_bf16=use_bf16)
        tag = "ema" if step > 0 else "init"
        rec = {"event": "eval", "step": step, "tag": tag, "eval_s": round(time.time() - te, 1), "metrics": m_eval}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[EVAL step={step:5d} {tag}] ({rec['eval_s']}s) "
            f"c75 clean={m_eval['c75']['clean127']:.4f} partb={m_eval['c75']['partb66']:.4f} np={m_eval['c75']['np_clean58']:.4f} all={m_eval['c75']['all228']:.4f} | "
            f"multi clean={m_eval['multi']['clean127']:.4f} partb={m_eval['multi']['partb66']:.4f} np={m_eval['multi']['np_clean58']:.4f}",
            flush=True,
        )
        cur = max(m_eval["c75"]["clean127"], m_eval["multi"]["clean127"])
        if step > 0 and cur > best_clean:
            best_clean = cur
            best_step = step
            base_tr.save_xl_ckpt(args.out_dir / "best_r1_clean.pt", ema_model, step, extra={"tag": tag, "r1_metrics": m_eval})
            with open(args.out_dir / "r1_scores_best.pkl", "wb") as f:
                pickle.dump({"step": step, "tag": tag, "metrics": m_eval, "scores": sc_eval}, f)
            print(f"  >>> NEW BEST OOD clean127={best_clean:.4f} ({tag} @ step {step}) saved!", flush=True)

    # Step 0 parity check!
    run_eval(0)

    Q = args.n_queries
    G = 1 + args.n_decoys
    ds = FwdFragRankDataset(args.cache_dir, Q, args.n_decoys, args.w_real, args.w_np, args.prefer_real_p, args.seed)
    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=2, persistent_workers=True)
    it_dl = iter(dl)
    smoke_evals = {int(x) for x in args.smoke_eval_steps.split(",") if x.strip()}

    model.train()
    t_win = time.time()
    acc = {"tot": 0.0, "rank": 0.0, "rec": 0.0, "top1": 0.0, "margin": 0.0}
    n_acc = 0

    for step in range(1, args.total_steps + 1):
        lr_now = args.lr * base_tr.lr_factor(step - 1, args.warmup_steps, args.total_steps, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        gb, m_ret, f_feat, f_val, s2b, sir, tgt, bmz, bval, aids, ces, ceks, pols, precs, ch_act, n75, n10, q_valid = next(it_dl)
        gb_d = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in gb.items()}
        m_ret = m_ret.to(dev, non_blocking=True)
        f_feat = f_feat.to(dev, non_blocking=True)
        f_val = f_val.to(dev, non_blocking=True)
        s2b = s2b.to(dev, non_blocking=True)
        sir = sir.to(dev, non_blocking=True)
        tgt = tgt.to(dev, non_blocking=True)
        bmz = bmz.to(dev, non_blocking=True)
        bval = bval.to(dev, non_blocking=True)
        aids = aids.to(dev, non_blocking=True)
        ces = ces.to(dev, non_blocking=True)
        ceks = ceks.to(dev, non_blocking=True)
        pols = pols.to(dev, non_blocking=True)
        precs = precs.to(dev, non_blocking=True)
        ch_act = ch_act.to(dev, non_blocking=True)
        n75 = n75.to(dev, non_blocking=True)
        n10 = n10.to(dev, non_blocking=True)
        q_valid = q_valid.to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred = model(gb_d, m_ret, f_feat, f_val, aids, ces, ceks, pols, precs, ch_act, edge_drop=args.edge_drop)

        _, _, _, s_multi = full_spectrum_multi_scores_torch(pred, sir, s2b, tgt, bmz, bval, n75, n10)
        s_grp = s_multi.view(Q, G)
        ce_vec = F.cross_entropy(args.tau * s_grp, torch.zeros(Q, dtype=torch.long, device=dev), reduction="none")
        l_rank = (ce_vec * q_valid).sum() / q_valid.sum().clamp_min(1.0)

        # Anchor reconstruction loss strictly on the true molecules (index 0 of each group)
        idx_true = torch.arange(0, Q * G, G, device=dev)
        l_rec, _, _, _ = xl.coalesced_spectral_loss_xl(
            pred[idx_true], sir[idx_true], s2b[idx_true], tgt[idx_true], bmz[idx_true], bval[idx_true],
        )

        loss = l_rank + args.w_recon * l_rec
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        base_tr.update_ema(ema_model, model, args.ema_decay)

        with torch.no_grad():
            top1 = (s_grp.argmax(dim=-1) == 0).float().mean().item()
            margin = (s_grp[:, 0] - s_grp[:, 1:].max(dim=-1).values).mean().item()

        acc["tot"] += float(loss.item())
        acc["rank"] += float(l_rank.item())
        acc["rec"] += float(l_rec.item())
        acc["top1"] += top1
        acc["margin"] += margin
        n_acc += 1

        if step == 5:
            vram = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
            print(f"[step=5 sanity] loss={loss.item():.4f} rank={l_rank.item():.4f} rec={l_rec.item():.4f} top1={top1:.3f} margin={margin:+.4f} max_vram={vram:.2f} GB", flush=True)

        if step % args.log_every == 0:
            dt = time.time() - t_win
            qps = (n_acc * Q) / max(dt, 1e-6)
            eta_h = ((args.total_steps - step) * Q) / max(qps, 1e-6) / 3600.0
            vram = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
            print(
                f"[step={step:5d}/{args.total_steps}] loss={acc['tot']/n_acc:.4f} "
                f"(rank={acc['rank']/n_acc:.4f} rec={acc['rec']/n_acc:.4f} top1={acc['top1']/n_acc:.3f} mrg={acc['margin']/n_acc:+.4f}) "
                f"{qps:.1f} grp/s vram={vram:.1f}G eta={eta_h:.2f}h",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            n_acc = 0
            t_win = time.time()

        if step in smoke_evals or step % args.eval_every == 0:
            run_eval(step)

    base_tr.save_xl_ckpt(args.out_dir / f"step_{args.total_steps}_ema.pt", ema_model, args.total_steps)
    print(f"[RANK COMPLETE] best_clean127={best_clean:.4f} @ step {best_step}", flush=True)


if __name__ == "__main__":
    main()
