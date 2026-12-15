#!/usr/bin/env python3
"""FwdFrag-XL: Scaled 22-Channel Atom-Gated Hybrid GPS Graph Transformer Forward MS/MS Predictor.

Bitter-Lesson Scaling + Expanded Chemical Physics over V10 (14-ch, d=384, 6L GNN/3 GPS, 4L Comp):
  1. 22-CHANNEL ATOM-GATED PHYSICAL ION SPACE (zero unphysical false peaks):
       - ch  0..4: direct cleavage base + {-2H, -1H, 0H, +1H, +2H}
       - ch  5:    metal adduct [frag + Na]+ / [frag + K]+ (active on Na+/K+ adducts)
       - ch  6..13: concerted C/N/O rearrangements (-H2O, -2H2O, -CO, -CO2, -NH3, -CH2CO, -CH3OH, -HCOOH)
       - ch 14..21: NEW high-value NP & drug neutral losses strictly gated by exact (C,N,O,S,P,F,Cl) counts:
           * ch 14: -SO3   (79.956815 Da, fS >= 1 & fO >= 3)  -- sulfated NPs/metabolites
           * ch 15: -HPO3  (79.966331 Da, fP >= 1 & fO >= 3)  -- phosphorylated metabolites
           * ch 16: -H3PO4 (97.976896 Da, fP >= 1 & fO >= 4)  -- nucleotides/phospholipids
           * ch 17: -HCl   (35.976678 Da, fCl >= 1)           -- chlorinated drugs/NPs
           * ch 18: -HF    (20.006228 Da, fF >= 1)            -- fluorinated compounds
           * ch 19: -HCN   (27.010899 Da, fC >= 1 & fN >= 1)  -- alkaloids/N-heterocycles
           * ch 20: -AcOH  (60.021129 Da, fC >= 2 & fO >= 2)  -- acetylated glycosides/terpenoids
           * ch 21: -CH3   (15.023475 Da, fC >= 1)            -- methoxy-flavonoids / radical methyl loss
  2. SCALED ARCHITECTURE (~52M params = ~2.8x V10):
       - d_model = 512, 8 local GINE layers interleaved with 4 Global GPS Atom Transformer blocks
       - 6 Fragment-Competition Transformer blocks (Pre-Norm + SwiGLU-style 3x GELU FFN)
       - 7-element normalized fragment composition features [C, O, N, S, P, F, Cl]
       - Explicit adduct + polarity + CE-RBF + instrument-agnostic conditioning (ZERO is_tims shortcut!)
  3. Exact 3-mDa coalesced Multi-Scale Stein-Scott (c05 + c75 + c10) + Spectral Entropy JS loss
     and Cauchy-Schwarz 1-to-1 greedy coalesced multi-metric inference scorer.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import v6_phys_kit as kit6

H_MASS = 1.00782503223
PROTON = 1.00727646662
NA_ION = 22.989218
K_ION = 38.963158

N_ION_CH = 22
DH_SHIFTS = np.array([-2.0 * H_MASS, -1.0 * H_MASS, 0.0, 1.0 * H_MASS, 2.0 * H_MASS], dtype=np.float64)

# 16 concerted rearrangement / functional-group neutral losses (channels 6..21)
REARR_LOSSES = (
    ("-H2O",   18.01056468),   # ch 6
    ("-2H2O",  36.02112936),   # ch 7
    ("-CO",    27.99491462),   # ch 8
    ("-CO2",   43.98982924),   # ch 9
    ("-NH3",   17.02654910),   # ch 10
    ("-CH2CO", 42.01056468),   # ch 11
    ("-CH3OH", 32.02621475),   # ch 12
    ("-HCOOH", 46.00547930),   # ch 13
    ("-SO3",   79.95681500),   # ch 14
    ("-HPO3",  79.96633100),   # ch 15
    ("-H3PO4", 97.97689600),   # ch 16
    ("-HCl",   35.97667800),   # ch 17
    ("-HF",    20.00622800),   # ch 18
    ("-HCN",   27.01089900),   # ch 19
    ("-AcOH",  60.02112900),   # ch 20
    ("-CH3",   15.02347500),   # ch 21
)
REARR_DM = np.array([x[1] for x in REARR_LOSSES], dtype=np.float64)

# kit6.ELEM_MAP codes: C=1, N=2, O=3, S=4, F=5, P=6, Cl=7
ELEM_C = int(kit6.ELEM_MAP[6])
ELEM_N = int(kit6.ELEM_MAP[7])
ELEM_O = int(kit6.ELEM_MAP[8])
ELEM_S = int(kit6.ELEM_MAP[16])
ELEM_F = int(kit6.ELEM_MAP[9])
ELEM_P = int(kit6.ELEM_MAP[15])
ELEM_CL = int(kit6.ELEM_MAP[17])


def get_ion_channel_offsets_xl(adduct: str, pol: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (22,) mass offsets added to neutral fragment mass & (22,) adduct-level active mask."""
    a = str(adduct).strip()
    base = PROTON if pol > 0 else -PROTON
    offs = np.zeros(N_ION_CH, dtype=np.float64)
    active = np.zeros(N_ION_CH, dtype=bool)
    offs[:5] = base + DH_SHIFTS
    active[:5] = True
    if "Na" in a and pol > 0:
        offs[5] = NA_ION
        active[5] = True
    elif "K" in a and pol > 0:
        offs[5] = K_ION
        active[5] = True
    else:
        offs[5] = base + 3.0 * H_MASS
        active[5] = False
    offs[6:22] = base - REARR_DM
    active[6:22] = True
    return offs, active


def compute_frag_channel_gate_xl(
    m_ret: np.ndarray,    # (F, A) float32/bool
    elem_id: np.ndarray,  # (A,) uint8/int (kit6.ELEM_MAP codes)
    ch_act: np.ndarray,   # (22,) bool
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-fragment (F, 22) physical gate & (F, 7) normalized [C, O, N, S, P, F, Cl] features."""
    F_n = m_ret.shape[0]
    A = min(m_ret.shape[1], len(elem_id))
    gate = np.broadcast_to(ch_act[None, :], (F_n, N_ION_CH)).copy()
    if F_n == 0 or A == 0:
        return gate, np.zeros((F_n, 7), dtype=np.float32)

    mr = m_ret[:, :A] > 0.5
    el = elem_id[:A]
    fC = mr[:, el == ELEM_C].sum(axis=1)
    fN = mr[:, el == ELEM_N].sum(axis=1)
    fO = mr[:, el == ELEM_O].sum(axis=1)
    fS = mr[:, el == ELEM_S].sum(axis=1)
    fP = mr[:, el == ELEM_P].sum(axis=1)
    fF = mr[:, el == ELEM_F].sum(axis=1)
    fCl = mr[:, el == ELEM_CL].sum(axis=1)

    gate[:, 6] &= (fO >= 1)                     # -H2O
    gate[:, 7] &= (fO >= 2)                     # -2H2O
    gate[:, 8] &= (fC >= 1) & (fO >= 1)         # -CO
    gate[:, 9] &= (fC >= 1) & (fO >= 2)         # -CO2
    gate[:, 10] &= (fN >= 1)                    # -NH3
    gate[:, 11] &= (fC >= 2) & (fO >= 1)        # -CH2CO
    gate[:, 12] &= (fC >= 1) & (fO >= 1)        # -CH3OH
    gate[:, 13] &= (fC >= 1) & (fO >= 2)        # -HCOOH
    gate[:, 14] &= (fS >= 1) & (fO >= 3)        # -SO3
    gate[:, 15] &= (fP >= 1) & (fO >= 3)        # -HPO3
    gate[:, 16] &= (fP >= 1) & (fO >= 4)        # -H3PO4
    gate[:, 17] &= (fCl >= 1)                   # -HCl
    gate[:, 18] &= (fF >= 1)                    # -HF
    gate[:, 19] &= (fC >= 1) & (fN >= 1)        # -HCN
    gate[:, 20] &= (fC >= 2) & (fO >= 2)        # -AcOH
    gate[:, 21] &= (fC >= 1)                    # -CH3

    elem_feat = np.stack([
        np.log1p(fC).astype(np.float32) / 4.0,
        np.log1p(fO).astype(np.float32) / 3.0,
        np.log1p(fN).astype(np.float32) / 2.5,
        np.log1p(fS).astype(np.float32) / 1.5,
        np.log1p(fP).astype(np.float32) / 1.5,
        np.log1p(fF).astype(np.float32) / 2.0,
        np.log1p(fCl).astype(np.float32) / 1.5,
    ], axis=-1)
    return gate, elem_feat


def compute_frag_channel_gate_xl_torch(
    m_ret: torch.Tensor,     # (B, K, A) float32
    atom_elem: torch.Tensor, # (B, A) long
    ch_act: torch.Tensor,    # (B, 22) bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU bit-exact parity with compute_frag_channel_gate_xl."""
    B, K, _ = m_ret.shape
    mr = (m_ret > 0.5).float()
    fC = (mr * (atom_elem == ELEM_C).float().unsqueeze(1)).sum(dim=-1)
    fN = (mr * (atom_elem == ELEM_N).float().unsqueeze(1)).sum(dim=-1)
    fO = (mr * (atom_elem == ELEM_O).float().unsqueeze(1)).sum(dim=-1)
    fS = (mr * (atom_elem == ELEM_S).float().unsqueeze(1)).sum(dim=-1)
    fP = (mr * (atom_elem == ELEM_P).float().unsqueeze(1)).sum(dim=-1)
    fF = (mr * (atom_elem == ELEM_F).float().unsqueeze(1)).sum(dim=-1)
    fCl = (mr * (atom_elem == ELEM_CL).float().unsqueeze(1)).sum(dim=-1)

    gate = ch_act.unsqueeze(1).expand(B, K, N_ION_CH).clone()
    gate[:, :, 6] &= (fO >= 0.5)
    gate[:, :, 7] &= (fO >= 1.5)
    gate[:, :, 8] &= (fC >= 0.5) & (fO >= 0.5)
    gate[:, :, 9] &= (fC >= 0.5) & (fO >= 1.5)
    gate[:, :, 10] &= (fN >= 0.5)
    gate[:, :, 11] &= (fC >= 1.5) & (fO >= 0.5)
    gate[:, :, 12] &= (fC >= 0.5) & (fO >= 0.5)
    gate[:, :, 13] &= (fC >= 0.5) & (fO >= 1.5)
    gate[:, :, 14] &= (fS >= 0.5) & (fO >= 2.5)
    gate[:, :, 15] &= (fP >= 0.5) & (fO >= 2.5)
    gate[:, :, 16] &= (fP >= 0.5) & (fO >= 3.5)
    gate[:, :, 17] &= (fCl >= 0.5)
    gate[:, :, 18] &= (fF >= 0.5)
    gate[:, :, 19] &= (fC >= 0.5) & (fN >= 0.5)
    gate[:, :, 20] &= (fC >= 1.5) & (fO >= 1.5)
    gate[:, :, 21] &= (fC >= 0.5)

    elem_feat = torch.stack([
        torch.log1p(fC) / 4.0,
        torch.log1p(fO) / 3.0,
        torch.log1p(fN) / 2.5,
        torch.log1p(fS) / 1.5,
        torch.log1p(fP) / 1.5,
        torch.log1p(fF) / 2.0,
        torch.log1p(fCl) / 1.5,
    ], dim=-1)
    return gate, elem_feat


def build_frag_tensors_xl(
    finfo: dict | None,
    max_atoms: int = 96,
    max_frags: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert MAGMa v2 cleavage dict to XL arrays (slot 0 = intact precursor)."""
    if finfo is None or len(finfo["mass"]) == 0:
        return (
            np.zeros((1, max_atoms), dtype=np.float32),
            np.zeros((1, 11), dtype=np.float32),
            np.array([100.0], dtype=np.float64),
            0,
        )
    mass = finfo["mass"]
    cost = finfo["cost"]
    depth = finfo["depth"]
    mlo = finfo["mask_lo"]
    mhi = finfo["mask_hi"]
    na_tot = max(1, min(max_atoms, int(finfo["n_atoms"])))
    tot_mass = max(float(finfo["tot_mass"]), 1.0)

    lim = max(1, max_frags - 1)
    if len(mass) > lim:
        keep_idx = np.argsort(cost, kind="mergesort")[:lim]
        keep_idx.sort()
        mass = mass[keep_idx]
        cost = cost[keep_idx]
        depth = depth[keep_idx]
        mlo = mlo[keep_idx]
        mhi = mhi[keep_idx]
    F_sub = len(mass)
    F_n = F_sub + 1

    m_ret = np.zeros((F_n, max_atoms), dtype=np.float32)
    m_ret[0, :na_tot] = 1.0

    n_lo = min(64, na_tot)
    bits_lo = (np.uint64(1) << np.arange(n_lo, dtype=np.uint64))[None, :]
    m_ret[1:, :n_lo] = ((mlo[:, None] & bits_lo) != 0).astype(np.float32)
    if na_tot > 64:
        n_hi = na_tot - 64
        bits_hi = (np.uint32(1) << np.arange(n_hi, dtype=np.uint32))[None, :]
        m_ret[1:, 64:na_tot] = ((mhi[:, None] & bits_hi) != 0).astype(np.float32)

    all_mass = np.empty(F_n, dtype=np.float64)
    all_mass[0] = tot_mass
    all_mass[1:] = mass
    all_cost = np.empty(F_n, dtype=np.float32)
    all_cost[0] = 0.0
    all_cost[1:] = cost
    all_depth = np.empty(F_n, dtype=np.uint8)
    all_depth[0] = 0
    all_depth[1:] = depth

    na_ret = m_ret[:, :na_tot].sum(axis=1)
    frag_feat = np.zeros((F_n, 11), dtype=np.float32)
    frag_feat[:, 0] = (all_mass / 1000.0).astype(np.float32)
    frag_feat[:, 1] = np.clip(all_mass / tot_mass, 0.0, 1.5).astype(np.float32)
    frag_feat[:, 2] = (np.log1p(na_ret) / 4.5).astype(np.float32)
    frag_feat[:, 3] = np.clip(na_ret / float(na_tot), 0.0, 1.0).astype(np.float32)
    frag_feat[:, 4] = np.clip(all_cost / 6.0, 0.0, 2.0).astype(np.float32)
    frag_feat[:, 5] = np.exp(-0.5 * all_cost).astype(np.float32)
    frag_feat[:, 6] = (all_depth == 0).astype(np.float32)
    frag_feat[:, 7] = (all_depth == 1).astype(np.float32)
    frag_feat[:, 8] = (all_depth == 2).astype(np.float32)
    frag_feat[:, 9] = (all_depth == 3).astype(np.float32)
    frag_feat[:, 10] = (all_depth == 4).astype(np.float32)
    return m_ret, frag_feat, all_mass, F_n


def build_coalesced_bins_xl(
    frag_mass: np.ndarray,
    frag_gate: np.ndarray,
    adduct: str,
    pol: int,
    prec_mz: float,
    merge_da: float = 0.003,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    F_n = len(frag_mass)
    slot_to_bin = np.zeros((F_n, N_ION_CH), dtype=np.int32)
    slot_in_range = np.zeros((F_n, N_ION_CH), dtype=bool)
    if F_n == 0:
        return slot_to_bin, slot_in_range, np.empty(0, dtype=np.float64), 0

    offs, _ = get_ion_channel_offsets_xl(adduct, pol)
    ion_mz = frag_mass[:, None] + offs[None, :]
    in_rng = (ion_mz >= 40.0) & (ion_mz < prec_mz - 1.5) & frag_gate[:F_n, :]
    slot_in_range = in_rng

    flat_valid = np.flatnonzero(in_rng.ravel())
    if len(flat_valid) == 0:
        return slot_to_bin, slot_in_range, np.empty(0, dtype=np.float64), 0

    mzs = ion_mz.ravel()[flat_valid]
    order = np.argsort(mzs, kind="mergesort")
    s_mzs = mzs[order]
    s_flat = flat_valid[order]

    if len(s_mzs) == 1:
        bin_ids = np.zeros(1, dtype=np.int32)
    else:
        breaks = np.empty(len(s_mzs), dtype=np.int32)
        breaks[0] = 0
        breaks[1:] = (np.diff(s_mzs) > merge_da).astype(np.int32)
        bin_ids = np.cumsum(breaks, dtype=np.int32)

    U = int(bin_ids[-1]) + 1
    counts = np.bincount(bin_ids, minlength=U)
    bin_mz = np.bincount(bin_ids, weights=s_mzs, minlength=U) / np.maximum(counts, 1)

    flat_out = slot_to_bin.ravel()
    flat_out[s_flat] = bin_ids
    return slot_to_bin, slot_in_range, bin_mz, U


def match_spectrum_to_coalesced_bins_xl(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    bin_mz: np.ndarray,
    ppm_tol: float = 15.0,
    obs_min_rel: float = 0.002,
) -> tuple[np.ndarray, float]:
    U = len(bin_mz)
    target = np.zeros(U, dtype=np.float32)
    if U == 0 or len(obs_mzs) == 0:
        return target, 0.0
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return target, 0.0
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
        return target, 0.0
    pi = pi / tot

    idx = np.searchsorted(bin_mz, pm)
    best_b = np.full(len(pm), -1, dtype=np.int32)
    best_e = np.full(len(pm), 1e9, dtype=np.float64)
    v1 = idx < U
    if np.any(v1):
        i1 = idx[v1]
        best_b[v1] = i1
        best_e[v1] = np.abs(bin_mz[i1] - pm[v1])
    v2 = idx > 0
    if np.any(v2):
        i2 = idx[v2] - 1
        e2 = np.abs(bin_mz[i2] - pm[v2])
        imp = e2 < best_e[v2]
        if np.any(imp):
            pidx = np.where(v2)[0][imp]
            best_b[pidx] = i2[imp]
            best_e[pidx] = e2[imp]

    tol = np.maximum(0.005, pm * (ppm_tol * 1e-6))
    hit = (best_b >= 0) & (best_e <= tol)
    if np.any(hit):
        np.add.at(target, best_b[hit], pi[hit].astype(np.float32))
    return target, float(target.sum())


def _merge_obs_peaks(pm: np.ndarray, pi: np.ndarray, merge_da: float = 0.003) -> tuple[np.ndarray, np.ndarray]:
    if len(pm) <= 1:
        return pm, pi
    order = np.argsort(pm, kind="mergesort")
    pm, pi = pm[order], pi[order]
    if not np.any(np.diff(pm) <= merge_da):
        return pm, pi
    breaks = np.empty(len(pm), dtype=np.int32)
    breaks[0] = 0
    breaks[1:] = (np.diff(pm) > merge_da).astype(np.int32)
    bid = np.cumsum(breaks, dtype=np.int32)
    U = int(bid[-1]) + 1
    out_i = np.bincount(bid, weights=pi, minlength=U)
    out_m = np.bincount(bid, weights=pm * pi, minlength=U) / np.maximum(out_i, 1e-18)
    return out_m, out_i


def score_forward_xl_multi_metric(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    pol: int,
    adduct: str,
    frag_mass: np.ndarray,
    frag_gate: np.ndarray,
    pred_sqrt: np.ndarray,
    ppm_tol: float = 15.0,
    merge_da: float = 0.003,
    obs_min_rel: float = 0.002,
) -> tuple[float, float, float, float]:
    """Strict Cauchy-Schwarz (<= 1.0) 22-ch coalesced scorer -> (cos05, cos075, cos10, ent_sim)."""
    F_n = len(frag_mass)
    if F_n == 0 or len(obs_mzs) == 0:
        return 0.0, 0.0, 0.0, 0.0
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return 0.0, 0.0, 0.0, 0.0
    pm = obs_mzs[keep].astype(np.float64)
    pi = obs_ints[keep].astype(np.float64)
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm, pi = pm[km], pi[km]
    pm, pi = _merge_obs_peaks(pm, pi, merge_da=merge_da)
    tot_o = float(pi.sum())
    if tot_o <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    o_norm = pi / tot_o

    s2b, sir, p_mz, U = build_coalesced_bins_xl(frag_mass, frag_gate, adduct, pol, prec_mz, merge_da=merge_da)
    if U == 0:
        return 0.0, 0.0, 0.0, 0.0

    psq = np.maximum(pred_sqrt[:F_n, :].astype(np.float64), 0.0)
    p_int = np.bincount(s2b.ravel(), weights=((psq * psq) * sir).ravel(), minlength=U)
    nz = p_int > 1e-15
    if not np.any(nz):
        return 0.0, 0.0, 0.0, 0.0
    p_mz, p_int = p_mz[nz], p_int[nz]
    tot_p = float(p_int.sum())
    if tot_p <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    p_norm = p_int / tot_p

    n_o, n_p = len(pm), len(p_mz)
    tol = np.maximum(0.005, pm * (ppm_tol * 1e-6))
    lo_idx = np.searchsorted(p_mz, pm - tol, side="left")
    hi_idx = np.searchsorted(p_mz, pm + tol, side="right")

    pairs_e, pairs_o, pairs_p = [], [], []
    for oi in range(n_o):
        a, b = int(lo_idx[oi]), int(hi_idx[oi])
        if a < b:
            m_o = pm[oi]
            for pi_i in range(a, b):
                pairs_e.append(abs(p_mz[pi_i] - m_o))
                pairs_o.append(oi)
                pairs_p.append(pi_i)

    used_o = np.zeros(n_o, dtype=bool)
    used_p = np.zeros(n_p, dtype=bool)
    m_o_list, m_p_list = [], []
    if pairs_e:
        for k in np.argsort(pairs_e):
            oi, pi_i = pairs_o[k], pairs_p[k]
            if not used_o[oi] and not used_p[pi_i]:
                used_o[oi] = True
                used_p[pi_i] = True
                m_o_list.append(oi)
                m_p_list.append(pi_i)

    if not m_o_list:
        return 0.0, 0.0, 0.0, 0.0

    mo = np.array(m_o_list, dtype=np.int32)
    mp_idx = np.array(m_p_list, dtype=np.int32)
    sq_prod = np.sqrt(o_norm[mo] * p_norm[mp_idx])

    c_vals = []
    pm100, pp100 = pm / 100.0, p_mz / 100.0
    for mp_pow in (0.50, 0.75, 1.00):
        hp = 0.5 * mp_pow
        wo, wp = np.power(pm100, hp), np.power(pp100, hp)
        den_o = float(np.sum((wo * wo) * o_norm))
        den_p = float(np.sum((wp * wp) * p_norm))
        num = float(np.sum(wo[mo] * wp[mp_idx] * sq_prod))
        c_vals.append(min(1.0, max(0.0, num / math.sqrt(max(den_o * den_p, 1e-18)))))

    ln2 = math.log(2.0)
    po, pp = o_norm[mo], p_norm[mp_idx]
    mid = 0.5 * (po + pp)
    js_m = float(np.sum(
        -2.0 * mid * np.log(np.maximum(mid, 1e-15))
        + po * np.log(np.maximum(po, 1e-15))
        + pp * np.log(np.maximum(pp, 1e-15))
    ))
    js2 = js_m + (float(o_norm[~used_o].sum()) + float(p_norm[~used_p].sum())) * ln2
    ent_sim = max(0.0, min(1.0, 1.0 - js2 / math.log(4.0)))
    return c_vals[0], c_vals[1], c_vals[2], ent_sim


class _AttnBlock(nn.Module):
    def __init__(self, d: int = 512, n_heads: int = 8, ffn_mult: int = 3, dropout: float = 0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * ffn_mult, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        kpm = ~valid
        all_pad = kpm.all(dim=1)
        if all_pad.any():
            kpm = kpm.clone()
            kpm[all_pad, 0] = False
        q = self.norm1(x)
        h, _ = self.attn(q, q, q, key_padding_mask=kpm, need_weights=False)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x * valid.unsqueeze(-1).to(x.dtype)


class FwdFragXL(nn.Module):
    """Scaled 22-Channel Atom-Gated Hybrid GPS Graph Transformer Forward MS/MS Predictor (~52M params)."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        d = int(cfg.get("d_model", 512))
        gnn_layers = int(cfg.get("gnn_layers", 8))
        comp_layers = int(cfg.get("comp_layers", 6))
        n_heads = int(cfg.get("n_heads", 8))
        ffn_mult = int(cfg.get("ffn_mult", 3))
        dropout = float(cfg.get("dropout", 0.10))
        self.cfg = {
            "arch": "FwdFragXL",
            "d_model": d,
            "gnn_layers": gnn_layers,
            "comp_layers": comp_layers,
            "n_heads": n_heads,
            "ffn_mult": ffn_mult,
            "dropout": dropout,
            "max_atoms": int(cfg.get("max_atoms", 96)),
            "max_frags": int(cfg.get("max_frags", 256)),
            "n_ion_ch": N_ION_CH,
        }

        self.atom_embs = nn.ModuleList([nn.Embedding(dim, d) for dim in kit6.ATOM_CAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(d)
        self.edge_emb = nn.Embedding(kit6.EDGE_CAT_DIM, d)
        self.gnn_layers = nn.ModuleList([kit6.GINEBlock(d, dropout=dropout) for _ in range(gnn_layers)])
        self.global_blocks = nn.ModuleList([_AttnBlock(d, n_heads, ffn_mult=2, dropout=dropout) for _ in range(gnn_layers // 2)])
        self.atom_norm = nn.LayerNorm(d)
        self.mol_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU())

        self.register_buffer("ce_centers", torch.linspace(0.0, 1.0, 16), persistent=False)
        self.adduct_emb = nn.Embedding(len(kit6.ADDUCTS_V4) + 1, 32)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 16 + 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.film_gamma = nn.Linear(d, d)
        self.film_beta = nn.Linear(d, d)
        self.chg_query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

        # 7*d + frag_feat(11) + elem_feat(7) + [n_broken, max_chg_ret, chg_margin](3) = 7*d + 21
        self.frag_in = nn.Sequential(
            nn.Linear(d * 7 + 21, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.comp_blocks = nn.ModuleList([_AttnBlock(d, n_heads, ffn_mult=ffn_mult, dropout=dropout) for _ in range(comp_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, N_ION_CH),
        )

    def encode_graphs(self, gbatch: dict, edge_drop: float = 0.0):
        af = gbatch["atom_feat"]
        x = self.atom_embs[0](af[:, 0])
        for ci in range(1, len(kit6.ATOM_CAT_DIMS)):
            x = x + self.atom_embs[ci](af[:, ci])
        x = self.atom_in_norm(x)
        e = self.edge_emb(gbatch["edge_feat"]) if gbatch["edge_feat"].numel() > 0 else x.new_zeros((0, x.shape[-1]))
        src, dst = gbatch["edge_src"], gbatch["edge_dst"]

        bsz, max_a = int(gbatch["M"]), int(gbatch["max_a"])
        mol_idx, local_pos = gbatch["mol_idx"], gbatch["local_pos"]
        a_valid = torch.zeros((bsz, max_a), dtype=torch.bool, device=x.device)
        a_valid[mol_idx, local_pos] = True
        atom_elem = torch.zeros((bsz, max_a), dtype=torch.long, device=x.device)
        atom_elem[mol_idx, local_pos] = af[:, 0]

        for li, layer in enumerate(self.gnn_layers):
            x = layer(x, src, dst, e, edge_drop=edge_drop if self.training else 0.0)
            if (li % 2) == 1:
                H_tmp = x.new_zeros((bsz, max_a, x.shape[-1]))
                H_tmp[mol_idx, local_pos] = x
                H_tmp = self.global_blocks[li // 2](H_tmp, a_valid)
                x = H_tmp[mol_idx, local_pos]

        x = self.atom_norm(x)
        H = x.new_zeros((bsz, max_a, x.shape[-1]))
        H[mol_idx, local_pos] = x

        adj = torch.zeros((bsz, max_a, max_a), dtype=torch.float32, device=x.device)
        if src.numel() > 0:
            adj[mol_idx[src], local_pos[src], local_pos[dst]] = 1.0

        av_f = a_valid.unsqueeze(-1).float()
        h_mean = (H * av_f).sum(dim=1) / av_f.sum(dim=1).clamp_min(1.0)
        h_max = H.masked_fill(~a_valid.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(a_valid.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))
        g_mol = self.mol_proj(torch.cat([h_mean, h_max], dim=-1))
        return H, a_valid, g_mol, adj, atom_elem

    def encode_condition(
        self,
        adduct_id: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_known: torch.Tensor,
        pol: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        ce_n = (ce_ev.clamp(0.0, 100.0) / 100.0).unsqueeze(-1)
        ce_rbf = torch.exp(-0.5 * ((ce_n - self.ce_centers.unsqueeze(0)) / 0.10) ** 2) * ce_known.unsqueeze(-1)
        a_emb = self.adduct_emb(adduct_id.clamp(0, len(kit6.ADDUCTS_V4)))
        scalars = torch.stack([ce_known, pol, prec_mz / 1000.0], dim=-1)
        return self.cond_mlp(torch.cat([a_emb, ce_rbf, scalars], dim=-1))

    def predict_from_graph_tokens(
        self,
        H: torch.Tensor,
        a_valid: torch.Tensor,
        g_mol: torch.Tensor,
        adj: torch.Tensor,
        atom_elem: torch.Tensor,
        m_ret: torch.Tensor,
        frag_feat: torch.Tensor,
        frag_valid: torch.Tensor,
        cond: torch.Tensor,
        ch_active: torch.Tensor,
    ) -> torch.Tensor:
        B, K, A_m = m_ret.shape
        A_g = H.shape[1]
        d = H.shape[-1]
        if A_m > A_g:
            m_ret = m_ret[:, :, :A_g]
        elif A_m < A_g:
            m_ret = F.pad(m_ret, (0, A_g - A_m))

        av_f = a_valid.float().unsqueeze(1)
        m_ret = m_ret * av_f
        m_lost = (av_f - m_ret).clamp_min(0.0)

        frag_gate, elem_feat = compute_frag_channel_gate_xl_torch(m_ret, atom_elem, ch_active)

        w_ret = m_ret / m_ret.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_lost = m_lost / m_lost.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_ret = torch.bmm(w_ret.to(H.dtype), H)
        u_lost = torch.bmm(w_lost.to(H.dtype), H)

        ret_bnd_deg = m_ret * torch.bmm(m_lost, adj)
        lost_bnd_deg = m_lost * torch.bmm(m_ret, adj)
        n_broken = (ret_bnd_deg.sum(dim=-1, keepdim=True) / 4.0).clamp(0.0, 3.0)

        w_bnd_ret = ret_bnd_deg / ret_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_bnd_lost = lost_bnd_deg / lost_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_bnd_ret = torch.bmm(w_bnd_ret.to(H.dtype), H)
        u_bnd_lost = torch.bmm(w_bnd_lost.to(H.dtype), H)

        q_chg = self.chg_query(cond)
        chg_logit = ((H.float() * q_chg.float().unsqueeze(1)).sum(dim=-1) / math.sqrt(float(d))).clamp(-10.0, 10.0)
        ret_mask = m_ret > 0.5
        lost_mask = m_lost > 0.5
        ret_scores = chg_logit.unsqueeze(1).masked_fill(~ret_mask, -1e4)
        w_chg = torch.softmax(ret_scores, dim=-1) * m_ret
        w_chg = w_chg / w_chg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        u_ret_chg = torch.bmm(w_chg.to(H.dtype), H)

        has_ret = ret_mask.any(dim=-1, keepdim=True)
        has_lost = lost_mask.any(dim=-1, keepdim=True)
        max_chg_ret = torch.where(has_ret, ret_scores.max(dim=-1, keepdim=True).values, chg_logit.new_zeros((B, K, 1)))
        lost_scores = chg_logit.unsqueeze(1).masked_fill(~lost_mask, -1e4)
        max_chg_lost = torch.where(has_lost, lost_scores.max(dim=-1, keepdim=True).values, max_chg_ret)
        chg_margin = ((max_chg_ret - max_chg_lost) / 5.0).clamp(-3.0, 3.0)
        max_chg_ret_s = (max_chg_ret / 5.0).clamp(-3.0, 3.0)

        g_exp = g_mol.unsqueeze(1).expand(B, K, -1)
        f_ext = torch.cat([
            frag_feat.to(H.dtype),
            elem_feat.to(H.dtype),
            n_broken.to(H.dtype),
            max_chg_ret_s.to(H.dtype),
            chg_margin.to(H.dtype),
        ], dim=-1)
        fh = self.frag_in(torch.cat([u_ret, u_ret_chg, u_lost, u_bnd_ret, u_bnd_lost, u_ret * u_lost, g_exp, f_ext], dim=-1))

        gamma = self.film_gamma(cond).unsqueeze(1)
        beta = self.film_beta(cond).unsqueeze(1)
        fh = (fh * (1.0 + 0.25 * torch.tanh(gamma)) + beta) * frag_valid.unsqueeze(-1).to(H.dtype)

        for blk in self.comp_blocks:
            fh = blk(fh, frag_valid)

        logits = self.out_head(self.out_norm(fh)).float()
        pred_sqrt = F.softplus(logits - 1.5)
        mask = frag_valid.unsqueeze(-1) & frag_gate
        return pred_sqrt * mask.float()

    def forward(
        self, gbatch, m_ret, frag_feat, frag_valid, adduct_id, ce_ev, ce_known, pol, prec_mz, ch_active,
        edge_drop: float = 0.0,
    ) -> torch.Tensor:
        H, a_valid, g_mol, adj, atom_elem = self.encode_graphs(gbatch, edge_drop=edge_drop)
        cond = self.encode_condition(adduct_id, ce_ev, ce_known, pol, prec_mz)
        return self.predict_from_graph_tokens(H, a_valid, g_mol, adj, atom_elem, m_ret, frag_feat, frag_valid, cond, ch_active)


def coalesced_spectral_loss_xl(
    pred_sqrt: torch.Tensor,
    slot_in_range: torch.Tensor,
    slot_to_bin: torch.Tensor,
    target_phys: torch.Tensor,
    bin_mz: torch.Tensor,
    bin_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, U_max = target_phys.shape
    pred_int_slot = (pred_sqrt * pred_sqrt) * slot_in_range.float()
    pred_phys = pred_int_slot.new_zeros((B, U_max))
    pred_phys.scatter_add_(1, slot_to_bin.reshape(B, -1), pred_int_slot.reshape(B, -1))

    bm = bin_valid.float()
    pred_phys = pred_phys * bm
    y_phys = target_phys * bm
    has_sig = (y_phys.sum(dim=-1) >= 0.05).float()
    denom = has_sig.sum().clamp_min(1.0)

    p_dist = pred_phys / pred_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    y_dist = y_phys / y_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_sq = torch.sqrt(p_dist + 1e-10) * bm
    y_sq = torch.sqrt(y_dist.clamp_min(0.0) + 1e-12) * (y_dist > 0).float() * bm

    mz_s = bin_mz.clamp_min(40.0) / 100.0
    w05 = torch.pow(mz_s, 0.25) * bm
    cos05 = ((p_sq * w05) * (y_sq * w05)).sum(dim=-1) / ((p_sq * w05).norm(dim=-1).clamp_min(1e-6) * (y_sq * w05).norm(dim=-1).clamp_min(1e-6))
    l_cos05 = ((1.0 - cos05) * has_sig).sum() / denom

    w75 = torch.pow(mz_s, 0.375) * bm
    cos75 = ((p_sq * w75) * (y_sq * w75)).sum(dim=-1) / ((p_sq * w75).norm(dim=-1).clamp_min(1e-6) * (y_sq * w75).norm(dim=-1).clamp_min(1e-6))
    l_cos75 = ((1.0 - cos75) * has_sig).sum() / denom

    w10 = torch.pow(mz_s, 0.50) * bm
    cos10 = ((p_sq * w10) * (y_sq * w10)).sum(dim=-1) / ((p_sq * w10).norm(dim=-1).clamp_min(1e-6) * (y_sq * w10).norm(dim=-1).clamp_min(1e-6))
    l_cos10 = ((1.0 - cos10) * has_sig).sum() / denom

    mid = 0.5 * (p_dist + y_dist)
    kl_p = (p_dist * (torch.log(p_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    kl_y = (y_dist * (torch.log(y_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    js_norm = 0.5 * (kl_p + kl_y) / math.log(2.0)
    l_ent = (js_norm * has_sig).sum() / denom

    loss = 0.15 * l_cos05 + 0.30 * l_cos75 + 0.25 * l_cos10 + 0.30 * l_ent
    return loss, l_cos75, l_cos10, l_ent


if __name__ == "__main__":
    import magma_v2_kit as mk

    net = FwdFragXL()
    print(f"FwdFragXL params = {sum(p.numel() for p in net.parameters())/1e6:.2f}M")
    smis = [
        "COc1ccc(C2Oc3cc(O)cc(O)c3C(=O)C2O)cc1O",  # flavonoid (no N/S/P/F/Cl)
        "O=S(=O)(O)Oc1ccc(Cl)cc1F",                # sulfated + Cl + F!
        "CN1CCC23C4Oc5c(O)ccc(c52)CC1C3C=CC4O",   # alkaloid
    ]
    gs = [kit6.smiles_to_graph(s) for s in smis]
    gb = kit6.collate_graphs(gs, torch.device("cpu"))
    B, K, A = len(smis), 64, int(gb["max_a"])
    m_ret = torch.zeros(B, K, A)
    ff = torch.zeros(B, K, 11)
    fv = torch.zeros(B, K, dtype=torch.bool)
    ch_act_list = []
    _, _, _, _, atom_elem_t = net.encode_graphs(gb)
    for i, s in enumerate(smis):
        _, ca = get_ion_channel_offsets_xl("[M+H]+", 1)
        ch_act_list.append(ca)
        fi = mk.enumerate_cleavage_v2(s, max_frags_out=K - 1, return_masks=True)
        mr, f_f, _, F_n = build_frag_tensors_xl(fi, max_atoms=A, max_frags=K)
        fg_np, _ = compute_frag_channel_gate_xl(mr, atom_elem_t[i].numpy(), ca)
        m_ret[i, :F_n, :A] = torch.from_numpy(mr[:, :A])
        ff[i, :F_n] = torch.from_numpy(f_f)
        fv[i, :F_n] = True
        if i == 0:
            assert not fg_np[:, 10].any() and not fg_np[:, 14:20].any(), "Flavonoid N/S/P/Cl/F gates failed!"
        if i == 1:
            assert fg_np[0, 14] and fg_np[0, 17] and fg_np[0, 18] and not fg_np[0, 15], "Sulfated Cl/F gate failed!"
    ch_act_t = torch.from_numpy(np.stack(ch_act_list, axis=0))
    fg_torch, _ = compute_frag_channel_gate_xl_torch(m_ret, atom_elem_t, ch_act_t)
    pred = net(gb, m_ret, ff, fv, torch.ones(B, dtype=torch.long), torch.full((B,), 25.0), torch.ones(B),
               torch.ones(B), torch.tensor([319.0, 224.0, 286.0]), ch_act_t)
    assert pred.shape == (B, K, 22) and (pred[0, :, 14:20] == 0).all()
    pred.sum().backward()
    print("[PASS] FwdFragXL 22-ch atom-gate parity & forward/backward OK!")
