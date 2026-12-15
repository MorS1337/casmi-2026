#!/usr/bin/env python3
"""Self-contained, Kaggle-T4-safe (fp16/bf16) unified Track-2 scorer for CASMI 2026.

Scores any candidate list dict `{mid: [smi, ...]}` and query-spectrum dict `{mid: [row_dict, ...]}`
with all available verified Track-2 checkpoints in `weights_dir`:
  1. FwdFrag-Rank-55M        (`ff_rank55.pt`)       — 53.6M atom-gated 22-ch forward + same-formula InfoNCE
  2. FwdFrag-Rank-60M-S2     (`ff_rank60_s2.pt`)    — 59.4M Seed-2 forward (d=512, 9L GNN, 7L Comp) + InfoNCE
  3. FwdFrag-Rank-105M       (`ff_rank105.pt`)      — 105.0M forward (d=640, 10L GNN, 8L Comp) + InfoNCE
  4. FwdFrag-HardRank-105M   (`ff_hardrank105.pt`)  — 105.0M hard-regioisomer InfoNCE (optional)
  5. DreaMS-Graph-95M        (`dreams_graph95m.pt`) — 95M DreaMS SSL + 6L GINE peak<->atom late interaction
  6. DreaMS-CrossPhys-95M-v2 (`dreams_cp_v2.pt`)    — 21.6M zero-prior peak<->22-ch MAGMa cross-attention (frozen DreaMS)
  7. DreaMS-CrossPhys-95M-v3 (`dreams_cp_v3.pt`)    — 47.9M zero-prior d=512 head + 25.2M unfrozen top-2 DreaMS layers

Design invariants:
  - Builds RDKit graphs + 255-fragment MAGMa cleavage trees ONCE per unique candidate SMILES.
  - Uses `torch.float16` autocast on T4/V100 (`bfloat16` if supported), explicit `torch.cuda.empty_cache()` between models.
  - Shares frozen DreaMS bottom-5 transformer prefix across DreaMS-Graph, CrossPhys-v2, and CrossPhys-v3.
  - Wraps each model in `try/except` with exact per-model timing & coverage audit so no single failure blocks submission.
"""
from __future__ import annotations

import collections
import copy
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import dreams_crossphys as dcp
import dreams_graph as dg
import dreams_model as dm
import fwdfrag_xl_kit as xl
import magma_v2_kit as mk
import mol_featurizer as mf
import v6_phys_kit as kit6


def _amp_dtype(device: str) -> tuple[bool, torch.dtype]:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False, torch.float32
    # Use bfloat16 on Ampere+ (A100/H100), float16 on Turing/Volta (Kaggle T4/P100)
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _row_get(r: Any, key: str, default: Any = None) -> Any:
    if isinstance(r, dict):
        return r.get(key, default)
    return getattr(r, key, default)


def _parse_qrows(qrows_by_mid: dict[str, list[Any]], max_spectra: int = 32) -> dict[str, dict]:
    """Convert raw query-spectrum rows (dict or namedtuple) into grouped spectra."""
    qgroups: dict[str, dict] = {}
    for mid, rows in qrows_by_mid.items():
        grp = collections.defaultdict(list)
        for r in list(rows)[:max_spectra]:
            try:
                prec = float(_row_get(r, "precursor_mz"))
                if not math.isfinite(prec) or prec <= 0.0:
                    continue
                mz = kit6.array_value(_row_get(r, "ms2_mzs")).astype(np.float64, copy=False)
                it = kit6.array_value(_row_get(r, "ms2_normalized_intensities")).astype(np.float64, copy=False)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(_row_get(r, "adduct", "") or "")
                aid = kit6.adduct_to_index(ad)
                pol_s = str(_row_get(r, "ionization_mode", "positive") or "positive").lower()
                pol_i = -1 if pol_s.startswith("neg") else 1
                ce_v, ce_k = mf.parse_ce(_row_get(r, "collision_energy_ev"))
                key = (ad, aid, round(float(ce_v), 1), int(ce_k > 0.5), pol_i, round(prec, 1))
                grp[key].append((mz, it, prec))
            except Exception:
                continue
        if grp:
            qgroups[str(mid)] = dict(grp)
    return qgroups


def _build_mol_caches(top25_by_mid: dict[str, list[str]]) -> tuple[dict, dict, dict, dict, float]:
    """Build RDKit 2D graph + 255-fragment MAGMa cleavage tree + fragment tensors + elements ONCE per unique SMILES."""
    t0 = time.time()
    uniq = sorted({s for cs in top25_by_mid.values() for s in cs if isinstance(s, str) and s})
    gcache, fcache, elcache, ftcache = {}, {}, {}, {}
    for s in uniq:
        try:
            g = kit6.smiles_to_graph(s, max_atoms=96)
            fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
            m = Chem.MolFromSmiles(s)
            if g is not None and fi is not None and m is not None:
                gcache[s] = g
                fcache[s] = fi
                elcache[s] = np.array(
                    [kit6.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in m.GetAtoms()][: int(fi["n_atoms"])],
                    dtype=np.uint8,
                )
                ftcache[s] = xl.build_frag_tensors_xl(fi, max_atoms=g[0].shape[0], max_frags=256)
        except Exception:
            continue
    return gcache, fcache, elcache, ftcache, time.time() - t0


@torch.no_grad()
def score_fwdfrag_model(
    ckpt_path: Path,
    top25_by_mid: dict[str, list[str]],
    gcache: dict,
    fcache: dict,
    elcache: dict,
    qgroups: dict,
    device: str = "cuda",
    force_dtype: torch.dtype | None = None,
    ftcache: dict | None = None,
) -> tuple[dict[str, dict[str, float | None]], float, float]:
    """Score all molecules with a FwdFragXL / FwdFrag-Rank checkpoint (returns scores, load_s, infer_s)."""
    use_amp, amp_dt = _amp_dtype(device)
    if force_dtype is not None:
        use_amp = force_dtype in (torch.float16, torch.bfloat16) and str(device).startswith("cuda")
        amp_dt = force_dtype

    t_load0 = time.time()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = xl.FwdFragXL(dict(ck["cfg"])).to(device)
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    load_s = time.time() - t_load0
    t_inf0 = time.time()
    dummy_g = kit6.smiles_to_graph("C", max_atoms=96)

    scores_multi: dict[str, dict[str, float | None]] = {}
    for mid, cs in top25_by_mid.items():
        grp = qgroups.get(mid)
        if not grp or not cs:
            continue
        K = len(cs)
        gs, vg, mr_l, ff_l, fm_l, fn_l, el_l = [], [], [], [], [], [], []
        for s in cs:
            g, fi, el = gcache.get(s), fcache.get(s), elcache.get(s)
            if g is not None and fi is not None and el is not None:
                gs.append(g); vg.append(True)
                mr, ff, fm, fn = ftcache[s] if (ftcache is not None and s in ftcache) else xl.build_frag_tensors_xl(fi, max_atoms=g[0].shape[0], max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn); el_l.append(el)
            else:
                gs.append(dummy_g); vg.append(False)
                mr_l.append(np.zeros((1, 1), dtype=np.float32)); ff_l.append(np.zeros((1, 11), dtype=np.float32))
                fm_l.append(np.zeros((1,), dtype=np.float64)); fn_l.append(0); el_l.append(np.zeros((1,), dtype=np.uint8))
        if not any(vg):
            continue
        gb = kit6.collate_graphs(gs, torch.device(device))
        A_max, F_max = int(gb["max_a"]), max(max(fn_l), 1)
        m_ret = torch.zeros((K, F_max, A_max), dtype=torch.float32, device=device)
        f_feat = torch.zeros((K, F_max, 11), dtype=torch.float32, device=device)
        f_val = torch.zeros((K, F_max), dtype=torch.bool, device=device)
        for ci in range(K):
            if fn_l[ci] > 0:
                na = mr_l[ci].shape[1]
                m_ret[ci, : fn_l[ci], :na] = torch.from_numpy(mr_l[ci]).to(device)
                f_feat[ci, : fn_l[ci]] = torch.from_numpy(ff_l[ci]).to(device)
                f_val[ci, : fn_l[ci]] = True

        with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
            H, a_val, g_mol, adj, atom_elem = model.encode_graphs(gb, edge_drop=0.0)

        acc_mul = np.zeros(K, dtype=np.float64)
        n_sp = 0
        for (ad_s, aid, ce_r, cek, pol_i, prec_r), spl in grp.items():
            _, ca = xl.get_ion_channel_offsets_xl(ad_s, pol_i)
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                cond = model.encode_condition(
                    torch.full((K,), int(aid), dtype=torch.long, device=device),
                    torch.full((K,), float(ce_r), dtype=torch.float32, device=device),
                    torch.full((K,), float(cek), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(prec_r), dtype=torch.float32, device=device),
                )
                pred = model.predict_from_graph_tokens(
                    H, a_val, g_mol, adj, atom_elem, m_ret, f_feat, f_val,
                    cond, torch.from_numpy(ca).to(device).unsqueeze(0).expand(K, -1),
                )
            pred_np = pred.float().cpu().numpy()
            fg_list = [
                xl.compute_frag_channel_gate_xl(mr_l[ci], el_l[ci], ca)[0] if vg[ci] and fn_l[ci] > 0 else None
                for ci in range(K)
            ]
            for obs_mz, obs_it, prec in spl:
                for ci in range(K):
                    if not vg[ci] or fn_l[ci] == 0 or fg_list[ci] is None:
                        continue
                    mul_s, _, _, _ = xl.score_forward_xl_multi_metric(
                        obs_mz, obs_it, prec, pol_i, ad_s,
                        fm_l[ci], fg_list[ci], pred_np[ci, : fn_l[ci]],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                    )
                    acc_mul[ci] += float(mul_s)
                n_sp += 1
        if n_sp > 0:
            scores_multi[mid] = {s: (float(acc_mul[i] / n_sp) if vg[i] else None) for i, s in enumerate(cs)}

    infer_s = time.time() - t_inf0
    del model, ck, sd
    _free_cuda()
    return scores_multi, load_s, infer_s


class _DreaMSTopAdapter(nn.Module):
    """Lightweight top-K transformer layers (default 5, 6 + final norm) for CrossPhys-v3."""

    def __init__(self, dreams: dg.DreaMSGraph95M, unfrozen_from: int = 5):
        super().__init__()
        te = dreams.backbone.transformer_encoder
        self.unfrozen_from = int(unfrozen_from)
        self.n_layers = int(te.n_layers)
        self.rp = float(te.rp)
        self.atts = nn.ModuleList([copy.deepcopy(te.atts[i]) for i in range(self.unfrozen_from, self.n_layers)])
        self.ffs = nn.ModuleList([copy.deepcopy(te.ffs[i]) for i in range(self.unfrozen_from, self.n_layers)])
        self.scales = nn.ModuleList(
            [copy.deepcopy(te.scales[j]) for i in range(self.unfrozen_from, self.n_layers) for j in (2 * i, 2 * i + 1)]
            + [copy.deepcopy(te.scales[-1])]
        )

    def forward(self, x: torch.Tensor, bias: torch.Tensor, qmask: torch.Tensor | None) -> torch.Tensor:
        for idx in range(len(self.atts)):
            h = self.atts[idx](self.scales[2 * idx](x), bias, qmask)
            x = x + F.dropout(h, p=self.rp, training=self.training)
            h = self.ffs[idx](self.scales[2 * idx + 1](x))
            x = x + F.dropout(h, p=self.rp, training=self.training)
        return self.scales[-1](x)


@torch.no_grad()
def _encode_dreams_prefix(
    dreams: dg.DreaMSGraph95M,
    spec: torch.Tensor,
    ad_dm: torch.Tensor,
    pol: torch.Tensor,
    ce: torch.Tensor,
    ce_known: torch.Tensor,
    unfrozen_from: int,
    use_amp: bool,
    amp_dt: torch.dtype,
):
    bb = dreams.backbone
    te = bb.transformer_encoder
    with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
        pol_ix = (pol > 0).long()
        ce_f = torch.cat([dreams.ce_emb(ce / 10.0 + 1.0) * ce_known.unsqueeze(-1), ce_known.unsqueeze(-1)], dim=-1)
        prec_add = dreams.ad_emb(ad_dm.clamp(0, dreams.gcfg.n_adducts - 1)) + dreams.pol_emb(pol_ix) + dreams.cond_mlp(ce_f)
        sp = spec.float()
        pad = sp[..., 0] == 0
        x, Ff = bb.embed(sp)
        x = torch.cat([x[:, :1] + prec_add.to(x.dtype).unsqueeze(1), x[:, 1:]], dim=1)
        B, n = pad.shape
        s = Ff.float().sum(-1)
        bias = (-s)[:, None, None, :].expand(B, 1, n, n)
        if bb.cfg.pad_mode == "faithful":
            qmask = pad[:, None, :, None]
            bias = bias.masked_fill(qmask, 0.0).contiguous()
        else:
            qmask = None
            bias = bias.masked_fill(pad[:, None, None, :], float("-inf")).contiguous()
        for i in range(unfrozen_from):
            x = te._layer(i, x, bias, qmask)
    return x, bias, qmask


@torch.no_grad()
def _score_dreams_graph_loaded(
    dreams: dg.DreaMSGraph95M,
    top25_by_mid: dict[str, list[str]],
    qrows_by_mid: dict[str, list[dict]],
    device: str,
    use_amp: bool,
    amp_dt: torch.dtype,
    mol_cache: tuple[dict, list, list] | None = None,
) -> dict[str, dict[str, float | None]]:
    """Score arbitrary candidate lists with an already-loaded DreaMSGraph95M (NO MAGMa needed)."""
    dg_scores: dict[str, dict[str, float | None]] = {}
    scale = float(dreams.gcfg.logit_scale)
    bp = float(dreams.log_beta_p2a.clamp(math.log(0.5), math.log(15.0)).exp().item())
    ba = float(dreams.log_beta_a2p.clamp(math.log(0.5), math.log(15.0)).exp().item())

    if mol_cache is None:
        uniq = sorted({s for cs in top25_by_mid.values() for s in cs if isinstance(s, str) and s})
        smi_to_idx: dict[str, int] = {}
        g_list, mf_list = [], []
        for s in uniq:
            ga = dg.smiles_to_graph_arrays(s, max_atoms=96)
            ft = mf.featurize_smiles(s)
            if ga is not None and ft is not None:
                smi_to_idx[s] = len(g_list)
                g_list.append(ga)
                mf_list.append(mf.unpack_mol_features(ft[0][None], ft[1][None], ft[2][None])[0])
    else:
        smi_to_idx, g_list, mf_list = mol_cache

    N = len(g_list)
    zm_l, at_l, aw_l, av_l = [], [], [], []
    for i0 in range(0, N, 128):
        sub_g = g_list[i0 : i0 + 128]
        sub_m = torch.from_numpy(np.stack(mf_list[i0 : i0 + 128], axis=0)).to(device)
        M = len(sub_g)
        max_a = max(g[0].shape[0] for g in sub_g)
        af_l, mi_l, lp_l, es_l, ed_l, ef_l = [], [], [], [], [], []
        off = 0
        for bi, (af, es, ed, ef) in enumerate(sub_g):
            na = af.shape[0]
            af_l.append(af.astype(np.int64))
            mi_l.append(np.full(na, bi, dtype=np.int64))
            lp_l.append(np.arange(na, dtype=np.int64))
            if len(es) > 0:
                es_l.append(es.astype(np.int64) + off)
                ed_l.append(ed.astype(np.int64) + off)
                ef_l.append(ef.astype(np.int64))
            off += na
        gb = {
            "atom_feat": torch.from_numpy(np.concatenate(af_l, axis=0)).to(device),
            "mol_idx": torch.from_numpy(np.concatenate(mi_l, axis=0)).to(device),
            "local_pos": torch.from_numpy(np.concatenate(lp_l, axis=0)).to(device),
            "edge_src": torch.from_numpy(np.concatenate(es_l, axis=0) if es_l else np.zeros(0, dtype=np.int64)).to(device),
            "edge_dst": torch.from_numpy(np.concatenate(ed_l, axis=0) if ed_l else np.zeros(0, dtype=np.int64)).to(device),
            "edge_feat": torch.from_numpy(np.concatenate(ef_l, axis=0) if ef_l else np.zeros(0, dtype=np.int64)).to(device),
            "M": M, "max_a": max_a,
        }
        with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
            zm, at, aw, av = dreams.encode_molecules(gb, sub_m.float(), edge_drop=0.0)
        pad = 96 - at.shape[1]
        if pad > 0:
            at = F.pad(at, (0, 0, 0, pad))
            aw = F.pad(aw, (0, pad))
            av = F.pad(av, (0, pad), value=False)
        zm_l.append(zm.float().cpu()); at_l.append(at.float().cpu()); aw_l.append(aw.float().cpu()); av_l.append(av.cpu())

    ZM = torch.cat(zm_l, dim=0).to(device) if zm_l else None
    AT = torch.cat(at_l, dim=0).to(device) if at_l else None
    AW = torch.cat(aw_l, dim=0).to(device) if aw_l else None
    AV = torch.cat(av_l, dim=0).to(device) if av_l else None

    if ZM is not None:
        for mid, cs in top25_by_mid.items():
            rows = list(qrows_by_mid.get(mid) or [])[:32]
            if not rows or not cs:
                continue
            c_ix = [smi_to_idx.get(s, -1) for s in cs]
            valid_pos = [i for i, ix in enumerate(c_ix) if ix >= 0]
            if not valid_pos:
                continue
            sp_ts, ads, pols, ces, ceks = [], [], [], [], []
            for r in rows:
                try:
                    prec = float(_row_get(r, "precursor_mz"))
                    if not math.isfinite(prec) or prec <= 0.0:
                        continue
                    mz = kit6.array_value(_row_get(r, "ms2_mzs")).astype(np.float64, copy=False)
                    it = kit6.array_value(_row_get(r, "ms2_normalized_intensities")).astype(np.float64, copy=False)
                    if len(mz) != len(it) or len(mz) < 2:
                        continue
                    ad = str(_row_get(r, "adduct", "[M+H]+") or "[M+H]+")
                    pol_i = -1 if str(_row_get(r, "ionization_mode", "positive") or "positive").lower().startswith("neg") else 1
                    ce_v, ce_k = mf.parse_ce(_row_get(r, "collision_energy_ev"))
                    sp_ts.append(mf.spec_to_dreams_tensor(mz, it, prec, pol_i, n_peaks=100, neg_shift=True, aug=False))
                    ads.append(mf.adduct_to_index(ad)); pols.append(float(pol_i)); ces.append(ce_v); ceks.append(ce_k)
                except Exception:
                    continue
            if not sp_ts:
                continue
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                zs, pt, pw, pv, _, _ = dreams.encode_spectra(
                    torch.from_numpy(np.stack(sp_ts, axis=0)).to(device),
                    torch.tensor(ads, dtype=torch.long, device=device),
                    torch.tensor(pols, dtype=torch.float32, device=device),
                    torch.tensor(ces, dtype=torch.float32, device=device),
                    torch.tensor(ceks, dtype=torch.float32, device=device),
                )
            zs, pt, pw = zs.float(), pt.float(), pw.float()
            ix_t = torch.tensor([c_ix[i] for i in valid_pos], dtype=torch.long, device=device)
            zm_c, at_c, aw_c, av_c = ZM[ix_t], AT[ix_t], AW[ix_t], AV[ix_t]
            acc = np.zeros(len(valid_pos), dtype=np.float64)
            for si in range(len(sp_ts)):
                glob = scale * (zm_c @ zs[si])
                sim = torch.einsum("pd,kad->kpa", pt[si], at_c)
                p2a = (pw[si].unsqueeze(0) * sim.masked_fill(~av_c.unsqueeze(1), -1.0).max(dim=-1).values).sum(dim=-1)
                a2p = (aw_c * sim.masked_fill(~pv[si].unsqueeze(0).unsqueeze(-1), -1.0).max(dim=1).values).sum(dim=-1)
                acc += (glob + bp * p2a + ba * a2p).cpu().numpy()
            acc /= len(sp_ts)
            mp = {s: None for s in cs}
            for pos_i, val in zip(valid_pos, acc):
                mp[cs[pos_i]] = float(val)
            dg_scores[mid] = mp

    del ZM, AT, AW, AV, zm_l, at_l, aw_l, av_l
    _free_cuda()
    return dg_scores


@torch.no_grad()
def score_dreams_graph_only(
    ckpt_paths: list[Path],
    cands_by_mid: dict[str, list[str]],
    qrows_by_mid: dict[str, list[dict]],
    device: str = "cuda",
    force_dtype: torch.dtype | None = None,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Ultra-fast zero-MAGMa DreaMS-Graph scorer for Stage-1 Cell 10 / VT OVERLAY (supports 1+ seeds)."""
    use_amp, amp_dt = _amp_dtype(device)
    if force_dtype is not None:
        use_amp = force_dtype in (torch.float16, torch.bfloat16) and str(device).startswith("cuda")
        amp_dt = force_dtype
    uniq = sorted({s for cs in cands_by_mid.values() for s in cs if isinstance(s, str) and s})
    smi_to_idx: dict[str, int] = {}
    g_list, mf_list = [], []
    for s in uniq:
        ga = dg.smiles_to_graph_arrays(s, max_atoms=96)
        ft = mf.featurize_smiles(s)
        if ga is not None and ft is not None:
            smi_to_idx[s] = len(g_list)
            g_list.append(ga)
            mf_list.append(mf.unpack_mol_features(ft[0][None], ft[1][None], ft[2][None])[0])
    mol_cache = (smi_to_idx, g_list, mf_list)
    out = {}
    for p in ckpt_paths:
        if not p.exists():
            continue
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        gcfg = dg.GraphCfg(**ck["gcfg"])
        bcfg = dm.BackboneCfg(**ck["bcfg"])
        bcfg.fourier_ckpt = False
        dreams = dg.DreaMSGraph95M(gcfg=gcfg, bcfg=bcfg).to(device)
        dreams.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}, strict=True)
        dreams.eval()
        del ck
        out[p.stem] = _score_dreams_graph_loaded(dreams, cands_by_mid, qrows_by_mid, device, use_amp, amp_dt, mol_cache=mol_cache)
        del dreams
        _free_cuda()
    return out


@torch.no_grad()
def score_dreams_suite(
    dg_ckpt: Path,
    cpv2_ckpt: Path | None,
    cpv3_ckpt: Path | None,
    top25_by_mid: dict[str, list[str]],
    qrows_by_mid: dict[str, list[dict]],
    gcache: dict,
    fcache: dict,
    qgroups: dict,
    device: str = "cuda",
    force_dtype: torch.dtype | None = None,
    cpv4_ckpt: Path | None = None,
    ftcache: dict | None = None,
) -> tuple[dict, dict, dict, dict]:
    """Score DreaMS-Graph-95M and CrossPhys v2/v3/v4 sharing the 95M backbone prefix."""
    use_amp, amp_dt = _amp_dtype(device)
    if force_dtype is not None:
        use_amp = force_dtype in (torch.float16, torch.bfloat16) and str(device).startswith("cuda")
        amp_dt = force_dtype

    ck = torch.load(str(dg_ckpt), map_location="cpu", weights_only=False)
    gcfg = dg.GraphCfg(**ck["gcfg"])
    bcfg = dm.BackboneCfg(**ck["bcfg"])
    bcfg.fourier_ckpt = False
    dreams = dg.DreaMSGraph95M(gcfg=gcfg, bcfg=bcfg).to(device)
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    dreams.load_state_dict(sd, strict=True)
    dreams.eval()
    del ck, sd

    # --- A. DreaMS-Graph-95M (v1) ---
    dg_scores = _score_dreams_graph_loaded(dreams, top25_by_mid, qrows_by_mid, device, use_amp, amp_dt)

    # --- B, C, D. CrossPhys v2 (frozen), v3 (unfrozen top-2), v4 (unfrozen top-3) ---
    cpv2_scores: dict[str, dict[str, float | None]] = {}
    cpv3_scores: dict[str, dict[str, float | None]] = {}
    cpv4_scores: dict[str, dict[str, float | None]] = {}

    head_v2 = None
    if cpv2_ckpt is not None and cpv2_ckpt.exists():
        ck2 = torch.load(str(cpv2_ckpt), map_location="cpu", weights_only=False)
        head_v2 = dcp.DreaMSCrossPhysV2(dict(ck2["cfg"])).to(device)
        head_v2.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck2["state_dict"].items()}, strict=True)
        head_v2.eval()
        del ck2

    def _load_adapted_cp(base_dreams, cp_p: Path | None):
        if cp_p is None or not cp_p.exists():
            return None, None, None
        ck_a = torch.load(str(cp_p), map_location="cpu", weights_only=False)
        u_from = int(ck_a["unfrozen_from"])
        t_mod = _DreaMSTopAdapter(base_dreams, unfrozen_from=u_from).to(device)
        t_mod.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck_a["top2_state_dict"].items()}, strict=True)
        t_mod.eval()
        h_mod = dcp.DreaMSCrossPhysV2(dict(ck_a["cfg"])).to(device)
        h_mod.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck_a["head_state_dict"].items()}, strict=True)
        h_mod.eval()
        del ck_a
        return h_mod, t_mod, u_from

    head_v3, top_v3, unf_v3 = _load_adapted_cp(dreams, cpv3_ckpt)
    head_v4, top_v4, unf_v4 = _load_adapted_cp(dreams, cpv4_ckpt)

    adapted = []
    if head_v3 is not None:
        adapted.append(("v3", head_v3, top_v3, unf_v3, cpv3_scores))
    if head_v4 is not None:
        adapted.append(("v4", head_v4, top_v4, unf_v4, cpv4_scores))

    if head_v2 is not None or adapted:
        te = dreams.backbone.transformer_encoder
        min_unf = min([u for _, _, _, u, _ in adapted] + [te.n_layers])
        dummy_g = kit6.smiles_to_graph("C", max_atoms=96)
        for mid, cs in top25_by_mid.items():
            grp = qgroups.get(mid)
            if not grp or not cs:
                continue
            K = len(cs)
            gs, vg, mr_l, ff_l, fm_l, fn_l = [], [], [], [], [], []
            for s in cs:
                g, fi = gcache.get(s), fcache.get(s)
                if g is not None and fi is not None:
                    gs.append(g); vg.append(True)
                    mr, ff, fm, fn = ftcache[s] if (ftcache is not None and s in ftcache) else xl.build_frag_tensors_xl(fi, max_atoms=g[0].shape[0], max_frags=256)
                    mr_l.append(mr); ff_l.append(ff); fm_l.append(fm.astype(np.float32)); fn_l.append(fn)
                else:
                    gs.append(dummy_g); vg.append(False)
                    mr_l.append(np.zeros((1, 1), dtype=np.float32)); ff_l.append(np.zeros((1, 11), dtype=np.float32))
                    fm_l.append(np.zeros((1,), dtype=np.float32)); fn_l.append(0)
            if not any(vg):
                continue

            gb = kit6.collate_graphs(gs, torch.device(device))
            A_max, F_max = int(gb["max_a"]), max(max(fn_l), 1)
            m_ret = torch.zeros((K, F_max, A_max), dtype=torch.float32, device=device)
            f_feat = torch.zeros((K, F_max, 11), dtype=torch.float32, device=device)
            f_mass = torch.zeros((K, F_max), dtype=torch.float32, device=device)
            f_val = torch.zeros((K, F_max), dtype=torch.bool, device=device)
            for ci in range(K):
                if fn_l[ci] > 0:
                    na = mr_l[ci].shape[1]
                    m_ret[ci, : fn_l[ci], :na] = torch.from_numpy(mr_l[ci]).to(device)
                    f_feat[ci, : fn_l[ci]] = torch.from_numpy(ff_l[ci]).to(device)
                    f_mass[ci, : fn_l[ci]] = torch.from_numpy(fm_l[ci]).to(device)
                    f_val[ci, : fn_l[ci]] = True

            sp_meta, spec_ts, sel_is, mzs_r, its_r, pvs = [], [], [], [], [], []
            ad_dms, pols_q, ces_q, ceks_q = [], [], [], []
            for (ad_s, aid, ce_r, cek, pol_i, _prec_r), spl in grp.items():
                ad_dm = mf.adduct_to_index(ad_s)
                offs, ca = xl.get_ion_channel_offsets_xl(ad_s, pol_i)
                for mz, it, prec in spl:
                    st_arr, si_arr, mr_arr, ir_arr, pv_arr = dcp.extract_dreams_tokens_and_peaks(
                        mz, it, prec, pol_i, max_peaks_cross=64, n_peaks_dreams=100, neg_shift=True, aug=False,
                    )
                    if not pv_arr.any():
                        continue
                    spec_ts.append(st_arr); sel_is.append(si_arr); mzs_r.append(mr_arr); its_r.append(ir_arr); pvs.append(pv_arr)
                    ad_dms.append(ad_dm); pols_q.append(float(pol_i)); ces_q.append(float(ce_r)); ceks_q.append(float(cek))
                    sp_meta.append((aid, float(ce_r), float(cek), float(pol_i), float(prec), ca, offs.astype(np.float32)))
            if not sp_meta:
                continue

            sel_t = torch.from_numpy(np.stack(sel_is, axis=0)).to(device)
            x_base, bias, qmask = _encode_dreams_prefix(
                dreams,
                torch.from_numpy(np.stack(spec_ts, axis=0)).to(device),
                torch.tensor(ad_dms, dtype=torch.long, device=device),
                torch.tensor(pols_q, dtype=torch.float32, device=device),
                torch.tensor(ces_q, dtype=torch.float32, device=device),
                torch.tensor(ceks_q, dtype=torch.float32, device=device),
                unfrozen_from=min_unf, use_amp=use_amp, amp_dt=amp_dt,
            )
            # Cache intermediate frozen layer states needed by v2/v3/v4 without recomputing!
            layer_states = {min_unf: x_base}
            need_max = te.n_layers if head_v2 is not None else max([u for _, _, _, u, _ in adapted])
            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                xc = x_base
                for li in range(min_unf, need_max):
                    xc = te._layer(li, xc, bias, qmask)
                    layer_states[li + 1] = xc

            def _run_cp_head(h_mod, x_out):
                hp_prec = x_out[:, 0]
                hp_pk = torch.gather(x_out[:, 1:], 1, sel_t.unsqueeze(-1).expand(-1, -1, x_out.shape[-1]))
                with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                    Hm, avm, gmm, adjm, aem = h_mod.encode_graphs(gb, edge_drop=0.0)
                sc_acc = np.zeros(K, dtype=np.float64)
                for si_k, (aid, ce_r, cek, pol_f, prec, ca, offs_f) in enumerate(sp_meta):
                    with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                        sc = h_mod.score_from_cached_graph_and_dreams(
                            hp_prec[si_k : si_k + 1].expand(K, -1),
                            hp_pk[si_k : si_k + 1].expand(K, -1, -1),
                            torch.from_numpy(mzs_r[si_k]).to(device).unsqueeze(0).expand(K, -1),
                            torch.from_numpy(its_r[si_k]).to(device).unsqueeze(0).expand(K, -1),
                            torch.from_numpy(pvs[si_k]).to(device).unsqueeze(0).expand(K, -1),
                            Hm, avm, gmm, adjm, aem, m_ret, f_feat, f_mass, f_val,
                            torch.full((K,), aid, dtype=torch.long, device=device),
                            torch.full((K,), ce_r, dtype=torch.float32, device=device),
                            torch.full((K,), cek, dtype=torch.float32, device=device),
                            torch.full((K,), pol_f, dtype=torch.float32, device=device),
                            torch.full((K,), prec, dtype=torch.float32, device=device),
                            torch.from_numpy(ca).to(device).unsqueeze(0).expand(K, -1),
                            torch.from_numpy(offs_f).to(device).unsqueeze(0).expand(K, -1),
                        )
                    sc_acc += sc.float().cpu().numpy()
                return {s: (float(sc_acc[i] / len(sp_meta)) if vg[i] else None) for i, s in enumerate(cs)}

            if head_v2 is not None:
                with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                    x_v2 = te.scales[-1](layer_states[te.n_layers])
                cpv2_scores[mid] = _run_cp_head(head_v2, x_v2)

            for _, h_mod, t_mod, u_from, dst_dict in adapted:
                with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_amp):
                    x_ad = t_mod(layer_states[u_from], bias, qmask)
                dst_dict[mid] = _run_cp_head(h_mod, x_ad)

    del dreams, head_v2, head_v3, top_v3, head_v4, top_v4
    _free_cuda()
    return dg_scores, cpv2_scores, cpv3_scores, cpv4_scores


def score_all_track2(
    top25_by_mid: dict[str, list[str]],
    qrows_by_mid: dict[str, list[dict]],
    weights_dir: str | Path,
    device: str = "cuda",
    force_dtype: torch.dtype | None = None,
) -> tuple[dict[str, dict[str, dict[str, float | None]]], dict[str, Any]]:
    """Run all present Track-2 models cleanly and return `(scores_by_model, audit)`."""
    t_all = time.time()
    wdir = Path(weights_dir)
    qgroups = _parse_qrows(qrows_by_mid, max_spectra=32)
    gcache, fcache, elcache, ftcache, prep_s = _build_mol_caches(top25_by_mid)

    audit: dict[str, Any] = {
        "prep_s": round(prep_s, 2),
        "n_mols": len(top25_by_mid),
        "n_qgroups": len(qgroups),
        "n_valid_smiles": len(gcache),
        "models": {},
        "errors": {},
    }
    out: dict[str, dict] = {}

    for key, fname in [
        ("ff_rank55", "ff_rank55.pt"),
        ("ff_rank60_s2", "ff_rank60_s2.pt"),
        ("ff_rank105", "ff_rank105.pt"),
        ("ff_hardrank105", "ff_hardrank105.pt"),
    ]:
        p = wdir / fname
        if not p.exists():
            continue
        try:
            sc, load_s, inf_s = score_fwdfrag_model(
                p, top25_by_mid, gcache, fcache, elcache, qgroups,
                device=device, force_dtype=force_dtype, ftcache=ftcache,
            )
            out[key] = sc
            audit["models"][key] = {"n_scored": len(sc), "load_s": round(load_s, 2), "infer_s": round(inf_s, 2)}
        except Exception as e:
            audit["errors"][key] = repr(e)
            out[key] = {}

    dg_p = wdir / "dreams_graph95m.pt"
    if dg_p.exists():
        t0 = time.time()
        try:
            cp2_p = wdir / "dreams_cp_v2.pt"
            cp3_p = wdir / "dreams_cp_v3.pt"
            cp4_p = wdir / "dreams_cp_v4.pt"
            dgs, cp2s, cp3s, cp4s = score_dreams_suite(
                dg_p,
                cp2_p if cp2_p.exists() else None,
                cp3_p if cp3_p.exists() else None,
                top25_by_mid, qrows_by_mid, gcache, fcache, qgroups,
                device=device, force_dtype=force_dtype,
                cpv4_ckpt=cp4_p if cp4_p.exists() else None,
                ftcache=ftcache,
            )
            out["dreams_graph"] = dgs
            if cp2s:
                out["dreams_cp_v2"] = cp2s
            if cp3s:
                out["dreams_cp_v3"] = cp3s
            if cp4s:
                out["dreams_cp_v4"] = cp4s
            audit["models"]["dreams_suite"] = {
                "dg": len(dgs), "cp_v2": len(cp2s), "cp_v3": len(cp3s), "cp_v4": len(cp4s),
                "s": round(time.time() - t0, 2),
            }
        except Exception as e:
            audit["errors"]["dreams_suite"] = repr(e)

    dg2_p = wdir / "dreams_graph_v2.pt"
    if dg2_p.exists():
        t0 = time.time()
        try:
            res2 = score_dreams_graph_only([dg2_p], top25_by_mid, qrows_by_mid, device=device, force_dtype=force_dtype)
            dgs2 = res2.get(dg2_p.stem, {})
            out["dreams_graph_v2"] = dgs2
            audit["models"]["dreams_graph_v2"] = {"n_scored": len(dgs2), "s": round(time.time() - t0, 2)}
        except Exception as e:
            audit["errors"]["dreams_graph_v2"] = repr(e)

    audit["total_s"] = round(time.time() - t_all, 2)
    return out, audit
