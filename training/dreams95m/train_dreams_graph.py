#!/usr/bin/env python3
"""Trainer for DreaMS-Graph-95M (95M DreaMS Peak Tokens <-> 5L Bond-Aware 2D GNN Atom Tokens MaxSim).

Key upgrades over Dual-v1/v2:
  - 5L Bond-Aware 2D GNN + Bidirectional Peak<->Atom MaxSim on [1 pos + 32 hard same-formula isomers]
  - Cross-spectrum invariance alignment (32 paired second spectra per batch -> cross-CE/adduct/polarity)
  - 3-tier molecule balance (enveda-180 = 1x, real metabolomics = 4x, NP-rich riken/gnps/enveda-np = 8x)
  - GRL is_e180 domain discriminator + fixed calibrated scale=12.5 + label_smoothing=0.05 + EMA(0.999)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dreams_graph import (
    GraphCfg,
    build_dreams_graph,
    collate_graphs_csr,
    graph_dict_to_device,
    save_graph_ckpt,
)
from mol_featurizer import spec_to_dreams_tensor, unpack_mol_features


class InMemoryGraphSpectrumStore:
    def __init__(self, cache_dir: Path, w_real: float = 4.0, w_np: float = 8.0, prefer_real_spec_p: float = 0.90):
        t0 = time.time()
        self.mol_fp_packed = np.load(cache_dir / "mol_fp_packed.npy")
        self.mol_maccs_packed = np.load(cache_dir / "mol_maccs_packed.npy")
        self.mol_phys = np.load(cache_dir / "mol_phys.npy")
        self.mol_mass = np.load(cache_dir / "mol_mass.npy")
        self.mol_form_id = np.load(cache_dir / "mol_form_id.npy")
        self.form_ptr = np.load(cache_dir / "form_ptr.npy")
        self.form_mols = np.load(cache_dir / "form_mols.npy")
        self.mass_order = np.load(cache_dir / "mass_order.npy")
        self.mol_mass_rank = np.load(cache_dir / "mol_mass_rank.npy")
        self.mol_tier = np.load(cache_dir / "mol_tier.npy")

        self.mol_atom_ptr = np.load(cache_dir / "mol_atom_ptr.npy")
        self.mol_atom_feat = np.load(cache_dir / "mol_atom_feat.npy")
        self.mol_edge_ptr = np.load(cache_dir / "mol_edge_ptr.npy")
        self.mol_edge_src = np.load(cache_dir / "mol_edge_src.npy")
        self.mol_edge_dst = np.load(cache_dir / "mol_edge_dst.npy")
        self.mol_edge_feat = np.load(cache_dir / "mol_edge_feat.npy")

        self.spec_ptr = np.load(cache_dir / "spec_ptr.npy")
        self.spec_mz = np.load(cache_dir / "spec_mz.npy")
        self.spec_it = np.load(cache_dir / "spec_it.npy")
        self.spec_prec = np.load(cache_dir / "spec_prec.npy")
        self.spec_ad = np.load(cache_dir / "spec_ad.npy")
        self.spec_pol = np.load(cache_dir / "spec_pol.npy")
        self.spec_ce = np.load(cache_dir / "spec_ce.npy")
        self.spec_cek = np.load(cache_dir / "spec_cek.npy")
        self.spec_tier = np.load(cache_dir / "spec_tier.npy")

        self.mol_spec_ptr = np.load(cache_dir / "mol_spec_ptr.npy")
        self.mol_spec_idx = np.load(cache_dir / "mol_spec_idx.npy")
        self.mol_real_ptr = np.load(cache_dir / "mol_real_ptr.npy")
        self.mol_real_idx = np.load(cache_dir / "mol_real_idx.npy")

        self.M = len(self.mol_mass)
        all_cnt = self.mol_spec_ptr[1:] - self.mol_spec_ptr[:-1]
        self.valid_mols = np.nonzero(all_cnt > 0)[0].astype(np.int32)
        tiers = self.mol_tier[self.valid_mols]
        w = np.where(tiers == 2, float(w_np), np.where(tiers == 1, float(w_real), 1.0)).astype(np.float64)
        self.sample_probs = w / w.sum()
        self.prefer_real_spec_p = float(prefer_real_spec_p)
        print(
            f"[graph_store] M={self.M} (t0={(tiers==0).sum()}, t1={(tiers==1).sum()}, t2_np={(tiers==2).sum()}), "
            f"S={len(self.spec_prec)} in {time.time()-t0:.1f}s",
            flush=True,
        )

    def _draw_spec_for_mol(self, m: int, n_peaks: int, neg_shift: bool, rng: np.random.Generator, avoid_si: int = -1):
        r0, r1 = int(self.mol_real_ptr[m]), int(self.mol_real_ptr[m + 1])
        a0, a1 = int(self.mol_spec_ptr[m]), int(self.mol_spec_ptr[m + 1])
        if r1 > r0 and rng.random() < self.prefer_real_spec_p:
            si = int(self.mol_real_idx[rng.integers(r0, r1)])
        else:
            si = int(self.mol_spec_idx[rng.integers(a0, a1)])
        if avoid_si >= 0 and si == avoid_si and (a1 - a0) > 1:
            for _ in range(4):
                cand = int(self.mol_spec_idx[rng.integers(a0, a1)])
                if cand != avoid_si:
                    si = cand
                    break
        p0, p1 = int(self.spec_ptr[si]), int(self.spec_ptr[si + 1])
        p_i = int(self.spec_pol[si])
        sp = spec_to_dreams_tensor(
            self.spec_mz[p0:p1],
            self.spec_it[p0:p1].astype(np.float32),
            float(self.spec_prec[si]),
            p_i,
            n_peaks=n_peaks,
            neg_shift=neg_shift,
            aug=True,
            rng=rng,
        )
        c_v = float(self.spec_ce[si])
        c_k = float(self.spec_cek[si])
        if c_k > 0.5 and rng.random() < 0.15:
            c_v, c_k = 0.0, 0.0
        is_e180 = 1.0 if int(self.spec_tier[si]) == 0 else 0.0
        return si, sp, int(self.spec_ad[si]), float(p_i), c_v, c_k, is_e180

    def sample_batch(self, batch_size: int, n_hard: int, n_paired: int, n_peaks: int, neg_shift: bool, rng: np.random.Generator):
        mols = rng.choice(self.valid_mols, size=batch_size, replace=False, p=self.sample_probs)

        spec = np.empty((batch_size, n_peaks + 1, 2), dtype=np.float32)
        ad = np.empty(batch_size, dtype=np.int64)
        pol = np.empty(batch_size, dtype=np.float32)
        ce = np.empty(batch_size, dtype=np.float32)
        cek = np.empty(batch_size, dtype=np.float32)
        is_e180 = np.empty(batch_size, dtype=np.float32)
        hard_mols = np.empty((batch_size, n_hard), dtype=np.int32)

        pair_bidx, pair_sp, pair_ad, pair_pol, pair_ce, pair_cek = [], [], [], [], [], []
        n_same_max = int(round(0.75 * n_hard))

        for b, m in enumerate(mols):
            mi = int(m)
            si, sp, a_i, p_f, c_v, c_k, e180 = self._draw_spec_for_mol(mi, n_peaks, neg_shift, rng)
            spec[b] = sp
            ad[b] = a_i
            pol[b] = p_f
            ce[b] = c_v
            cek[b] = c_k
            is_e180[b] = e180

            # Draw paired second spectrum for cross-CE/adduct/polarity alignment
            if len(pair_bidx) < n_paired and (int(self.mol_spec_ptr[mi + 1]) - int(self.mol_spec_ptr[mi])) >= 2:
                _, sp2, a2, p2, c2, ck2, _ = self._draw_spec_for_mol(mi, n_peaks, neg_shift, rng, avoid_si=si)
                pair_bidx.append(b)
                pair_sp.append(sp2)
                pair_ad.append(a2)
                pair_pol.append(p2)
                pair_ce.append(c2)
                pair_cek.append(ck2)

            # Sample hard same-formula / close-mass isomers
            fid = int(self.mol_form_id[mi])
            f0, f1 = int(self.form_ptr[fid]), int(self.form_ptr[fid + 1])
            chosen = []
            f_len = f1 - f0
            if f_len > 1:
                if f_len - 1 <= n_same_max:
                    for x in self.form_mols[f0:f1]:
                        xi = int(x)
                        if xi != mi:
                            chosen.append(xi)
                else:
                    picks = rng.choice(f_len, size=min(f_len, n_same_max + 2), replace=False)
                    for p in picks:
                        xi = int(self.form_mols[f0 + p])
                        if xi != mi:
                            chosen.append(xi)
                            if len(chosen) >= n_same_max:
                                break
            need = n_hard - len(chosen)
            if need > 0:
                rk = int(self.mol_mass_rank[mi])
                win = max(need * 4, 256)
                lo = max(0, rk - win)
                hi = min(self.M, rk + win + 1)
                cand_pos = rng.integers(lo, hi, size=need * 3 + 16)
                seen = set(chosen)
                seen.add(mi)
                for cp in cand_pos:
                    xi = int(self.mass_order[cp])
                    if xi not in seen:
                        seen.add(xi)
                        chosen.append(xi)
                        if len(chosen) >= n_hard:
                            break
                while len(chosen) < n_hard:
                    xi = int(rng.integers(0, self.M))
                    if xi != mi:
                        chosen.append(xi)
            hard_mols[b] = chosen[:n_hard]

        # Deduplicate molecules across positives + hard isomers for fast 5L GNN pass!
        flat_all = np.concatenate([mols, hard_mols.reshape(-1)])
        uniq_ids, inv_idx = np.unique(flat_all, return_inverse=True)
        mol_feats = unpack_mol_features(
            self.mol_fp_packed[uniq_ids],
            self.mol_maccs_packed[uniq_ids],
            self.mol_phys[uniq_ids],
        )
        gdict = collate_graphs_csr(
            uniq_ids,
            self.mol_atom_ptr,
            self.mol_atom_feat,
            self.mol_edge_ptr,
            self.mol_edge_src,
            self.mol_edge_dst,
            self.mol_edge_feat,
        )
        pos_inv = inv_idx[:batch_size]
        hard_inv = inv_idx[batch_size:].reshape(batch_size, n_hard)
        pos_fp = np.unpackbits(self.mol_fp_packed[mols], axis=-1).astype(np.float32)
        pos_elem = self.mol_phys[mols, :11].astype(np.float32)

        pair_pack = None
        if pair_bidx:
            pair_pack = (
                np.array(pair_bidx, dtype=np.int64),
                np.stack(pair_sp, axis=0),
                np.array(pair_ad, dtype=np.int64),
                np.array(pair_pol, dtype=np.float32),
                np.array(pair_ce, dtype=np.float32),
                np.array(pair_cek, dtype=np.float32),
            )

        return spec, ad, pol, ce, cek, is_e180, gdict, mol_feats, pos_inv, hard_inv, pos_fp, pos_elem, pair_pack


def _zscore_1d(vals: np.ndarray) -> np.ndarray:
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    return (vals - mu) / sd if sd > 1e-9 else np.zeros_like(vals)


@torch.no_grad()
def evaluate_r1_graph(model, r1_cache: dict, device: str, use_bf16: bool = True) -> tuple[dict, dict]:
    was_training = model.training
    model.eval()
    scale = float(model.gcfg.logit_scale)

    # 1. Encode all 716 R1 spectra once
    specs = r1_cache["spec_tensors"]
    ads = r1_cache["spec_ad"]
    pols = r1_cache["spec_pol"]
    ces = r1_cache["spec_ce"]
    ceks = r1_cache["spec_cek"]
    zs_l, pt_l, pw_l, pv_l, fp_l = [], [], [], [], []
    for i in range(0, len(specs), 128):
        sb = torch.from_numpy(specs[i : i + 128]).to(device, non_blocking=True)
        ab = torch.from_numpy(ads[i : i + 128]).to(device, non_blocking=True)
        pb = torch.from_numpy(pols[i : i + 128]).to(device, non_blocking=True)
        cb = torch.from_numpy(ces[i : i + 128]).to(device, non_blocking=True)
        kb = torch.from_numpy(ceks[i : i + 128]).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            zs, pt, pw, pv, fpl, _ = model.encode_spectra(sb, ab, pb, cb, kb)
        zs_l.append(zs.float())
        pt_l.append(pt.float())
        pw_l.append(pw.float())
        pv_l.append(pv)
        fp_l.append(torch.sigmoid(fpl.float()).cpu().numpy())
    z_specs = torch.cat(zs_l, dim=0)
    p_toks = torch.cat(pt_l, dim=0)
    p_ws = torch.cat(pw_l, dim=0)
    p_vs = torch.cat(pv_l, dim=0)
    fp_probs = np.concatenate(fp_l, axis=0)

    # 2. Score each R1 molecule's top-25 candidates (collating its ~25 graphs cleanly!)
    mid_to_sidx = {}
    for i, m in enumerate(r1_cache["spec_mids"]):
        mid_to_sidx.setdefault(m, []).append(i)

    top25 = r1_cache["top25_by_mid"]
    smi_to_idx = r1_cache["smi_to_idx"]
    keys_map = r1_cache["keys_map"]
    truth_keys = r1_cache["truth_keys"]
    slices = r1_cache["slices"]

    cand_fp_packed = r1_cache["cand_fp_packed"]
    cand_mac_packed = r1_cache["cand_maccs_packed"]
    cand_phys = r1_cache["cand_phys"]
    a_ptr = r1_cache["cand_atom_ptr"]
    a_feat = r1_cache["cand_atom_feat"]
    e_ptr = r1_cache["cand_edge_ptr"]
    e_src = r1_cache["cand_edge_src"]
    e_dst = r1_cache["cand_edge_dst"]
    e_feat = r1_cache["cand_edge_feat"]

    scores_tot, scores_glob, scores_comb = {}, {}, {}
    ranks_tot, ranks_glob, ranks_comb = {}, {}, {}

    for mid, cs in top25.items():
        sidxs = mid_to_sidx.get(mid)
        if not sidxs:
            ranks_tot[mid] = ranks_glob[mid] = ranks_comb[mid] = 0
            continue
        c_idx = [smi_to_idx.get(s, -1) for s in cs]
        valid_pos = [i for i, ci in enumerate(c_idx) if ci >= 0]

        tot_v = np.full(len(cs), -1e9, dtype=np.float64)
        glob_v = np.full(len(cs), -1e9, dtype=np.float64)
        comb_v = np.full(len(cs), -1e9, dtype=np.float64)

        if valid_pos:
            v_ci = np.array([c_idx[i] for i in valid_pos], dtype=np.int64)
            gd = graph_dict_to_device(collate_graphs_csr(v_ci, a_ptr, a_feat, e_ptr, e_src, e_dst, e_feat), device)
            mf = torch.from_numpy(unpack_mol_features(cand_fp_packed[v_ci], cand_mac_packed[v_ci], cand_phys[v_ci])).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                z_m, a_tok, a_w, a_mask = model.encode_molecules(gd, mf, edge_drop=0.0)

            s_t = torch.tensor(sidxs, dtype=torch.long, device=device)
            B_s = len(sidxs)
            g_mat = scale * torch.matmul(z_specs[s_t], z_m.T)  # (B_s, K_v)
            ms_mat = model.maxsim_pair_scores(
                p_toks[s_t],
                p_ws[s_t],
                p_vs[s_t],
                a_tok.unsqueeze(0).expand(B_s, -1, -1, -1),
                a_w.unsqueeze(0).expand(B_s, -1, -1),
                a_mask.unsqueeze(0).expand(B_s, -1, -1),
            )
            t_avg = (g_mat + ms_mat).mean(dim=0).cpu().numpy()
            g_avg = g_mat.mean(dim=0).cpu().numpy()

            fb_c = np.unpackbits(cand_fp_packed[v_ci], axis=-1).astype(np.float32)
            fp_m = fp_probs[sidxs]
            inter = fp_m @ fb_c.T
            denom = np.maximum(fp_m.sum(axis=1, keepdims=True) + fb_c.sum(axis=1, keepdims=True).T - inter, 1e-6)
            f_avg = (inter / denom).mean(axis=0)
            c_avg = _zscore_1d(t_avg) + 0.20 * _zscore_1d(f_avg)

            for ki, pos in enumerate(valid_pos):
                tot_v[pos] = float(t_avg[ki])
                glob_v[pos] = float(g_avg[ki])
                comb_v[pos] = float(c_avg[ki])

        scores_tot[mid] = {s: (float(tot_v[i]) if c_idx[i] >= 0 else None) for i, s in enumerate(cs)}
        scores_glob[mid] = {s: (float(glob_v[i]) if c_idx[i] >= 0 else None) for i, s in enumerate(cs)}
        scores_comb[mid] = {s: (float(comb_v[i]) if c_idx[i] >= 0 else None) for i, s in enumerate(cs)}

        tk = truth_keys.get(mid)
        for arr, rdict in ((tot_v, ranks_tot), (glob_v, ranks_glob), (comb_v, ranks_comb)):
            ord_i = np.argsort(-arr, kind="stable")
            rk = 0
            for rank_pos, ci_pos in enumerate(ord_i[:25], 1):
                km = keys_map.get(cs[ci_pos])
                if tk and km and km[1] == tk:
                    rk = rank_pos
                    break
            rdict[mid] = rk

    metrics = {}
    for mode_name, rdict in (("tot", ranks_tot), ("glob", ranks_glob), ("comb", ranks_comb)):
        m_out = {}
        for sk in ("all228", "clean127", "partb66", "np_clean58"):
            ids = slices[sk]
            rr = [1.0 / rdict[m] if rdict.get(m, 0) > 0 else 0.0 for m in ids]
            m_out[sk] = round(float(np.mean(rr)), 4)
        metrics[mode_name] = m_out

    if was_training:
        model.train()
    return metrics, {"tot": scores_tot, "glob": scores_glob, "comb": scores_comb}


def build_optimizer(model, lr_head: float, lr_top: float, layer_decay: float, lr_embed: float, weight_decay: float):
    groups = model.param_groups()
    param_groups = []
    for gname, named_ps in sorted(groups.items()):
        if gname == "new":
            lr = lr_head
        elif gname == "backbone_norm":
            lr = lr_top
        elif gname == "backbone_embed":
            lr = lr_embed
        elif gname.startswith("backbone_L"):
            layer_idx = int(gname.split("_L")[1])
            lr = lr_top * (layer_decay ** (6 - layer_idx))
        else:
            lr = lr_top

        decay_p, no_decay_p = [], []
        for n, p in named_ps:
            if p.ndim <= 1 or n.endswith(".bias") or "norm" in n.lower() or "scales" in n.lower() or "log_beta" in n:
                no_decay_p.append(p)
            else:
                decay_p.append(p)
        if decay_p:
            param_groups.append({"params": decay_p, "lr": lr, "weight_decay": weight_decay, "name": f"{gname}_wd"})
        if no_decay_p:
            param_groups.append({"params": no_decay_p, "lr": lr, "weight_decay": 0.0, "name": f"{gname}_nowd"})
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)


def lr_factor(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def update_ema(ema_model, model, decay: float):
    with torch.no_grad():
        for pe, pm in zip(ema_model.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--ssl-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-hard", type=int, default=32)
    ap.add_argument("--n-paired", type=int, default=32)
    ap.add_argument("--total-steps", type=int, default=24000)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--lr-top", type=float, default=5e-5)
    ap.add_argument("--layer-decay", type=float, default=0.85)
    ap.add_argument("--lr-embed", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--w-global", type=float, default=0.5)
    ap.add_argument("--w-hard", type=float, default=1.0)
    ap.add_argument("--w-fp", type=float, default=5.0)
    ap.add_argument("--w-elem", type=float, default=0.5)
    ap.add_argument("--w-align", type=float, default=0.25)
    ap.add_argument("--w-grl", type=float, default=0.10)
    ap.add_argument("--grl-max-lam", type=float, default=0.15)
    ap.add_argument("--grl-warmup", type=int, default=4000)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--scale", type=float, default=12.5)
    ap.add_argument("--w-real", type=float, default=4.0)
    ap.add_argument("--w-np", type=float, default=8.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[init] dev={dev} bf16={use_bf16} args={vars(args)}", flush=True)

    store = InMemoryGraphSpectrumStore(args.cache_dir, w_real=args.w_real, w_np=args.w_np)
    r1_cache = torch.load(args.cache_dir / "r1_graph_eval_cache.pt", map_location="cpu", weights_only=False)

    gcfg = GraphCfg(logit_scale=args.scale, use_grl=(args.w_grl > 0))
    model, ssl_rep = build_dreams_graph(str(args.ssl_ckpt), gcfg=gcfg, grad_ckpt=args.grad_ckpt, verbose=True)
    model = model.to(dev)
    print(f"[model] DreaMSGraph95M params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = build_optimizer(model, args.lr_head, args.lr_top, args.layer_decay, args.lr_embed, args.weight_decay)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    rng = np.random.default_rng(args.seed)

    best_clean = -1.0
    best_step = -1

    def run_and_log_eval(step: int):
        nonlocal best_clean, best_step
        te = time.time()
        m_raw, sc_raw = evaluate_r1_graph(model, r1_cache, dev, use_bf16=use_bf16)
        if step >= args.warmup_steps:
            m_ema, sc_ema = evaluate_r1_graph(ema_model, r1_cache, dev, use_bf16=use_bf16)
        else:
            m_ema, sc_ema = m_raw, sc_raw

        rec = {"event": "eval", "step": step, "eval_s": round(time.time() - te, 1), "raw": m_raw, "ema": m_ema}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        bp = float(model.log_beta_p2a.exp().clamp(0.5, 10.0).item())
        ba = float(model.log_beta_a2p.exp().clamp(0.5, 10.0).item())
        print(
            f"[EVAL step={step:5d}] ({rec['eval_s']}s, bp={bp:.2f}/ba={ba:.2f}) "
            f"RAW tot clean={m_raw['tot']['clean127']:.4f} partb={m_raw['tot']['partb66']:.4f} np={m_raw['tot']['np_clean58']:.4f} (glob={m_raw['glob']['clean127']:.4f}) | "
            f"EMA tot clean={m_ema['tot']['clean127']:.4f} partb={m_ema['tot']['partb66']:.4f} np={m_ema['tot']['np_clean58']:.4f} (comb={m_ema['comb']['clean127']:.4f})",
            flush=True,
        )
        cands = [
            (m_raw["tot"]["clean127"], "raw", model, sc_raw, m_raw),
            (m_ema["tot"]["clean127"], "ema", ema_model, sc_ema, m_ema),
        ]
        cands.sort(key=lambda x: x[0], reverse=True)
        top_score, top_tag, top_mod, top_sc, top_m = cands[0]
        if top_score > best_clean:
            best_clean = top_score
            best_step = step
            save_graph_ckpt(str(args.out_dir / "best_r1_clean.pt"), top_mod, step=step, extra={"tag": top_tag, "r1_metrics": top_m})
            with open(args.out_dir / "r1_scores_best.pkl", "wb") as f:
                pickle.dump({"step": step, "tag": top_tag, "metrics": top_m, "scores": top_sc}, f)
            print(f"  >>> NEW BEST OOD clean127={best_clean:.4f} ({top_tag} @ step {step}) saved!", flush=True)

    run_and_log_eval(0)

    batch_q: queue.Queue = queue.Queue(maxsize=4)
    stop_evt = threading.Event()

    def _prefetch():
        try:
            for _ in range(args.total_steps):
                if stop_evt.is_set():
                    break
                batch_q.put(store.sample_batch(args.batch_size, args.n_hard, args.n_paired, gcfg.n_peaks, gcfg.neg_shift, rng))
        except Exception as exc:
            batch_q.put(exc)

    threading.Thread(target=_prefetch, daemon=True).start()

    model.train()
    t_win = time.time()
    loss_acc = {"tot": 0.0, "glob": 0.0, "hard": 0.0, "fp": 0.0, "elem": 0.0, "aln": 0.0}
    n_acc = 0
    ls = float(args.label_smoothing)
    scale = float(args.scale)

    try:
        for step in range(1, args.total_steps + 1):
            fac = lr_factor(step - 1, args.warmup_steps, args.total_steps)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * fac

            batch = batch_q.get()
            if isinstance(batch, Exception):
                raise batch
            spec, ad, pol, ce, cek, is_e180, gdict, mol_feats, pos_inv, hard_inv, pos_fp, pos_elem, pair_pack = batch

            spec_t = torch.from_numpy(spec).to(dev, non_blocking=True)
            ad_t = torch.from_numpy(ad).to(dev, non_blocking=True)
            pol_t = torch.from_numpy(pol).to(dev, non_blocking=True)
            ce_t = torch.from_numpy(ce).to(dev, non_blocking=True)
            cek_t = torch.from_numpy(cek).to(dev, non_blocking=True)
            e180_t = torch.from_numpy(is_e180).to(dev, non_blocking=True)
            gd_t = graph_dict_to_device(gdict, dev)
            mf_t = torch.from_numpy(mol_feats).to(dev, non_blocking=True)
            pos_inv_t = torch.from_numpy(pos_inv).to(dev, non_blocking=True)
            hard_inv_t = torch.from_numpy(hard_inv).to(dev, non_blocking=True)
            pos_fp_t = torch.from_numpy(pos_fp).to(dev, non_blocking=True)
            pos_elem_t = torch.from_numpy(pos_elem).to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                z_spec, p_tok, p_w, p_valid, fp_logits, elem_pred = model.encode_spectra(spec_t, ad_t, pol_t, ce_t, cek_t)
                z_uniq, a_tok_u, a_w_u, a_mask_u = model.encode_molecules(gd_t, mf_t, edge_drop=gcfg.edge_drop)

            z_pos = z_uniq[pos_inv_t]  # (B, 512)
            # 1. Global symmetric in-batch InfoNCE
            logits_g = scale * torch.matmul(z_spec, z_pos.T)
            labels_g = torch.arange(args.batch_size, device=dev)
            loss_glob = 0.5 * (
                F.cross_entropy(logits_g, labels_g, label_smoothing=ls)
                + F.cross_entropy(logits_g.T, labels_g, label_smoothing=ls)
            )

            # 2. Hard same-formula / close-mass isomer InfoNCE with FULL Global + Bidir Peak<->Atom MaxSim!
            cand_inv = torch.cat([pos_inv_t.unsqueeze(1), hard_inv_t], dim=1)  # (B, 1+H)
            z_cand = z_uniq[cand_inv]  # (B, 1+H, 512)
            glob_h = scale * torch.bmm(z_cand, z_spec.unsqueeze(-1)).squeeze(-1)  # (B, 1+H)
            ms_h = model.maxsim_pair_scores(
                p_tok,
                p_w,
                p_valid,
                a_tok_u[cand_inv],
                a_w_u[cand_inv],
                a_mask_u[cand_inv],
            )
            logits_h = glob_h + ms_h
            loss_hard = F.cross_entropy(logits_h, torch.zeros(args.batch_size, dtype=torch.long, device=dev), label_smoothing=ls)

            # 3. Auxiliary Morgan FP + Formula + Cross-spectrum alignment + GRL
            loss_fp = F.binary_cross_entropy_with_logits(fp_logits, pos_fp_t)
            loss_elem = F.smooth_l1_loss(elem_pred, pos_elem_t)
            loss = args.w_global * loss_glob + args.w_hard * loss_hard + args.w_fp * loss_fp + args.w_elem * loss_elem

            loss_aln_val = 0.0
            if pair_pack is not None and args.w_align > 0:
                pb_idx, psp, pad, ppol, pce, pcek = pair_pack
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z_sp2, _, _, _, _, _ = model.encode_spectra(
                        torch.from_numpy(psp).to(dev, non_blocking=True),
                        torch.from_numpy(pad).to(dev, non_blocking=True),
                        torch.from_numpy(ppol).to(dev, non_blocking=True),
                        torch.from_numpy(pce).to(dev, non_blocking=True),
                        torch.from_numpy(pcek).to(dev, non_blocking=True),
                    )
                pb_t = torch.from_numpy(pb_idx).to(dev, non_blocking=True)
                loss_aln = (1.0 - (z_spec[pb_t] * z_sp2).sum(dim=-1)).mean()
                loss = loss + args.w_align * loss_aln
                loss_aln_val = float(loss_aln.item())

            if model.inst_disc is not None and args.w_grl > 0:
                grl_lam = args.grl_max_lam * min(1.0, float(step) / float(max(1, args.grl_warmup)))
                loss_grl = F.binary_cross_entropy_with_logits(model.predict_instrument_grl(z_spec, grl_lam), e180_t)
                loss = loss + args.w_grl * loss_grl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step <= args.warmup_steps:
                if step == args.warmup_steps:
                    ema_model.load_state_dict(model.state_dict())
            else:
                update_ema(ema_model, model, args.ema_decay)

            loss_acc["tot"] += float(loss.item())
            loss_acc["glob"] += float(loss_glob.item())
            loss_acc["hard"] += float(loss_hard.item())
            loss_acc["fp"] += float(loss_fp.item())
            loss_acc["elem"] += float(loss_elem.item())
            loss_acc["aln"] += loss_aln_val
            n_acc += 1

            if step == 5:
                mem_gb = torch.cuda.max_memory_allocated() / (1024**3) if dev == "cuda" else 0.0
                print(f"[step=5 sanity] loss={loss.item():.4f} max_vram={mem_gb:.2f} GB", flush=True)

            if step % args.log_every == 0:
                dt = time.time() - t_win
                sps = (n_acc * args.batch_size) / max(dt, 1e-3)
                eta_h = (args.total_steps - step) * (dt / n_acc) / 3600.0
                mem_gb = torch.cuda.max_memory_allocated() / (1024**3) if dev == "cuda" else 0.0
                rec = {
                    "event": "train",
                    "step": step,
                    "loss": round(loss_acc["tot"] / n_acc, 4),
                    "glob": round(loss_acc["glob"] / n_acc, 4),
                    "hard": round(loss_acc["hard"] / n_acc, 4),
                    "fp": round(loss_acc["fp"] / n_acc, 4),
                    "elem": round(loss_acc["elem"] / n_acc, 4),
                    "aln": round(loss_acc["aln"] / n_acc, 4),
                    "spec_per_s": round(sps, 1),
                    "vram_gb": round(mem_gb, 2),
                    "eta_h": round(eta_h, 2),
                }
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[step={step:5d}/{args.total_steps}] loss={rec['loss']:.4f} (g={rec['glob']:.3f} h={rec['hard']:.3f} fp={rec['fp']:.4f} aln={rec['aln']:.3f}) "
                    f"{rec['spec_per_s']:.0f} sp/s vram={rec['vram_gb']:.1f}G eta={rec['eta_h']:.2f}h",
                    flush=True,
                )
                loss_acc = {k: 0.0 for k in loss_acc}
                n_acc = 0
                t_win = time.time()

            if (step % args.eval_every == 0) or (step == args.total_steps):
                run_and_log_eval(step)
                if step % (args.eval_every * 2) == 0 or step == args.total_steps:
                    save_graph_ckpt(str(args.out_dir / f"step_{step}_ema.pt"), ema_model, step=step)
    finally:
        stop_evt.set()

    print(f"[TRAIN COMPLETE] best_clean127={best_clean:.4f} @ step {best_step}", flush=True)


if __name__ == "__main__":
    main()
