#!/usr/bin/env python3
"""Trainer for DreaMS-CrossPhys-95M: Physics-Biased Peak <-> 22-ch MAGMa Cleavage Reranker.

Runs frozen DreaMS-Graph-95M backbone ONCE per query spectrum (Q=16 per step in bf16 no_grad -> ~3ms!),
trains the ~15M DreaMSCrossPhysHead on Tier-Matched Same-Formula Hard Isomers (1 true + K=7 decoys)
directly from /workspace/fwdfrag_xl/cache/, and evaluates live OOD RAW R1 MRR@25 every eval_every steps!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

_THIS = Path(__file__).resolve().parent
for _cand in (_THIS, _THIS.parent / "fwdfrag_xl", Path("/workspace/fwdfrag_xl/code"), Path("/workspace/dreams95m/code")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import dreams_crossphys as dcp
import dreams_graph as dg
import dreams_model as dm
import fwdfrag_xl_kit as xl
import mol_featurizer as mf
import train_fwdfrag_rank as rk_tr
import train_fwdfrag_xl as base_tr
import v6_phys_kit as kit6


def load_frozen_dreams_backbone(ckpt_path: Path, dev: str) -> dg.DreaMSGraph95M:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    gcfg = dg.GraphCfg(**ck["gcfg"])
    bcfg = dm.BackboneCfg(**ck["bcfg"])
    bcfg.fourier_ckpt = False  # no_grad inference: faster without checkpointing!
    model = dg.DreaMSGraph95M(gcfg=gcfg, bcfg=bcfg)
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(dev)


@torch.no_grad()
def encode_dreams_peaks_frozen(
    dreams: dg.DreaMSGraph95M,
    spec: torch.Tensor,      # (Q, 101, 2)
    ad_dm: torch.Tensor,     # (Q,) dreams adduct index
    pol: torch.Tensor,       # (Q,) +1/-1
    ce: torch.Tensor,        # (Q,)
    ce_known: torch.Tensor,  # (Q,)
    sel_idx: torch.Tensor,   # (Q, P) indices 0..99 into h_peaks
    use_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen 95M DreaMS backbone ONCE per query and gather the exact top-P peak tokens."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        pol_ix = (pol > 0).long()
        ce_f = torch.cat([dreams.ce_emb(ce / 10.0 + 1.0) * ce_known.unsqueeze(-1), ce_known.unsqueeze(-1)], dim=-1)
        cond = dreams.ad_emb(ad_dm.clamp(0, dreams.gcfg.n_adducts - 1)) + dreams.pol_emb(pol_ix) + dreams.cond_mlp(ce_f)
        x = dreams.backbone(spec, prec_add=cond)  # (Q, 101, 1024)
    h_prec = x[:, 0]       # (Q, 1024)
    h_peaks_all = x[:, 1:] # (Q, 100, 1024)
    idx_e = sel_idx.unsqueeze(-1).expand(-1, -1, h_peaks_all.shape[-1])
    h_peaks = torch.gather(h_peaks_all, 1, idx_e)  # (Q, P, 1024)
    return h_prec, h_peaks


class CrossPhysRankDataset(IterableDataset):
    def __init__(
        self,
        cache_dir: Path,
        n_queries: int = 16,
        n_decoys: int = 7,
        max_peaks: int = 64,
        w_real: float = 2.0,
        w_np: float = 3.8,
        prefer_real_p: float = 0.78,
        seed: int = 20261217,
    ):
        super().__init__()
        self.cache_dir = cache_dir
        self.n_queries = int(n_queries)
        self.n_decoys = int(n_decoys)
        self.max_peaks = int(max_peaks)
        self.w_real = float(w_real)
        self.w_np = float(w_np)
        self.prefer_real_p = float(prefer_real_p)
        self.seed = int(seed)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 10037 * (wid + 1))
        st = rk_tr.FwdFragRankStore(self.cache_dir, self.w_real, self.w_np, self.prefer_real_p)
        Q = self.n_queries
        G = 1 + self.n_decoys
        B = Q * G
        n_elig = len(st.elig_mols)

        while True:
            q_spec_l, q_sel_l, q_mz_l, q_it_l, q_pv_l = [], [], [], [], []
            q_ad_dm_l, q_pol_l, q_ce_l, q_cek_l = [], [], [], []
            graphs = []
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            aids, ces, ceks, pols, precs, ch_acts, offs_l = [], [], [], [], [], [], []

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
                pol_i = int(st.spec_pol[si])
                ad_s = st.ad_vocab[int(st.spec_asid[si])]
                aid = int(st.spec_aid[si])
                ad_dm = mf.adduct_to_index(ad_s)
                ce_v = float(st.spec_ce[si])
                ce_k = float(st.spec_cek[si])
                if ce_k > 0.5 and rng.random() < 0.15:
                    ce_v, ce_k = 0.0, 0.0

                spec_t, sel_i, mz_r, it_r, pv = dcp.extract_dreams_tokens_and_peaks(
                    obs_mz, obs_it, prec, pol_i, max_peaks_cross=self.max_peaks, n_peaks_dreams=100,
                    neg_shift=True, aug=True, rng=rng,
                )
                if not pv.any():
                    continue

                offs, ca = xl.get_ion_channel_offsets_xl(ad_s, pol_i)
                offs_f32 = offs.astype(np.float32)

                q_spec_l.append(spec_t)
                q_sel_l.append(sel_i)
                q_mz_l.append(mz_r)
                q_it_l.append(it_r)
                q_pv_l.append(pv)
                q_ad_dm_l.append(ad_dm)
                q_pol_l.append(float(pol_i))
                q_ce_l.append(ce_v)
                q_cek_l.append(ce_k)

                cands = [mi] + st.sample_decoys(mi, self.n_decoys, rng)
                for cm in cands:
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
                    mr, ff, fm, fn = xl.build_frag_tensors_xl(finfo, max_atoms=af.shape[0], max_frags=256)
                    mr_l.append(mr)
                    ff_l.append(ff)
                    fm_l.append(fm.astype(np.float32))
                    fn_l.append(fn)
                    aids.append(aid)
                    ces.append(ce_v)
                    ceks.append(ce_k)
                    pols.append(float(pol_i))
                    precs.append(prec)
                    ch_acts.append(ca)
                    offs_l.append(offs_f32)

                q_built += 1

            gb = kit6.collate_graphs(graphs, torch.device("cpu"))
            A_max = int(gb["max_a"])
            F_max = max(max(fn_l), 1)
            m_ret = torch.zeros((B, F_max, A_max), dtype=torch.float32)
            f_feat = torch.zeros((B, F_max, 11), dtype=torch.float32)
            f_mass = torch.zeros((B, F_max), dtype=torch.float32)
            f_val = torch.zeros((B, F_max), dtype=torch.bool)
            for i in range(B):
                fn = fn_l[i]
                if fn > 0:
                    na = mr_l[i].shape[1]
                    m_ret[i, :fn, :na] = torch.from_numpy(mr_l[i])
                    f_feat[i, :fn] = torch.from_numpy(ff_l[i])
                    f_mass[i, :fn] = torch.from_numpy(fm_l[i])
                    f_val[i, :fn] = True

            yield (
                torch.from_numpy(np.stack(q_spec_l, axis=0)),
                torch.from_numpy(np.stack(q_sel_l, axis=0)),
                torch.from_numpy(np.stack(q_mz_l, axis=0)),
                torch.from_numpy(np.stack(q_it_l, axis=0)),
                torch.from_numpy(np.stack(q_pv_l, axis=0)),
                torch.tensor(q_ad_dm_l, dtype=torch.long),
                torch.tensor(q_pol_l, dtype=torch.float32),
                torch.tensor(q_ce_l, dtype=torch.float32),
                torch.tensor(q_cek_l, dtype=torch.float32),
                gb,
                m_ret,
                f_feat,
                f_mass,
                f_val,
                torch.tensor(aids, dtype=torch.long),
                torch.tensor(ces, dtype=torch.float32),
                torch.tensor(ceks, dtype=torch.float32),
                torch.tensor(pols, dtype=torch.float32),
                torch.tensor(precs, dtype=torch.float32),
                torch.from_numpy(np.stack(ch_acts, axis=0)),
                torch.from_numpy(np.stack(offs_l, axis=0)),
            )


@torch.no_grad()
def evaluate_r1_crossphys(
    dreams: dg.DreaMSGraph95M,
    head: dcp.DreaMSCrossPhysHead,
    r1_cache: dict,
    dev: str,
    max_peaks: int = 64,
    use_bf16: bool = True,
) -> tuple[dict, dict]:
    was_training = head.training
    head.eval()
    dummy_g = kit6.smiles_to_graph("C", max_atoms=96)

    top25 = r1_cache["top25_by_mid"]
    gcache = r1_cache["gcache"]
    fcache = r1_cache["fcache"]
    qgroups = r1_cache["qgroups"]
    slices = r1_cache["slices"]
    keys_map = r1_cache["keys_map"]
    truth_keys = r1_cache["truth_keys"]

    scores_out = {}
    ranks_out = {}

    for mid, cs in top25.items():
        grp = qgroups.get(mid)
        if not grp or not cs:
            ranks_out[mid] = 0
            continue
        K = len(cs)
        gs, vg = [], []
        mr_l, ff_l, fm_l, fn_l = [], [], [], []
        for s in cs:
            g = gcache.get(s)
            fi = fcache.get(s)
            if g is not None and fi is not None:
                gs.append(g)
                vg.append(True)
                mr, ff, fm, fn = xl.build_frag_tensors_xl(fi, max_atoms=g[0].shape[0], max_frags=256)
                mr_l.append(mr)
                ff_l.append(ff)
                fm_l.append(fm.astype(np.float32))
                fn_l.append(fn)
            else:
                gs.append(dummy_g)
                vg.append(False)
                mr_l.append(np.zeros((1, 1), dtype=np.float32))
                ff_l.append(np.zeros((1, 11), dtype=np.float32))
                fm_l.append(np.zeros((1,), dtype=np.float32))
                fn_l.append(0)

        if not any(vg):
            ranks_out[mid] = 0
            continue

        gb = kit6.collate_graphs(gs, torch.device(dev))
        A_max = int(gb["max_a"])
        F_max = max(max(fn_l), 1)
        m_ret = torch.zeros((K, F_max, A_max), dtype=torch.float32, device=dev)
        f_feat = torch.zeros((K, F_max, 11), dtype=torch.float32, device=dev)
        f_mass = torch.zeros((K, F_max), dtype=torch.float32, device=dev)
        f_val = torch.zeros((K, F_max), dtype=torch.bool, device=dev)
        for ci in range(K):
            fn = fn_l[ci]
            if fn > 0:
                na = mr_l[ci].shape[1]
                m_ret[ci, :fn, :na] = torch.from_numpy(mr_l[ci]).to(dev)
                f_feat[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                f_mass[ci, :fn] = torch.from_numpy(fm_l[ci]).to(dev)
                f_val[ci, :fn] = True

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            H, a_val, g_mol, adj, atom_elem = head.encode_graphs(gb, edge_drop=0.0)

        # Collect all spectra for this molecule and batch frozen DreaMS encoding in 1 shot!
        sp_meta = []
        spec_ts, sel_is, mzs_r, its_r, pvs = [], [], [], [], []
        ad_dms, pols_q, ces_q, ceks_q = [], [], [], []
        for (ad_s, aid, ce_r, cek, pol_i, _prec_r), spl in grp.items():
            ad_dm = mf.adduct_to_index(ad_s)
            offs, ca = xl.get_ion_channel_offsets_xl(ad_s, pol_i)
            for mz, it, prec in spl:
                st_arr, si_arr, mr_arr, ir_arr, pv_arr = dcp.extract_dreams_tokens_and_peaks(
                    mz, it, prec, pol_i, max_peaks_cross=max_peaks, n_peaks_dreams=100, neg_shift=True, aug=False,
                )
                if not pv_arr.any():
                    continue
                spec_ts.append(st_arr)
                sel_is.append(si_arr)
                mzs_r.append(mr_arr)
                its_r.append(ir_arr)
                pvs.append(pv_arr)
                ad_dms.append(ad_dm)
                pols_q.append(float(pol_i))
                ces_q.append(float(ce_r))
                ceks_q.append(float(cek))
                sp_meta.append((aid, float(ce_r), float(cek), float(pol_i), float(prec), ca, offs.astype(np.float32)))

        if not sp_meta:
            ranks_out[mid] = 0
            continue

        h_prec_all, h_peaks_all = encode_dreams_peaks_frozen(
            dreams,
            torch.from_numpy(np.stack(spec_ts, axis=0)).to(dev),
            torch.tensor(ad_dms, dtype=torch.long, device=dev),
            torch.tensor(pols_q, dtype=torch.float32, device=dev),
            torch.tensor(ces_q, dtype=torch.float32, device=dev),
            torch.tensor(ceks_q, dtype=torch.float32, device=dev),
            torch.from_numpy(np.stack(sel_is, axis=0)).to(dev),
            use_bf16=use_bf16,
        )

        sc_tot = np.zeros(K, dtype=np.float64)
        for si_k, (aid, ce_r, cek, pol_f, prec, ca, offs_f) in enumerate(sp_meta):
            hp_e = h_prec_all[si_k : si_k + 1].expand(K, -1)
            hpk_e = h_peaks_all[si_k : si_k + 1].expand(K, -1, -1)
            mz_e = torch.from_numpy(mzs_r[si_k]).to(dev).unsqueeze(0).expand(K, -1)
            it_e = torch.from_numpy(its_r[si_k]).to(dev).unsqueeze(0).expand(K, -1)
            pv_e = torch.from_numpy(pvs[si_k]).to(dev).unsqueeze(0).expand(K, -1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                sc = head.score_from_cached_graph_and_dreams(
                    hp_e, hpk_e, mz_e, it_e, pv_e,
                    H, a_val, g_mol, adj, atom_elem,
                    m_ret, f_feat, f_mass, f_val,
                    torch.full((K,), aid, dtype=torch.long, device=dev),
                    torch.full((K,), ce_r, dtype=torch.float32, device=dev),
                    torch.full((K,), cek, dtype=torch.float32, device=dev),
                    torch.full((K,), pol_f, dtype=torch.float32, device=dev),
                    torch.full((K,), prec, dtype=torch.float32, device=dev),
                    torch.from_numpy(ca).to(dev).unsqueeze(0).expand(K, -1),
                    torch.from_numpy(offs_f).to(dev).unsqueeze(0).expand(K, -1),
                )
            sc_tot += sc.float().cpu().numpy()

        nsp = len(sp_meta)
        vals = np.array([sc_tot[i] / nsp if vg[i] else -1e9 for i in range(K)])
        scores_out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
        tk = truth_keys.get(mid)
        ord_i = np.argsort(-vals, kind="stable")
        rk = 0
        for rank_pos, ci_pos in enumerate(ord_i[:25], 1):
            km = keys_map.get(cs[ci_pos])
            if tk and km and km[1] == tk:
                rk = rank_pos
                break
        ranks_out[mid] = rk

    metrics = {}
    for sk in ("all228", "clean127", "partb66", "np_clean58"):
        ids = slices[sk]
        rr = [1.0 / ranks_out[m] if ranks_out.get(m, 0) > 0 else 0.0 for m in ids]
        metrics[sk] = round(float(np.mean(rr)), 4)

    if was_training:
        head.train()
    return metrics, scores_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dreams-ckpt", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--gnn-layers", type=int, default=5)
    ap.add_argument("--frag-layers", type=int, default=2)
    ap.add_argument("--xattn-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--edge-drop", type=float, default=0.05)
    ap.add_argument("--n-queries", type=int, default=16)
    ap.add_argument("--n-decoys", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--total-steps", type=int, default=40000)
    ap.add_argument("--warmup-steps", type=int, default=1200)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--smoke-eval-steps", type=str, default="500,1200")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--w-real", type=float, default=2.0)
    ap.add_argument("--w-np", type=float, default=3.8)
    ap.add_argument("--prefer-real-p", type=float, default=0.78)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"

    dreams = load_frozen_dreams_backbone(args.dreams_ckpt, dev)
    print(f"[init] frozen DreaMS-Graph loaded from {args.dreams_ckpt} (dev={dev}, bf16={use_bf16})", flush=True)

    cfg = dict(
        d_model=args.d_model,
        gnn_layers=args.gnn_layers,
        frag_layers=args.frag_layers,
        xattn_layers=args.xattn_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
    )
    head = dcp.DreaMSCrossPhysHead(cfg).to(dev)
    print(f"[model] DreaMSCrossPhysHead trainable params={sum(p.numel() for p in head.parameters())/1e6:.2f}M cfg={head.cfg}", flush=True)

    ema_head = copy.deepcopy(head).eval()
    for p in ema_head.parameters():
        p.requires_grad_(False)

    decay_p, no_decay_p = [], []
    for n, p in head.named_parameters():
        if p.ndim <= 1 or n.endswith(".bias") or "norm" in n.lower():
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    r1_cache = torch.load(str(args.cache_dir / "r1_fwdfrag_cache.pt"), map_location="cpu", weights_only=False)
    Q = args.n_queries
    G = 1 + args.n_decoys
    ds = CrossPhysRankDataset(args.cache_dir, Q, args.n_decoys, args.max_peaks, args.w_real, args.w_np, args.prefer_real_p, args.seed)
    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=2, persistent_workers=True)
    it_dl = iter(dl)
    smoke_evals = {int(x) for x in args.smoke_eval_steps.split(",") if x.strip()}

    best_clean = -1.0
    best_step = -1

    def run_eval(step: int):
        nonlocal best_clean, best_step
        te = time.time()
        use_ema = step >= args.warmup_steps
        m_eval, sc_eval = evaluate_r1_crossphys(dreams, ema_head if use_ema else head, r1_cache, dev, max_peaks=args.max_peaks, use_bf16=use_bf16)
        tag = "ema" if use_ema else "raw"
        rec = {"event": "eval", "step": step, "tag": tag, "eval_s": round(time.time() - te, 1), "metrics": m_eval}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[EVAL step={step:5d} {tag}] ({rec['eval_s']}s) "
            f"clean={m_eval['clean127']:.4f} partb={m_eval['partb66']:.4f} np={m_eval['np_clean58']:.4f} all={m_eval['all228']:.4f}",
            flush=True,
        )
        cur = m_eval["clean127"]
        if cur > best_clean:
            best_clean = cur
            best_step = step
            d = {
                "arch": "DreaMSCrossPhysHead",
                "cfg": dict(head.cfg),
                "step": int(step),
                "tag": tag,
                "r1_metrics": m_eval,
                "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in (ema_head if use_ema else head).state_dict().items()},
            }
            torch.save(d, str(args.out_dir / "best_r1_clean.pt"))
            with open(args.out_dir / "r1_scores_best.pkl", "wb") as f:
                pickle.dump({"step": step, "tag": tag, "metrics": m_eval, "scores": sc_eval}, f)
            print(f"  >>> NEW BEST OOD clean127={best_clean:.4f} ({tag} @ step {step}) saved!", flush=True)

    head.train()
    t_win = time.time()
    acc_loss, acc_top1, n_acc = 0.0, 0.0, 0

    for step in range(1, args.total_steps + 1):
        lr_now = args.lr * base_tr.lr_factor(step - 1, args.warmup_steps, args.total_steps, min_ratio=0.03)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        (
            q_spec, q_sel, q_mz, q_it, q_pv, q_ad_dm, q_pol, q_ce, q_cek,
            gb, m_ret, f_feat, f_mass, f_val, aids, ces, ceks, pols, precs, ch_act, ion_offs,
        ) = next(it_dl)

        # 1. Run frozen 95M DreaMS backbone ONCE on Q query spectra!
        h_prec_q, h_peaks_q = encode_dreams_peaks_frozen(
            dreams,
            q_spec.to(dev, non_blocking=True),
            q_ad_dm.to(dev, non_blocking=True),
            q_pol.to(dev, non_blocking=True),
            q_ce.to(dev, non_blocking=True),
            q_cek.to(dev, non_blocking=True),
            q_sel.to(dev, non_blocking=True),
            use_bf16=use_bf16,
        )
        # Repeat Q -> Q*G cleanly
        h_prec = h_prec_q.repeat_interleave(G, dim=0)
        h_peaks = h_peaks_q.repeat_interleave(G, dim=0)
        mz_p = q_mz.to(dev, non_blocking=True).repeat_interleave(G, dim=0)
        it_p = q_it.to(dev, non_blocking=True).repeat_interleave(G, dim=0)
        p_val = q_pv.to(dev, non_blocking=True).repeat_interleave(G, dim=0)

        gb_d = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in gb.items()}
        m_ret = m_ret.to(dev, non_blocking=True)
        f_feat = f_feat.to(dev, non_blocking=True)
        f_mass = f_mass.to(dev, non_blocking=True)
        f_val = f_val.to(dev, non_blocking=True)
        aids = aids.to(dev, non_blocking=True)
        ces = ces.to(dev, non_blocking=True)
        ceks = ceks.to(dev, non_blocking=True)
        pols = pols.to(dev, non_blocking=True)
        precs = precs.to(dev, non_blocking=True)
        ch_act = ch_act.to(dev, non_blocking=True)
        ion_offs = ion_offs.to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            raw_s = head(
                h_prec, h_peaks, mz_p, it_p, p_val,
                gb_d, m_ret, f_feat, f_mass, f_val,
                aids, ces, ceks, pols, precs, ch_act, ion_offs,
                edge_drop=args.edge_drop,
            )
        # Clamped temperature prevents logit runaway (Run 1 lesson!)
        temp = head.log_temp.clamp(math.log(0.5), math.log(5.0)).exp()
        logits = (raw_s.view(Q, G) * temp)
        loss = F.cross_entropy(logits, torch.zeros(Q, dtype=torch.long, device=dev))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

        eff_ema = min(args.ema_decay, float(1 + step) / float(10 + step))
        base_tr.update_ema(ema_head, head, eff_ema)

        with torch.no_grad():
            top1 = (logits.argmax(dim=-1) == 0).float().mean().item()
        acc_loss += float(loss.item())
        acc_top1 += top1
        n_acc += 1

        if step == 5:
            vram = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
            print(f"[step=5 sanity] loss={loss.item():.4f} top1={top1:.3f} temp={temp.item():.2f} max_vram={vram:.2f} GB", flush=True)

        if step % args.log_every == 0:
            dt = time.time() - t_win
            qps = (n_acc * Q) / max(dt, 1e-6)
            eta_h = ((args.total_steps - step) * Q) / max(qps, 1e-6) / 3600.0
            vram = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0
            print(
                f"[step={step:5d}/{args.total_steps}] loss={acc_loss/n_acc:.4f} top1={acc_top1/n_acc:.3f} "
                f"temp={temp.item():.2f} {qps:.1f} grp/s vram={vram:.1f}G eta={eta_h:.2f}h",
                flush=True,
            )
            acc_loss = acc_top1 = 0.0
            n_acc = 0
            t_win = time.time()

        if step in smoke_evals or step % args.eval_every == 0:
            run_eval(step)

    d_fin = {
        "arch": "DreaMSCrossPhysHead",
        "cfg": dict(head.cfg),
        "step": int(args.total_steps),
        "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema_head.state_dict().items()},
    }
    torch.save(d_fin, str(args.out_dir / f"step_{args.total_steps}_ema.pt"))
    print(f"[CROSSPHYS COMPLETE] best_clean127={best_clean:.4f} @ step {best_step}", flush=True)


if __name__ == "__main__":
    main()
