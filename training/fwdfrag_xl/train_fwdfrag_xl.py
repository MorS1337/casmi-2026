#!/usr/bin/env python3
"""Trainer for FwdFrag-XL-55M (22-Channel Atom-Gated Hybrid GPS Forward MS/MS Spectrum Generator).

Bitter-Lesson generative scaling across ALL ~2.5M spectra & ~274k molecules:
  - 100% generative (ZERO train-vs-pool decoy bias by construction!)
  - Multi-process DataLoader prepares exact 3-mDa coalesced target bins in parallel (zero GPU wait!)
  - Evaluates exact OOD RAW R1 MRR@25 (all228, clean127, partb66, np_clean58) for both c75 & multi
    every eval_every steps and saves fp16 best_r1_clean.pt + periodic EMA checkpoints!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

import fwdfrag_xl_kit as xl
import v6_phys_kit as kit6


class FwdFragMemStore:
    """Memory-mapped read-only store (shared across DataLoader workers via OS page cache!)."""

    def __init__(self, cache_dir: Path, w_real: float = 2.0, w_np: float = 3.5, prefer_real_p: float = 0.75):
        self.ad_vocab = json.loads((cache_dir / "ad_vocab.json").read_text())
        self.mol_atom_ptr = np.load(cache_dir / "mol_atom_ptr.npy", mmap_mode="r")
        self.mol_atom_feat = np.load(cache_dir / "mol_atom_feat.npy", mmap_mode="r")
        self.mol_edge_ptr = np.load(cache_dir / "mol_edge_ptr.npy", mmap_mode="r")
        self.mol_edge_src = np.load(cache_dir / "mol_edge_src.npy", mmap_mode="r")
        self.mol_edge_dst = np.load(cache_dir / "mol_edge_dst.npy", mmap_mode="r")
        self.mol_edge_feat = np.load(cache_dir / "mol_edge_feat.npy", mmap_mode="r")
        self.mol_frag_ptr = np.load(cache_dir / "mol_frag_ptr.npy", mmap_mode="r")
        self.mol_frag_mass = np.load(cache_dir / "mol_frag_mass.npy", mmap_mode="r")
        self.mol_frag_cost = np.load(cache_dir / "mol_frag_cost.npy", mmap_mode="r")
        self.mol_frag_depth = np.load(cache_dir / "mol_frag_depth.npy", mmap_mode="r")
        self.mol_frag_mlo = np.load(cache_dir / "mol_frag_mlo.npy", mmap_mode="r")
        self.mol_frag_mhi = np.load(cache_dir / "mol_frag_mhi.npy", mmap_mode="r")
        self.mol_n_atoms = np.load(cache_dir / "mol_n_atoms.npy", mmap_mode="r")
        self.mol_tot_mass = np.load(cache_dir / "mol_tot_mass.npy", mmap_mode="r")

        self.spec_ptr = np.load(cache_dir / "spec_ptr.npy", mmap_mode="r")
        self.spec_mz = np.load(cache_dir / "spec_mz.npy", mmap_mode="r")
        self.spec_it = np.load(cache_dir / "spec_it.npy", mmap_mode="r")
        self.spec_prec = np.load(cache_dir / "spec_prec.npy", mmap_mode="r")
        self.spec_aid = np.load(cache_dir / "spec_aid.npy", mmap_mode="r")
        self.spec_asid = np.load(cache_dir / "spec_asid.npy", mmap_mode="r")
        self.spec_pol = np.load(cache_dir / "spec_pol.npy", mmap_mode="r")
        self.spec_ce = np.load(cache_dir / "spec_ce.npy", mmap_mode="r")
        self.spec_cek = np.load(cache_dir / "spec_cek.npy", mmap_mode="r")

        self.mol_spec_ptr = np.load(cache_dir / "mol_spec_ptr.npy", mmap_mode="r")
        self.mol_spec_idx = np.load(cache_dir / "mol_spec_idx.npy", mmap_mode="r")
        self.mol_real_ptr = np.load(cache_dir / "mol_real_ptr.npy", mmap_mode="r")
        self.mol_real_idx = np.load(cache_dir / "mol_real_idx.npy", mmap_mode="r")
        self.mol_tier = np.load(cache_dir / "mol_tier.npy", mmap_mode="r")

        all_cnt = np.asarray(self.mol_spec_ptr[1:]) - np.asarray(self.mol_spec_ptr[:-1])
        self.valid_mols = np.nonzero(all_cnt > 0)[0].astype(np.int32)
        tiers = np.asarray(self.mol_tier)[self.valid_mols]
        w = np.where(tiers == 2, float(w_np), np.where(tiers == 1, float(w_real), 1.0)).astype(np.float64)
        self.cdf = np.cumsum(w / w.sum())
        self.cdf[-1] = 1.0
        self.prefer_real_p = float(prefer_real_p)


class FwdFragStreamDataset(IterableDataset):
    def __init__(self, cache_dir: Path, batch_size: int, w_real: float, w_np: float, prefer_real_p: float, seed: int):
        super().__init__()
        self.cache_dir = cache_dir
        self.batch_size = int(batch_size)
        self.w_real = float(w_real)
        self.w_np = float(w_np)
        self.prefer_real_p = float(prefer_real_p)
        self.seed = int(seed)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * (wid + 1))
        st = FwdFragMemStore(self.cache_dir, self.w_real, self.w_np, self.prefer_real_p)
        B = self.batch_size
        n_valid = len(st.valid_mols)

        while True:
            u = rng.random(B)
            mols = st.valid_mols[np.minimum(np.searchsorted(st.cdf, u), n_valid - 1)]

            graphs = []
            mr_l, ff_l, fn_l = [], [], []
            s2b_l, sir_l, tgt_l, bmz_l, u_l = [], [], [], [], []
            aids, ces, ceks, pols, precs, ch_acts = [], [], [], [], [], []

            for m in mols:
                mi = int(m)
                r0, r1 = int(st.mol_real_ptr[mi]), int(st.mol_real_ptr[mi + 1])
                a0, a1 = int(st.mol_spec_ptr[mi]), int(st.mol_spec_ptr[mi + 1])
                if r1 > r0 and rng.random() < st.prefer_real_p:
                    si = int(st.mol_real_idx[rng.integers(r0, r1)])
                else:
                    si = int(st.mol_spec_idx[rng.integers(a0, a1)])

                ap0, ap1 = int(st.mol_atom_ptr[mi]), int(st.mol_atom_ptr[mi + 1])
                ep0, ep1 = int(st.mol_edge_ptr[mi]), int(st.mol_edge_ptr[mi + 1])
                af = np.array(st.mol_atom_feat[ap0:ap1], dtype=np.uint8, copy=True)
                es = np.array(st.mol_edge_src[ep0:ep1], dtype=np.uint8, copy=True)
                ed = np.array(st.mol_edge_dst[ep0:ep1], dtype=np.uint8, copy=True)
                ef = np.array(st.mol_edge_feat[ep0:ep1], dtype=np.uint8, copy=True)
                graphs.append((af, es, ed, ef))

                fp0, fp1 = int(st.mol_frag_ptr[mi]), int(st.mol_frag_ptr[mi + 1])
                finfo = {
                    "n_atoms": int(st.mol_n_atoms[mi]),
                    "tot_mass": float(st.mol_tot_mass[mi]),
                    "mass": np.asarray(st.mol_frag_mass[fp0:fp1], dtype=np.float64),
                    "cost": np.asarray(st.mol_frag_cost[fp0:fp1], dtype=np.float32),
                    "depth": np.asarray(st.mol_frag_depth[fp0:fp1], dtype=np.uint8),
                    "mask_lo": np.asarray(st.mol_frag_mlo[fp0:fp1], dtype=np.uint64),
                    "mask_hi": np.asarray(st.mol_frag_mhi[fp0:fp1], dtype=np.uint32),
                }
                na = af.shape[0]
                mr, ff, fm, fn = xl.build_frag_tensors_xl(finfo, max_atoms=na, max_frags=256)

                ad_s = st.ad_vocab[int(st.spec_asid[si])]
                aid = int(st.spec_aid[si])
                pol_i = int(st.spec_pol[si])
                prec = float(st.spec_prec[si])
                ce_v = float(st.spec_ce[si])
                ce_k = float(st.spec_cek[si])
                if ce_k > 0.5 and rng.random() < 0.15:
                    ce_v, ce_k = 0.0, 0.0

                _, ca = xl.get_ion_channel_offsets_xl(ad_s, pol_i)
                fg, _ = xl.compute_frag_channel_gate_xl(mr, af[:, 0], ca)
                s2b, sir, bmz, U = xl.build_coalesced_bins_xl(fm, fg, ad_s, pol_i, prec, merge_da=0.003)

                sp0, sp1 = int(st.spec_ptr[si]), int(st.spec_ptr[si + 1])
                obs_mz = np.asarray(st.spec_mz[sp0:sp1], dtype=np.float64)
                obs_it = np.asarray(st.spec_it[sp0:sp1], dtype=np.float64)
                tgt, _ = xl.match_spectrum_to_coalesced_bins_xl(obs_mz, obs_it, prec, bmz, ppm_tol=15.0, obs_min_rel=0.002)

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

            # Collate batch cleanly to tensors on CPU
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
            )


@torch.no_grad()
def evaluate_r1_fwdfrag(model, r1_cache: dict, device: str, use_bf16: bool = True) -> tuple[dict, dict]:
    was_training = model.training
    model.eval()
    dummy_g = kit6.smiles_to_graph("C", max_atoms=96)

    top25 = r1_cache["top25_by_mid"]
    gcache = r1_cache["gcache"]
    fcache = r1_cache["fcache"]
    elcache = r1_cache["elcache"]
    qgroups = r1_cache["qgroups"]
    keys_map = r1_cache["keys_map"]
    truth_keys = r1_cache["truth_keys"]
    slices = r1_cache["slices"]

    scores_c75, scores_multi = {}, {}
    ranks_c75, ranks_multi = {}, {}

    for mid, cs in top25.items():
        cgroups = qgroups.get(mid)
        if not cgroups:
            ranks_c75[mid] = ranks_multi[mid] = 0
            continue
        gs, vg = [], []
        for s in cs:
            g = gcache.get(s)
            if g is None:
                gs.append(dummy_g)
                vg.append(False)
            else:
                gs.append(g)
                vg.append(True)
        if sum(vg) < 2:
            ranks_c75[mid] = ranks_multi[mid] = 0
            continue
        K = len(cs)
        gb = kit6.collate_graphs(gs, torch.device(device))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            H, av, gm, adj, ae = model.encode_graphs(gb, edge_drop=0.0)
        Ag = H.shape[1]

        mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
        for s in cs:
            fi = fcache.get(s)
            mr, ff, fm, fn = xl.build_frag_tensors_xl(fi, max_atoms=Ag, max_frags=256)
            mr_l.append(mr)
            ff_l.append(ff)
            fm_l.append(fm)
            el_l.append(elcache.get(s, np.zeros(1, dtype=np.uint8)))
            fn_l.append(fn)

        max_k = max(max(fn_l), 1)
        mret_t = torch.zeros((K, max_k, Ag), dtype=torch.float32, device=device)
        fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=device)
        fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
        for ci in range(K):
            fn = fn_l[ci]
            if fn > 0:
                mret_t[ci, :fn, :Ag] = torch.from_numpy(mr_l[ci][:, :Ag]).to(device)
                fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(device)
                fvt_t[ci, :fn] = True

        sc75_tot = np.zeros(K, dtype=np.float64)
        scml_tot = np.zeros(K, dtype=np.float64)
        nsp = 0
        for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
            _, ch_act = xl.get_ion_channel_offsets_xl(ad, pol_i)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                cond = model.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(cer), dtype=torch.float32, device=device),
                    torch.full((K,), float(cki), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(prr), dtype=torch.float32, device=device),
                )
                pred = model.predict_from_graph_tokens(
                    H, av, gm, adj, ae, mret_t, fft_t, fvt_t, cond,
                    torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1),
                )
            pred_np = pred.float().cpu().numpy()
            fg_l = [xl.compute_frag_channel_gate_xl(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
            for mz, it, prec in spl:
                for ci in range(K):
                    if fn_l[ci] == 0:
                        continue
                    c05, c75, c10, es = xl.score_forward_xl_multi_metric(
                        mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], pred_np[ci, : fn_l[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                    )
                    sc75_tot[ci] += c75
                    scml_tot[ci] += (0.45 * c75 + 0.30 * c10 + 0.25 * es)
                nsp += 1

        if nsp > 0:
            v75 = np.array([sc75_tot[i] / nsp if vg[i] else -1e9 for i in range(K)])
            vml = np.array([scml_tot[i] / nsp if vg[i] else -1e9 for i in range(K)])
            scores_c75[mid] = {s: (float(sc75_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
            scores_multi[mid] = {s: (float(scml_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
            tk = truth_keys.get(mid)
            for arr, rdict in ((v75, ranks_c75), (vml, ranks_multi)):
                ord_i = np.argsort(-arr, kind="stable")
                rk = 0
                for rank_pos, ci_pos in enumerate(ord_i[:25], 1):
                    km = keys_map.get(cs[ci_pos])
                    if tk and km and km[1] == tk:
                        rk = rank_pos
                        break
                rdict[mid] = rk
        else:
            ranks_c75[mid] = ranks_multi[mid] = 0

    metrics = {}
    for name, rdict in (("c75", ranks_c75), ("multi", ranks_multi)):
        m_out = {}
        for sk in ("all228", "clean127", "partb66", "np_clean58"):
            ids = slices[sk]
            rr = [1.0 / rdict[m] if rdict.get(m, 0) > 0 else 0.0 for m in ids]
            m_out[sk] = round(float(np.mean(rr)), 4)
        metrics[name] = m_out

    if was_training:
        model.train()
    return metrics, {"c75": scores_c75, "multi": scores_multi}


def lr_factor(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.03) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def save_xl_ckpt(path: Path, model: xl.FwdFragXL, step: int, extra: dict | None = None):
    d = {
        "cfg": dict(model.cfg),
        "step": int(step),
        "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if extra:
        d.update(extra)
    torch.save(d, str(path))


def update_ema(ema_model, model, decay: float):
    with torch.no_grad():
        for pe, pm in zip(ema_model.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--gnn-layers", type=int, default=8)
    ap.add_argument("--comp-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--ffn-mult", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--edge-drop", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--total-steps", type=int, default=80000)
    ap.add_argument("--warmup-steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--smoke-eval-steps", type=str, default="1000,2500")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--w-real", type=float, default=2.0)
    ap.add_argument("--w-np", type=float, default=3.5)
    ap.add_argument("--prefer-real-p", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=20261214)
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

    r1_cache = torch.load(args.cache_dir / "r1_fwdfrag_cache.pt", map_location="cpu", weights_only=False)
    cfg = dict(
        d_model=args.d_model,
        gnn_layers=args.gnn_layers,
        comp_layers=args.comp_layers,
        n_heads=args.n_heads,
        ffn_mult=args.ffn_mult,
        dropout=args.dropout,
    )
    model = xl.FwdFragXL(cfg).to(dev)
    print(f"[model] FwdFragXL params={sum(p.numel() for p in model.parameters())/1e6:.2f}M cfg={model.cfg}", flush=True)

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

    ds = FwdFragStreamDataset(args.cache_dir, args.batch_size, args.w_real, args.w_np, args.prefer_real_p, args.seed)
    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=2, persistent_workers=True)
    it_dl = iter(dl)

    smoke_evals = {int(x) for x in args.smoke_eval_steps.split(",") if x.strip()}
    best_clean = -1.0
    best_step = -1

    def run_eval(step: int):
        nonlocal best_clean, best_step
        te = time.time()
        m_ema, sc_ema = evaluate_r1_fwdfrag(ema_model if step >= args.warmup_steps else model, r1_cache, dev, use_bf16=use_bf16)
        tag = "ema" if step >= args.warmup_steps else "raw"
        rec = {"event": "eval", "step": step, "tag": tag, "eval_s": round(time.time() - te, 1), "metrics": m_ema}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[EVAL step={step:5d} {tag}] ({rec['eval_s']}s) "
            f"c75 clean={m_ema['c75']['clean127']:.4f} partb={m_ema['c75']['partb66']:.4f} np={m_ema['c75']['np_clean58']:.4f} all={m_ema['c75']['all228']:.4f} | "
            f"multi clean={m_ema['multi']['clean127']:.4f} partb={m_ema['multi']['partb66']:.4f} np={m_ema['multi']['np_clean58']:.4f}",
            flush=True,
        )
        cur = max(m_ema["c75"]["clean127"], m_ema["multi"]["clean127"])
        if cur > best_clean:
            best_clean = cur
            best_step = step
            save_xl_ckpt(args.out_dir / "best_r1_clean.pt", ema_model if tag == "ema" else model, step, extra={"tag": tag, "r1_metrics": m_ema})
            with open(args.out_dir / "r1_scores_best.pkl", "wb") as f:
                pickle.dump({"step": step, "tag": tag, "metrics": m_ema, "scores": sc_ema}, f)
            print(f"  >>> NEW BEST OOD clean127={best_clean:.4f} ({tag} @ step {step}) saved!", flush=True)

    model.train()
    t_win = time.time()
    acc = {"tot": 0.0, "c75": 0.0, "c10": 0.0, "ent": 0.0}
    n_acc = 0

    for step in range(1, args.total_steps + 1):
        lr_now = args.lr * lr_factor(step - 1, args.warmup_steps, args.total_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        gb, m_ret, f_feat, f_val, s2b, sir, tgt, bmz, bval, aids, ces, ceks, pols, precs, ch_act = next(it_dl)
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

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pred = model(gb_d, m_ret, f_feat, f_val, aids, ces, ceks, pols, precs, ch_act, edge_drop=args.edge_drop)
        loss, lc75, lc10, lent = xl.coalesced_spectral_loss_xl(pred, sir, s2b, tgt, bmz, bval)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step <= args.warmup_steps:
            if step == args.warmup_steps:
                ema_model.load_state_dict(model.state_dict())
        else:
            update_ema(ema_model, model, args.ema_decay)

        acc["tot"] += float(loss.item())
        acc["c75"] += float(lc75.item())
        acc["c10"] += float(lc10.item())
        acc["ent"] += float(lent.item())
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
                "loss": round(acc["tot"] / n_acc, 4),
                "c75": round(1.0 - acc["c75"] / n_acc, 4),
                "c10": round(1.0 - acc["c10"] / n_acc, 4),
                "ent": round(1.0 - acc["ent"] / n_acc, 4),
                "lr": round(lr_now, 7),
                "spec_per_s": round(sps, 1),
                "vram_gb": round(mem_gb, 2),
                "eta_h": round(eta_h, 2),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step={step:5d}/{args.total_steps}] loss={rec['loss']:.4f} (cos75={rec['c75']:.4f} cos10={rec['c10']:.4f} ent={rec['ent']:.4f}) "
                f"{rec['spec_per_s']:.0f} sp/s vram={rec['vram_gb']:.1f}G eta={rec['eta_h']:.2f}h",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            n_acc = 0
            t_win = time.time()

        if (step in smoke_evals) or (step % args.eval_every == 0) or (step == args.total_steps):
            run_eval(step)
            if step % (args.eval_every * 4) == 0 or step == args.total_steps:
                save_xl_ckpt(args.out_dir / f"step_{step}_ema.pt", ema_model, step)

    print(f"[TRAIN COMPLETE] best_clean127={best_clean:.4f} @ step {best_step}", flush=True)


if __name__ == "__main__":
    main()
