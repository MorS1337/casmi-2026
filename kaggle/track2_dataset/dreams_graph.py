#!/usr/bin/env python3
"""DreaMS-Graph-95M: Pretrained 95M DreaMS Peak Transformer <-> 5L Bond-Aware 2D GNN Bidirectional MaxSim.

Combines:
  1. DreaMSBackbone (95.55M params, ssl_model.ckpt, 0.1 mDa float32 Fourier + Graphormer m/z bias)
     with zero-init adduct/polarity/CE conditioning + multi-task Morgan FP & stoichiometry heads + GRL.
  2. 5-layer Bond-Aware 2D GNN (GINEBlock, 256-d, 5-hop receptive field across fused NP rings)
     fused with compact Morgan r=2 + MACCS + 21 phys/elem global features.
  3. Calibrated Global Cosine (fixed scale=12.5) + Bidirectional Peak<->Atom MaxSim
     (DreaMS peak tokens 128-d <-> 2D GNN atom tokens 128-d) for positional isomer separation.

100% self-contained (zero external deps beyond PyTorch + RDKit + dreams_model.py).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dreams_model import BackboneCfg, DreaMSBackbone, SinEmb, load_ssl_state

MAX_GRAPH_ATOMS = 96
ELEM_MAP = {
    6: 1, 7: 2, 8: 3, 16: 4, 9: 5, 15: 6, 17: 7, 35: 8, 53: 9,
    5: 10, 14: 11, 34: 12, 11: 13, 19: 13, 12: 13, 20: 13,
}
ATOM_CAT_DIMS = [15, 7, 5, 6, 5, 64, 7, 5]
EDGE_CAT_DIM = 16


def smiles_to_graph_arrays(smiles: str, max_atoms: int = MAX_GRAPH_ATOMS):
    """RDKit SMILES -> (af[V,8] u8, src[E] u8, dst[E] u8, ef[E] u8) or None."""
    from rdkit import Chem

    m = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    n_atoms = m.GetNumAtoms()
    if n_atoms <= 0:
        return None
    v = min(n_atoms, max_atoms)
    ri = m.GetRingInfo()
    ring_bits = np.zeros(v, dtype=np.uint8)
    for r in ri.AtomRings():
        sz = len(r)
        bit = 4 if sz <= 4 else (8 if sz == 5 else (16 if sz == 6 else 32))
        for idx in r:
            if idx < v:
                ring_bits[idx] |= bit

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 1,
        Chem.rdchem.HybridizationType.SP2: 2,
        Chem.rdchem.HybridizationType.SP3: 3,
        Chem.rdchem.HybridizationType.SP3D: 4,
        Chem.rdchem.HybridizationType.SP3D2: 5,
    }
    bond_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }

    af = np.zeros((v, 8), dtype=np.uint8)
    for i in range(v):
        at = m.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        af[i, 0] = ELEM_MAP.get(z, 14 if z > 0 else 0)
        af[i, 1] = min(int(at.GetTotalDegree()), 6)
        af[i, 2] = int(max(0, min(4, at.GetFormalCharge() + 2)))
        af[i, 3] = hyb_map.get(at.GetHybridization(), 0)
        af[i, 4] = min(int(at.GetTotalNumHs(includeNeighbors=True)), 4)
        rb = int(ring_bits[i])
        if at.GetIsAromatic():
            rb |= 1
        if at.IsInRing():
            rb |= 2
        af[i, 5] = rb
        af[i, 6] = min(int(at.GetTotalValence()), 6)
        n_het = 0
        for nb in at.GetNeighbors():
            if nb.GetAtomicNum() not in (1, 6):
                n_het += 1
        af[i, 7] = min(n_het, 4)

    srcs, dsts, efs = [], [], []
    for bd in m.GetBonds():
        u, w = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if u >= v or w >= v:
            continue
        ef = bond_map.get(bd.GetBondType(), 0)
        if bd.GetIsConjugated():
            ef |= 4
        if bd.IsInRing():
            ef |= 8
        srcs.extend((u, w))
        dsts.extend((w, u))
        efs.extend((ef, ef))

    if srcs:
        return (
            af,
            np.asarray(srcs, dtype=np.uint8),
            np.asarray(dsts, dtype=np.uint8),
            np.asarray(efs, dtype=np.uint8),
        )
    return (af, np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8))


def collate_graphs_csr(
    mol_ids: np.ndarray,
    atom_ptr: np.ndarray,
    atom_feat: np.ndarray,
    edge_ptr: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_feat: np.ndarray,
) -> dict[str, np.ndarray | int]:
    """Ultra-fast collation of unique mol_ids from flat CSR graph arrays -> numpy dict ready for GPU."""
    M = len(mol_ids)
    a0s = atom_ptr[mol_ids]
    a1s = atom_ptr[mol_ids + 1]
    acnts = (a1s - a0s).astype(np.int64)
    max_a = int(acnts.max()) if M > 0 else 1
    tot_a = int(acnts.sum())

    e0s = edge_ptr[mol_ids]
    e1s = edge_ptr[mol_ids + 1]
    ecnts = (e1s - e0s).astype(np.int64)
    tot_e = int(ecnts.sum())

    af_out = np.empty((max(tot_a, 1), 8), dtype=np.int64)
    mol_idx = np.empty(max(tot_a, 1), dtype=np.int64)
    local_pos = np.empty(max(tot_a, 1), dtype=np.int64)

    es_out = np.empty(tot_e, dtype=np.int64)
    ed_out = np.empty(tot_e, dtype=np.int64)
    ef_out = np.empty(tot_e, dtype=np.int64)

    a_off = 0
    e_off = 0
    for mi in range(M):
        a0, a1 = int(a0s[mi]), int(a1s[mi])
        na = a1 - a0
        if na > 0:
            af_out[a_off : a_off + na] = atom_feat[a0:a1]
            mol_idx[a_off : a_off + na] = mi
            local_pos[a_off : a_off + na] = np.arange(na, dtype=np.int64)
        e0, e1 = int(e0s[mi]), int(e1s[mi])
        ne = e1 - e0
        if ne > 0:
            es_out[e_off : e_off + ne] = edge_src[e0:e1].astype(np.int64) + a_off
            ed_out[e_off : e_off + ne] = edge_dst[e0:e1].astype(np.int64) + a_off
            ef_out[e_off : e_off + ne] = edge_feat[e0:e1]
            e_off += ne
        a_off += na

    if tot_a == 0:
        af_out[0] = 0
        mol_idx[0] = 0
        local_pos[0] = 0
        max_a = 1

    return {
        "M": M,
        "max_a": max_a,
        "atom_feat": af_out,
        "edge_src": es_out,
        "edge_dst": ed_out,
        "edge_feat": ef_out,
        "mol_idx": mol_idx,
        "local_pos": local_pos,
    }


def graph_dict_to_device(gd: dict, device: str) -> dict:
    return {
        "M": gd["M"],
        "max_a": gd["max_a"],
        "atom_feat": torch.from_numpy(gd["atom_feat"]).to(device, non_blocking=True),
        "edge_src": torch.from_numpy(gd["edge_src"]).to(device, non_blocking=True),
        "edge_dst": torch.from_numpy(gd["edge_dst"]).to(device, non_blocking=True),
        "edge_feat": torch.from_numpy(gd["edge_feat"]).to(device, non_blocking=True),
        "mol_idx": torch.from_numpy(gd["mol_idx"]).to(device, non_blocking=True),
        "local_pos": torch.from_numpy(gd["local_pos"]).to(device, non_blocking=True),
    }


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lam * grad_output, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lam)


class GINEBlock(nn.Module):
    def __init__(self, d: int = 256, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.msg_lin = nn.Linear(d * 2, d)
        self.upd_mlp = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e_emb: torch.Tensor, edge_drop: float = 0.0):
        x = self.norm1(h)
        agg = torch.zeros_like(x)
        if src.numel() > 0:
            if self.training and edge_drop > 0.0:
                keep = torch.rand(src.shape[0], device=src.device) >= edge_drop
                src_u, dst_u, e_u = src[keep], dst[keep], e_emb[keep]
            else:
                src_u, dst_u, e_u = src, dst, e_emb
            if src_u.numel() > 0:
                m = F.gelu(self.msg_lin(torch.cat([x[src_u], e_u], dim=-1)))
                agg.index_add_(0, dst_u, m.to(agg.dtype))
        h = h + self.drop(self.upd_mlp(torch.cat([x, agg], dim=-1)))
        h = h + self.drop(self.ffn(self.norm2(h)))
        return h


@dataclass
class GraphCfg:
    mol_in_dim: int = 2236
    emb_dim: int = 512
    tok_dim: int = 128
    g_dim: int = 256
    g_layers: int = 5
    fp_bits: int = 2048
    elem_dim: int = 11
    n_adducts: int = 64
    n_peaks: int = 100
    neg_shift: bool = True
    dropout: float = 0.20
    g_dropout: float = 0.15
    edge_drop: float = 0.08
    logit_scale: float = 12.5
    use_grl: bool = True


class DreaMSGraph95M(nn.Module):
    def __init__(self, gcfg: GraphCfg | None = None, bcfg: BackboneCfg | None = None):
        super().__init__()
        self.gcfg = gcfg = gcfg or GraphCfg()
        bcfg = bcfg or BackboneCfg(ssl_heads=False, fourier_ckpt=True, attn_fp32=True)
        bcfg.ssl_heads = False
        self.backbone = DreaMSBackbone(bcfg)
        d = self.backbone.d_model  # 1024

        # Zero-init conditioning on precursor token
        self.ad_emb = nn.Embedding(gcfg.n_adducts, d)
        self.pol_emb = nn.Embedding(2, d)
        self.ce_emb = SinEmb(32)
        self.cond_mlp = nn.Sequential(nn.Linear(33, 256), nn.GELU(), nn.Linear(256, d))
        nn.init.zeros_(self.ad_emb.weight)
        nn.init.zeros_(self.pol_emb.weight)
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

        # Spectrum global + peak token heads
        self.peak_attn = nn.Linear(d, 1)
        pool_dim = 3 * d
        self.spec_proj = nn.Sequential(
            nn.Linear(pool_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(gcfg.dropout),
            nn.Linear(1024, gcfg.emb_dim),
        )
        self.peak_tok_proj = nn.Linear(d, gcfg.tok_dim)
        self.peak_tok_weight = nn.Linear(d, 1)
        self.fp_head = nn.Sequential(
            nn.Linear(pool_dim, 1536),
            nn.LayerNorm(1536),
            nn.GELU(),
            nn.Dropout(gcfg.dropout),
            nn.Linear(1536, gcfg.fp_bits),
        )
        self.elem_head = nn.Sequential(nn.Linear(pool_dim, 256), nn.GELU(), nn.Linear(256, gcfg.elem_dim))

        # 5L Bond-Aware 2D GNN + compact FP/MACCS/Phys global branch
        gd = gcfg.g_dim
        self.atom_embs = nn.ModuleList([nn.Embedding(dim, gd) for dim in ATOM_CAT_DIMS])
        self.atom_in_norm = nn.LayerNorm(gd)
        self.edge_emb = nn.Embedding(EDGE_CAT_DIM, gd)
        self.gnn_blocks = nn.ModuleList([GINEBlock(gd, dropout=gcfg.g_dropout) for _ in range(gcfg.g_layers)])
        self.g_norm = nn.LayerNorm(gd)
        self.g_attn_pool = nn.Linear(gd, 1)
        self.fp_mol_proj = nn.Sequential(
            nn.Linear(gcfg.mol_in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(gcfg.dropout),
            nn.Linear(512, gd),
        )
        self.mol_glob_proj = nn.Sequential(
            nn.Linear(gd * 3, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(gcfg.dropout),
            nn.Linear(768, gcfg.emb_dim),
        )
        self.atom_tok_proj = nn.Linear(gd, gcfg.tok_dim)
        self.atom_tok_weight = nn.Linear(gd, 1)

        # Calibrated MaxSim weights (clamped to prevent runaway!)
        self.log_beta_p2a = nn.Parameter(torch.tensor(math.log(3.5), dtype=torch.float32))
        self.log_beta_a2p = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))

        if gcfg.use_grl:
            self.inst_disc = nn.Sequential(
                nn.Linear(gcfg.emb_dim, 128),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1),
            )
        else:
            self.inst_disc = None

    def param_groups(self) -> dict[str, list[tuple[str, nn.Parameter]]]:
        groups: dict[str, list[tuple[str, nn.Parameter]]] = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("backbone.transformer_encoder."):
                parts = n.split(".")
                if parts[2] in ("atts", "ffs"):
                    g = f"backbone_L{int(parts[3])}"
                else:
                    j = int(parts[3])
                    L = self.backbone.cfg.n_layers
                    g = "backbone_norm" if j == 2 * L else f"backbone_L{j // 2}"
            elif n.startswith("backbone."):
                g = "backbone_embed"
            else:
                g = "new"
            groups.setdefault(g, []).append((n, p))
        return groups

    def encode_spectra(self, spec: torch.Tensor, adduct: torch.Tensor, pol: torch.Tensor, ce: torch.Tensor, ce_known: torch.Tensor):
        pol_ix = (pol > 0).long()
        ce_f = torch.cat([self.ce_emb(ce / 10.0 + 1.0) * ce_known.unsqueeze(-1), ce_known.unsqueeze(-1)], dim=-1)
        cond = self.ad_emb(adduct.clamp(0, self.gcfg.n_adducts - 1)) + self.pol_emb(pol_ix) + self.cond_mlp(ce_f)

        x = self.backbone(spec, prec_add=cond)
        h_prec = x[:, 0]
        h_peaks = x[:, 1:]
        real = spec[:, 1:, 0] > 0.0
        has_any = real.any(dim=1, keepdim=True).to(x.dtype)

        m = real.unsqueeze(-1).to(x.dtype)
        h_mean = (h_peaks * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        attn_l = self.peak_attn(h_peaks).squeeze(-1).float().masked_fill(~real, -1e4)
        attn_w = torch.softmax(attn_l, dim=-1).to(x.dtype) * has_any
        h_attn = torch.bmm(attn_w.unsqueeze(1), h_peaks).squeeze(1)

        emb = torch.cat([h_prec, h_mean, h_attn], dim=-1)
        z_spec = F.normalize(self.spec_proj(emb).float(), dim=-1)
        p_tok = F.normalize(self.peak_tok_proj(h_peaks).float(), dim=-1)
        p_w = torch.softmax(self.peak_tok_weight(h_peaks).squeeze(-1).float().masked_fill(~real, -1e4), dim=-1) * has_any.float()
        fp_logits = self.fp_head(emb).float()
        elem_pred = self.elem_head(emb).float()
        return z_spec, p_tok, p_w, real, fp_logits, elem_pred

    def encode_molecules(self, gbatch: dict, mol_feat: torch.Tensor, edge_drop: float = 0.0):
        af = gbatch["atom_feat"]
        h = self.atom_embs[0](af[:, 0])
        for ci in range(1, len(ATOM_CAT_DIMS)):
            h = h + self.atom_embs[ci](af[:, ci])
        h = self.atom_in_norm(h)
        e_emb = self.edge_emb(gbatch["edge_feat"]) if gbatch["edge_feat"].numel() > 0 else h.new_zeros((0, h.shape[-1]))
        src, dst = gbatch["edge_src"], gbatch["edge_dst"]
        for blk in self.gnn_blocks:
            h = blk(h, src, dst, e_emb, edge_drop=edge_drop)
        h = self.g_norm(h)

        M, max_a = gbatch["M"], gbatch["max_a"]
        mol_idx, local_pos = gbatch["mol_idx"], gbatch["local_pos"]
        h_pad = h.new_zeros((M, max_a, h.shape[-1]))
        h_pad[mol_idx, local_pos] = h
        a_mask = torch.zeros((M, max_a), dtype=torch.bool, device=h.device)
        a_mask[mol_idx, local_pos] = True
        a_pad = ~a_mask

        g_logits = self.g_attn_pool(h_pad).squeeze(-1).float().masked_fill(a_pad, -1e4)
        g_w = torch.softmax(g_logits, dim=-1).to(h.dtype)
        h_attn = torch.bmm(g_w.unsqueeze(1), h_pad).squeeze(1)
        denom = a_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0).to(h.dtype)
        h_mean = (h_pad * a_mask.unsqueeze(-1).to(h.dtype)).sum(dim=1) / denom
        h_fp = self.fp_mol_proj(mol_feat)

        z_mol = F.normalize(self.mol_glob_proj(torch.cat([h_attn, h_mean, h_fp], dim=-1)).float(), dim=-1)
        a_tok = F.normalize(self.atom_tok_proj(h_pad).float(), dim=-1)
        a_w = torch.softmax(self.atom_tok_weight(h_pad).squeeze(-1).float().masked_fill(a_pad, -1e4), dim=-1)
        return z_mol, a_tok, a_w, a_mask

    def maxsim_pair_scores(self, p_tok, p_w, p_valid, cand_a_tok, cand_a_w, cand_a_mask):
        # p_tok: (B, P, d), cand_a_tok: (B, K, A, d)
        sim = torch.einsum("bpd,bkad->bkpa", p_tok.float(), cand_a_tok.float())
        sim_p2a = sim.masked_fill(~cand_a_mask.unsqueeze(2), -2.0)
        max_p2a = sim_p2a.max(dim=-1).values
        s_p2a = (max_p2a * p_w.float().unsqueeze(1)).sum(dim=-1)

        sim_a2p = sim.masked_fill(~p_valid.unsqueeze(1).unsqueeze(-1), -2.0)
        max_a2p = sim_a2p.max(dim=2).values
        s_a2p = (max_a2p * cand_a_w.float()).sum(dim=-1)

        bp = self.log_beta_p2a.exp().clamp(0.5, 15.0)
        ba = self.log_beta_a2p.exp().clamp(0.5, 15.0)
        return bp * s_p2a + ba * s_a2p

    def predict_instrument_grl(self, z_spec: torch.Tensor, grl_lambda: float) -> torch.Tensor:
        return self.inst_disc(grad_reverse(z_spec, grl_lambda)).squeeze(-1)


def build_dreams_graph(ssl_ckpt: str | None, gcfg: GraphCfg | None = None, grad_ckpt: bool = False, verbose: bool = True):
    bcfg = BackboneCfg(ssl_heads=False, fourier_ckpt=True, attn_fp32=True)
    model = DreaMSGraph95M(gcfg=gcfg, bcfg=bcfg)
    rep = load_ssl_state(model.backbone, ssl_ckpt, verbose=verbose) if ssl_ckpt else None
    if grad_ckpt:
        model.backbone.set_grad_checkpointing(True)
    return model, rep


def save_graph_ckpt(path: str, model: DreaMSGraph95M, step: int, extra: dict | None = None):
    d = {
        "arch": "dreams_graph_95m",
        "step": int(step),
        "gcfg": asdict(model.gcfg),
        "bcfg": asdict(model.backbone.cfg),
        "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if extra:
        d.update(extra)
    torch.save(d, path)


def load_graph_ckpt(path: str, device: str = "cuda") -> DreaMSGraph95M:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    bc = dict(ck["bcfg"])
    bc["ssl_heads"] = False
    model = DreaMSGraph95M(gcfg=GraphCfg(**ck["gcfg"]), bcfg=BackboneCfg(**bc))
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()
