"""Spectrum → Morgan-fingerprint model (EmbeddingBag MLP) trained with in-window hard negatives.

Input: top-128 peaks as 0.1 Da fragment bins (< 1000 Da) plus neutral-loss bins (precursor − peak,
< 500 Da), sqrt intensity, L2-normalised; adduct / polarity / instrument embeddings; collision
energy and precursor m/z as continuous features. Output: 2048 logits (Morgan r2 bits).
Score of candidate c for a spectrum: <logits, bits(c)>, the same form the contrastive loss trains.

Training: python fpmodel.py → artifacts/fpnet.pt, from cache/library_* only (np-examples spectra
are not in the library, so the validation stays leak-free).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

FR_RES = 10
FR_MAX = 1000
NL_MAX = 500
N_FRAG = FR_MAX * FR_RES
N_BINS = N_FRAG + NL_MAX * FR_RES
MIN_REL_INT = 0.001
ADDUCT_VOCAB = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-",
                "[M+C2H4O2-H]-", "[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-", "[M]+", "[2M+H]+",
                "[2M+Na]+", "[2M-H]-", "[M+2H]2+", "[M-2H]2-"]
QUERY_TOPK = 128
FINE_RES = 100  # 0.01 Da
FINE_BUCKETS = 32768  # hashed buckets per fine view (fragments, neutral losses)


def _fine_bucket(x: np.ndarray, offset: int) -> np.ndarray:
    return N_BINS + offset + ((np.round(x * FINE_RES).astype(np.int64) * 2654435761) % FINE_BUCKETS)


def featurize(offsets: np.ndarray, mz: np.ndarray, inten: np.ndarray, prec: np.ndarray, fine: bool = False):
    """CSR (offsets, bin ids, weights, values) of fragment + neutral-loss tokens per spectrum.

    values: exact m/z (fragment tokens) or neutral loss (loss tokens), float32, for continuous encoders.
    fine: also emit hashed 0.01 Da fragment and neutral-loss tokens (ids N_BINS.. N_BINS + 2·FINE_BUCKETS),
    which carry the mass defect that 0.1 Da bins discard.
    """
    n = len(offsets) - 1
    rows = np.repeat(np.arange(n), np.diff(offsets))
    keep = (inten >= MIN_REL_INT) & (mz < prec[rows] + 0.5)
    rows, mz, inten = rows[keep], mz[keep].astype(np.float64), inten[keep]
    w = np.sqrt(inten).astype(np.float32)
    frag = np.minimum((mz * FR_RES).astype(np.int64), N_FRAG - 1)
    loss = prec[rows] - mz
    has_loss = (loss > 0.5) & (loss < NL_MAX)
    loss_bin = N_FRAG + (loss[has_loss] * FR_RES).astype(np.int64)
    rs, bs, ws, vs = [rows, rows[has_loss]], [frag, loss_bin], [w, w[has_loss]], [mz, loss[has_loss]]
    if fine:
        rs += [rows, rows[has_loss]]
        bs += [_fine_bucket(mz, 0), _fine_bucket(loss[has_loss], FINE_BUCKETS)]
        ws += [w, w[has_loss]]
        vs += [mz, loss[has_loss]]
    r, b, w, v = np.concatenate(rs), np.concatenate(bs), np.concatenate(ws), np.concatenate(vs)
    o = np.argsort(r, kind="stable")
    r, b, w, v = r[o], b[o], w[o], v[o].astype(np.float32)
    counts = np.bincount(r, minlength=n)
    out_off = np.concatenate([[0], np.cumsum(counts)])
    sq = np.bincount(r, weights=w.astype(np.float64) ** 2, minlength=n)
    w = (w / np.sqrt(np.where(sq > 0, sq, 1.0))[r]).astype(np.float32)
    return out_off, b, w, v


def meta_features(adduct, mode, ce_ev, prec_mz, instrument):
    """(adduct idx, positive flag, timsTOF flag, continuous [ce/50, prec/500]) arrays."""
    vocab = {a: i + 1 for i, a in enumerate(ADDUCT_VOCAB)}
    add = np.array([vocab.get(str(a), 0) for a in adduct], np.int64)
    pos = (np.asarray(mode).astype(str) == "positive").astype(np.int64)
    tims = (np.asarray(instrument).astype(str) == "timsTOF").astype(np.int64)
    ce = np.array([np.mean(np.abs(x)) if x is not None and len(x) else 30.0 for x in ce_ev], np.float32)
    cont = np.stack([ce / 50.0, np.asarray(prec_mz, np.float32) / 500.0], 1).astype(np.float32)
    return add, pos, tims, cont


class FPNet(nn.Module):
    def __init__(self, hidden: int = 1024, n_bits: int = 2048, dropout: float = 0.2, fine: bool = False):
        super().__init__()
        self.fine = fine
        self.peaks = nn.EmbeddingBag(N_BINS + (2 * FINE_BUCKETS if fine else 0), hidden, mode="sum")
        self.adduct = nn.Embedding(len(ADDUCT_VOCAB) + 1, hidden)
        self.mode = nn.Embedding(2, hidden)
        self.inst = nn.Embedding(2, hidden)
        self.cont = nn.Linear(2, hidden)
        layers = []
        for _ in range(2):
            layers += [nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)]
        layers += [nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_bits)]
        self.head = nn.Sequential(*layers)

    def forward(self, bins, weights, bag_offsets, add, pos, tims, cont, vals=None):
        x = self.peaks(bins, bag_offsets, per_sample_weights=weights)
        x = x + self.adduct(add) + self.mode(pos) + self.inst(tims) + self.cont(cont)
        return self.head(x)


class PeakFormer(nn.Module):
    """Transformer over peak tokens (fragment + neutral-loss tokens of a spectrum, the same inputs as
    FPNet) with a metadata CLS token. Keeps the max_tokens highest-weight tokens per spectrum.

    continuous=False: token = embedding of its 0.1 Da bin. continuous=True: token = fragment/loss type
    embedding + Linear(multi-scale Fourier features of the exact value, wavelengths FOURIER_MIN..MAX Da),
    so the encoder sees full mass accuracy (formula-level mass defects)."""

    FOURIER_MIN, FOURIER_MAX, N_FREQ = 0.01, 2000.0, 64

    def __init__(self, hidden: int = 256, layers: int = 4, heads: int = 8, max_tokens: int = 128,
                 n_bits: int = 2048, dropout: float = 0.1, continuous: bool = False):
        super().__init__()
        self.max_tokens = max_tokens
        self.continuous = continuous
        if continuous:
            self.kind = nn.Embedding(2, hidden)
            wl = torch.logspace(np.log10(self.FOURIER_MIN), np.log10(self.FOURIER_MAX), self.N_FREQ)
            self.register_buffer("freq", 2 * np.pi / wl, persistent=False)
            self.fourier = nn.Linear(2 * self.N_FREQ, hidden)
        else:
            self.peaks = nn.Embedding(N_BINS, hidden)
        self.weight = nn.Linear(1, hidden)
        self.adduct = nn.Embedding(len(ADDUCT_VOCAB) + 1, hidden)
        self.mode = nn.Embedding(2, hidden)
        self.inst = nn.Embedding(2, hidden)
        self.cont = nn.Linear(2, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 4 * hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(4 * hidden, n_bits))

    def embed_tokens(self, bins, weights, vals):
        if not self.continuous:
            return self.peaks(bins) + self.weight(weights[:, None] * 10)
        is_loss = ((bins >= N_FRAG) & (bins < N_BINS)) | (bins >= N_BINS + FINE_BUCKETS)
        with torch.autocast(bins.device.type, enabled=False):
            ang = vals.float()[:, None] * self.freq[None, :]
            four = torch.cat([torch.sin(ang), torch.cos(ang)], 1)
        return self.kind(is_loss.long()) + self.fourier(four) + self.weight(weights[:, None] * 10)

    def forward(self, bins, weights, bag_offsets, add, pos, tims, cont, vals=None):
        b = len(bag_offsets)
        lens = torch.diff(torch.cat([bag_offsets, bag_offsets.new_tensor([len(bins)])]))
        bag_id = torch.repeat_interleave(torch.arange(b, device=bins.device), lens)
        order = torch.argsort(bag_id.float() * 2 - weights.float())  # by bag, weight descending
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=bins.device) - bag_offsets[bag_id[order]]
        keep = rank < self.max_tokens
        t = int(min(self.max_tokens, int(lens.max()) if b else 1)) or 1
        emb = self.embed_tokens(bins[keep], weights[keep], vals[keep] if vals is not None else None)
        tokens = emb.new_zeros((b, t, emb.shape[1]))
        tokens[bag_id[keep], rank[keep]] = emb
        pad = torch.ones((b, t), dtype=torch.bool, device=bins.device)
        pad[bag_id[keep], rank[keep]] = False
        cls = self.adduct(add) + self.mode(pos) + self.inst(tims) + self.cont(cont)
        x = torch.cat([cls[:, None].to(tokens.dtype), tokens], 1)
        mask = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=bins.device), pad], 1)
        return self.head(self.encoder(x, src_key_padding_mask=mask)[:, 0])


ARCHS = {"mlp": FPNet, "peakformer": PeakFormer}


def build(config: dict) -> nn.Module:
    """Model from a checkpoint config; config["fp_file"] (target fingerprint array) is kept as net.fp_file."""
    config = dict(config)
    fp_file = config.pop("fp_file", "pool_fp.npy")
    net = ARCHS[config.pop("arch", "mlp")](**config)
    net.fp_file = fp_file
    return net


class Spectra:
    """Featurised spectra + metadata; batch(rows) → model inputs on a device."""

    def __init__(self, feats, meta):
        self.off, self.bins, self.w, self.vals = feats
        self.meta = meta

    def __len__(self):
        return len(self.off) - 1

    def batch(self, rows: np.ndarray, device, rng: np.random.Generator | None = None,
              max_drop: float = 0.0, jitter: float = 0.0, extra: tuple | None = None):
        """Model inputs for `rows`.

        extra = (extra_rows, owner): spectra merged into bag owner[i] (same structure, as in the
        test's merged "20,40,60" spectra); the bag's continuous meta is averaged over its members.
        With rng: drop each bin with a per-member rate ~ U(0, max_drop) (first bin kept), multiply
        weights by exp(N(0, jitter)). Bags are re-L2-normalised whenever augmented or merged.
        """
        n = len(rows)
        members, owner = rows, np.arange(n)
        if extra is not None and len(extra[0]):
            members = np.concatenate([rows, extra[0]])
            owner = np.concatenate([owner, extra[1]])
            o = np.argsort(owner, kind="stable")
            members, owner = members[o], owner[o]
        starts, ends = self.off[members], self.off[members + 1]
        lens = ends - starts
        first = np.concatenate([[0], np.cumsum(lens)[:-1]])
        idx = np.repeat(starts - first, lens) + np.arange(lens.sum())
        bins, w, vals = self.bins[idx], self.w[idx], self.vals[idx]
        bag_id = np.repeat(owner, lens)
        augment = rng is not None and (max_drop > 0 or jitter > 0)
        if augment:
            keep = rng.random(len(idx)) >= (rng.random(len(members)) * max_drop)[np.repeat(np.arange(len(members)), lens)]
            keep[first[lens > 0]] = True
            w = w * np.exp(rng.normal(0.0, jitter, len(w))).astype(np.float32)
            vals = vals * (1 + rng.normal(0.0, 3e-6, len(vals))).astype(np.float32)  # ~3 ppm mass jitter
            bins, w, vals, bag_id = bins[keep], w[keep], vals[keep], bag_id[keep]
        if augment or len(members) > n:
            sq = np.bincount(bag_id, weights=w.astype(np.float64) ** 2, minlength=n)
            w = (w / np.sqrt(np.where(sq > 0, sq, 1.0))[bag_id]).astype(np.float32)
        bag = np.concatenate([[0], np.cumsum(np.bincount(bag_id, minlength=n))[:-1]])
        add, pos, tims, cont = (m[rows] for m in self.meta)
        if len(members) > n:
            cnt = np.bincount(owner, minlength=n)[:, None]
            cont = (np.stack([np.bincount(owner, weights=self.meta[3][members, j], minlength=n)
                              for j in range(cont.shape[1])], 1) / cnt).astype(np.float32)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
        return t(bins), t(w), t(bag), t(add), t(pos), t(tims), t(cont), t(vals)


def query_spectra(queries: pd.DataFrame, fine: bool = False) -> Spectra:
    offs, mzs, its = [0], [], []
    for mz, it in zip(queries.ms2_mzs, queries.ms2_normalized_intensities):
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        if len(mz) > QUERY_TOPK:
            sel = np.sort(np.argsort(-it, kind="stable")[:QUERY_TOPK])
            mz, it = mz[sel], it[sel]
        mzs.append(mz)
        its.append(it)
        offs.append(offs[-1] + len(mz))
    prec = queries.precursor_mz.to_numpy(np.float64)
    feats = featurize(np.array(offs), np.concatenate(mzs), np.concatenate(its), prec, fine)
    meta = meta_features(queries.adduct, queries.ionization_mode, queries.collision_energy_ev,
                         prec, queries.instrument_type)
    return Spectra(feats, meta)


def library_spectra(cache: Path, fine: bool = False) -> tuple[Spectra, np.ndarray]:
    lib = pd.read_parquet(cache / "library_meta.parquet")
    pk = np.load(cache / "library_peaks.npz")
    prec = lib.precursor_mz.to_numpy(np.float64)
    feats = featurize(pk["offsets"], pk["mz"], pk["intensity"], prec, fine)
    meta = meta_features(lib.adduct, lib.ionization_mode, lib.collision_energy_ev, prec,
                         lib.instrument_type)
    return Spectra(feats, meta), lib.pool_idx.to_numpy()


def unpack_bits(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2).float()


@torch.no_grad()
def predict_logits(net: FPNet, spectra: Spectra, device, batch: int = 2048) -> np.ndarray:
    net.eval()
    out = [net(*spectra.batch(np.arange(i, min(len(spectra), i + batch)), device)).float().cpu()
           for i in range(0, len(spectra), batch)]
    return torch.cat(out).numpy()


def load(path: Path, device) -> nn.Module:
    state = torch.load(path, map_location="cpu")
    net = build(state["config"])
    net.load_state_dict(state["weights"])
    return net.to(device).eval()


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


EMB_DIM = 256


@torch.no_grad()
def embed(net: nn.Module, spectra: Spectra, device, batch: int = 4096) -> np.ndarray:
    """L2-normalised similarity embeddings (float16) of a simnet checkpoint."""
    net.eval()
    out = np.zeros((len(spectra), EMB_DIM), np.float16)
    for i in range(0, len(spectra), batch):
        rows = np.arange(i, min(len(spectra), i + batch))
        out[rows] = F.normalize(net(*spectra.batch(rows, device)).float(), dim=1).cpu().numpy()
    return out


def train_sim(cache: Path, out: Path, epochs: int, batch: int, lr: float, hidden: int, seed: int,
              max_drop: float = 0.0, jitter: float = 0.0, p_same: float = 0.2, n_bins: int = 10) -> None:
    """MS2DeepScore-style spectral similarity: cosine of EMB_DIM embeddings regresses the Morgan
    Tanimoto of the two spectra's structures over all in-batch pairs, MSE weighted by inverse
    frequency of the target's Tanimoto bin. Half of each batch are partners of the other half:
    p_same another spectrum of the same structure, else a structure sharing one of the anchor's
    rare Morgan bits (supplies mid/high-Tanimoto pairs)."""
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    spectra, struct = library_spectra(cache)
    fp_packed = np.load(cache / "pool_fp.npy")
    uniq, s_of = np.unique(struct, return_inverse=True)
    by_s = np.argsort(s_of, kind="stable")
    s_start = np.searchsorted(s_of[by_s], np.arange(len(uniq)))
    s_size = np.bincount(s_of, minlength=len(uniq))
    bits = np.unpackbits(fp_packed[uniq], axis=1).astype(bool)
    freq = bits.sum(0)
    rare = (freq >= 5) & (freq <= 0.02 * len(uniq))
    col, row = np.nonzero(bits[:, rare].T)  # inverted index: rare bit → structures
    rare_ids = np.nonzero(rare)[0]
    b_start = np.searchsorted(col, np.arange(len(rare_ids)))
    b_size = np.bincount(col, minlength=len(rare_ids))
    s_rare = [np.nonzero(bits[i, rare])[0] for i in range(len(uniq))]  # rare-bit positions per structure
    del bits
    fp_t = torch.from_numpy(fp_packed)

    config = {"arch": "mlp", "hidden": hidden, "n_bits": EMB_DIM}
    net = build(config).to(dev)
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    half = batch // 2
    steps_per_epoch = len(spectra) // half
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch, pct_start=0.05)
    tri = torch.triu_indices(batch, batch, 1, device=dev)
    t0 = time.time()
    for epoch in range(epochs):
        perm = rng.permutation(len(spectra))
        for step in range(steps_per_epoch):
            anchors = perm[step * half:(step + 1) * half]
            sa = s_of[anchors]
            partner_s = sa.copy()
            for j in np.nonzero(rng.random(half) >= p_same)[0]:
                rb = s_rare[sa[j]]
                if len(rb):
                    b = rb[rng.integers(len(rb))]
                    partner_s[j] = row[b_start[b] + rng.integers(b_size[b])]
            partners = by_s[s_start[partner_s] + (rng.random(half) * s_size[partner_s]).astype(np.int64)]
            rows = np.concatenate([anchors, partners])
            fb = unpack_bits(fp_t[torch.from_numpy(struct[rows])].to(dev))
            inter = fb @ fb.T
            pop = fb.sum(1)
            target = (inter / (pop[:, None] + pop[None, :] - inter).clamp_min(1))[tri[0], tri[1]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                emb = net(*spectra.batch(rows, dev, rng, max_drop, jitter))
            emb = F.normalize(emb.float(), dim=1)
            pred = (emb @ emb.T)[tri[0], tri[1]]
            bin_id = (target * n_bins).long().clamp_max(n_bins - 1)
            count = torch.bincount(bin_id, minlength=n_bins).float()
            weight = (1.0 / count.clamp_min(1))[bin_id]
            loss = (weight * (pred - target) ** 2).sum() / (count > 0).sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 1000 == 0:
                with torch.no_grad():
                    hi = target > 0.6
                    rmse_hi = ((pred[hi] - target[hi]) ** 2).mean().sqrt().item() if hi.any() else float("nan")
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f} "
                      f"rmse_hi {rmse_hi:.3f} n_hi {int(hi.sum())} {time.time() - t0:.0f}s", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": config, "weights": {k: v.cpu() for k, v in net.state_dict().items()}}, out)
        print(f"saved {out} after epoch {epoch} {time.time() - t0:.0f}s", flush=True)


def train(cache: Path, out: Path, epochs: int, batch: int, lr: float, hidden: int, n_neg: int,
          ppm: float, lam: float, seed: int, max_drop: float = 0.0, jitter: float = 0.0,
          p_merge: float = 0.0, arch: str = "mlp", layers: int = 4, fine: int = 0, continuous: int = 0,
          fp_file: str = "pool_fp.npy") -> None:
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    spectra, struct = library_spectra(cache, bool(fine))
    pool = pd.read_parquet(cache / "pool.parquet", columns=["mass"])
    fp_packed = torch.from_numpy(np.load(cache / fp_file))
    mass = pool.mass.to_numpy()
    order = np.argsort(mass)
    sorted_mass = mass[order]
    win_lo = np.searchsorted(sorted_mass, mass * (1 - ppm * 1e-6))
    win_hi = np.searchsorted(sorted_mass, mass * (1 + ppm * 1e-6), side="right")
    # merge augmentation: spectra of the same structure and adduct, contiguous in g_order
    group = struct.astype(np.int64) * 64 + spectra.meta[0]
    g_order = np.argsort(group, kind="stable")
    g_start = np.searchsorted(group[g_order], group, side="left")
    g_size = np.searchsorted(group[g_order], group, side="right") - g_start

    config = {"arch": arch, "hidden": hidden, "n_bits": 8 * fp_packed.shape[1], "fp_file": fp_file} | (
        {"fine": True} if fine else {}) | (
        {"layers": layers, "continuous": bool(continuous)} if arch == "peakformer" else {})
    net = build(config).to(dev)
    amp = dev == "cuda"  # fp16 autocast on CUDA only; losses in fp32
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = len(spectra) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch,
                                                pct_start=0.05)
    target = torch.zeros(batch, dtype=torch.long, device=dev)
    t0 = time.time()
    for epoch in range(epochs):
        perm = rng.permutation(len(spectra))
        for step in range(steps_per_epoch):
            rows = perm[step * batch:(step + 1) * batch]
            s = struct[rows]
            lo, hi = win_lo[s], win_hi[s]
            draw = lo[:, None] + (rng.random((batch, n_neg)) * (hi - lo)[:, None]).astype(np.int64)
            neg = order[np.minimum(draw, len(order) - 1)]
            valid = np.concatenate([np.ones((batch, 1), bool), neg != s[:, None]], 1)
            cand = np.concatenate([s[:, None], neg], 1)
            bits = unpack_bits(fp_packed[torch.from_numpy(cand.ravel())].to(dev)).view(batch, n_neg + 1, -1)
            extra = None
            if p_merge > 0:
                mi = np.nonzero((rng.random(batch) < p_merge) & (g_size[rows] > 1))[0]
                k = rng.integers(1, 4, len(mi))
                owner = np.repeat(mi, k)
                pick = g_order[g_start[rows[owner]] + (rng.random(len(owner)) * g_size[rows[owner]]).astype(np.int64)]
                keep = pick != rows[owner]
                extra = (pick[keep], owner[keep])
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = net(*spectra.batch(rows, dev, rng, max_drop, jitter, extra))
            logits = logits.float()
            bce = F.binary_cross_entropy_with_logits(logits, bits[:, 0])
            scores = torch.einsum("bkd,bd->bk", bits, logits)
            scores = scores.masked_fill(~torch.from_numpy(valid).to(dev), -1e9)
            ce = F.cross_entropy(scores, target)
            loss = bce + lam * ce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 1000 == 0:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} bce {bce.item():.4f} "
                      f"ce {ce.item():.3f} {time.time() - t0:.0f}s", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": config, "weights": {k: v.cpu() for k, v in net.state_dict().items()}}, out)
        print(f"saved {out} after epoch {epoch} {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("artifacts/fpnet.pt"))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--n-neg", type=int, default=63)
    p.add_argument("--ppm", type=float, default=10.0)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-drop", type=float, default=0.0)
    p.add_argument("--jitter", type=float, default=0.0)
    p.add_argument("--p-merge", type=float, default=0.0)
    p.add_argument("--arch", choices=sorted(ARCHS), default="mlp")
    p.add_argument("--layers", type=int, default=4)
    a = p.parse_args()
    train(a.cache, a.out, a.epochs, a.batch, a.lr, a.hidden, a.n_neg, a.ppm, a.lam, a.seed,
          a.max_drop, a.jitter, a.p_merge, a.arch, a.layers)


if __name__ == "__main__":
    main()
