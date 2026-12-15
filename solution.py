"""Candidate retrieval + ranking: analog propagation fused with a spectrum→fingerprint model.

1. Neutral mass per spectrum from precursor m/z and adduct; molecule mass = median.
2. Candidates = pool structures within PPM of that mass (nearest-mass fill to 25).
3. Analog channel: per query spectrum, top-K same-polarity library spectra by fragment/loss
   entropy and DreaMS similarity, with a bounded cross-channel agreement bonus. Candidate score
   = similarity^POWER-weighted mean Tanimoto^TANIMOTO_POWER with self-match discount,
   summed over the molecule's spectra.
4. Model channel: fpmodel.FPNet logits · candidate bits, summed over the molecule's spectra.
5. Final = z(analog) + MODEL_WEIGHT · z(model), z-scored within the candidate window.

With CASMI_PUBLIC_FP_ROOT / CASMI_PUBLIC_FP_BITS set, the frozen public FPNet0 spectral score
(public_fp.py) replaces the own FP model channel only; the analog fingerprint channel and every
other inference setting stay unchanged.

Must not read cache/labels/ and must not use whether a candidate has library spectra.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import fpmodel
import gbdt

PPM = 10.0
TOP_PEAKS = 64
MIN_REL_INT = 0.01
BIN_SCALE = 20  # 0.05 Da bins
K_ANALOGS = 50
POWER = 4
LIB_CHUNK = 200_000
MODEL_WEIGHT = 0.7
TANIMOTO_POWER = 2  # analog score uses Tanimoto^p: emphasises near-identical analog structures
SELF_POWER = 1.0  # extra similarity exponent on self-match analog terms (candidate's own spectra)
MODEL_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_FILES = ("fpnet.pt",)  # logits averaged over these checkpoints (seed/config ensemble)
USE_RANKER = False  # LambdaRank model from ranker.py instead of the fixed fusion
DEFAULT_RANKER = Path(__file__).resolve().parent / "artifacts" / "ranker.json"

PROTON = 1.007276467
ELECTRON = 0.000548580
# adduct -> (molecule multiplicity, charge, mass added to M)
ADDUCTS = {
    "[M+H]+": (1, 1, PROTON),
    "[M+Na]+": (1, 1, 22.989769 - ELECTRON),
    "[M+K]+": (1, 1, 38.963707 - ELECTRON),
    "[M+NH4]+": (1, 1, 18.033826 - ELECTRON),
    "[M-H2O+H]+": (1, 1, PROTON - 18.010565),
    "[M-2H2O+H]+": (1, 1, PROTON - 36.021129),
    "[M]+": (1, 1, -ELECTRON),
    "[M+2H]2+": (1, 2, 2 * PROTON),
    "[2M+H]+": (2, 1, PROTON),
    "[2M+Na]+": (2, 1, 22.989769 - ELECTRON),
    "[M-H]-": (1, 1, -PROTON),
    "[M+Cl]-": (1, 1, 34.968853 + ELECTRON),
    "[M+CH2O2-H]-": (1, 1, 46.005479 - PROTON),
    "[M+C2H4O2-H]-": (1, 1, 60.021129 - PROTON),
    "[M-H2O-H]-": (1, 1, -PROTON - 18.010565),
    "[2M-H]-": (2, 1, -PROTON),
    "[M-2H]2-": (1, 2, -2 * PROTON),
}


def neutral_mass(mz: float, adduct: str, mode: str) -> float:
    mult, z, delta = ADDUCTS.get(adduct, (1, 1, PROTON if mode == "positive" else -PROTON))
    return (mz * z - delta) / mult


def bin_matrix(offsets, mz, inten, n_bins):
    """CSR of sqrt-intensity binned spectra, L2-normalised; peaks below MIN_REL_INT dropped."""
    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    keep = inten >= MIN_REL_INT
    b = np.minimum(np.round(mz[keep] * BIN_SCALE).astype(np.int64), n_bins - 1)
    m = sp.csr_matrix((np.sqrt(inten[keep]).astype(np.float32), (rows[keep], b)),
                      shape=(len(offsets) - 1, n_bins))
    m.sum_duplicates()
    norm = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    norm[norm == 0] = 1
    return sp.diags((1 / norm).astype(np.float32)) @ m


def _xlogx(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, -x * np.log(np.where(x > 0, x, 1.0)), 0.0)


def entropy_matrix(offsets, mz, inten, n_bins):
    """CSR of binned spectra for spectral entropy similarity (Li et al. 2021): intensities summed per
    bin, normalised to sum 1, entropy-weighted (I^(0.25 + 0.25·H) when H < 3), renormalised."""
    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    keep = inten >= MIN_REL_INT
    b = np.minimum(np.round(mz[keep] * BIN_SCALE).astype(np.int64), n_bins - 1)
    m = sp.csr_matrix((inten[keep].astype(np.float64), (rows[keep], b)), shape=(len(offsets) - 1, n_bins))
    m.sum_duplicates()
    row_of = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    total = np.bincount(row_of, weights=m.data, minlength=m.shape[0])
    m.data = m.data / np.where(total > 0, total, 1.0)[row_of]
    entropy = np.bincount(row_of, weights=_xlogx(m.data), minlength=m.shape[0])
    m.data = m.data ** np.where(entropy < 3, 0.25 + 0.25 * entropy, 1.0)[row_of]
    total = np.bincount(row_of, weights=m.data, minlength=m.shape[0])
    m.data = m.data / np.where(total > 0, total, 1.0)[row_of]
    return m


def entropy_similarity(p, lib_rows) -> np.ndarray:
    """Spectral entropy similarity of one spectrum p (1×B) to each row of lib_rows (k×B)."""
    pv = p.data
    at_p = lib_rows[:, p.indices].toarray()
    row_of = np.repeat(np.arange(lib_rows.shape[0]), np.diff(lib_rows.indptr))
    h_lib = np.bincount(row_of, weights=_xlogx(lib_rows.data), minlength=lib_rows.shape[0])
    h_half = np.bincount(row_of, weights=_xlogx(0.5 * lib_rows.data), minlength=lib_rows.shape[0])
    h_mix = h_half - _xlogx(0.5 * at_p).sum(1) + _xlogx(0.5 * at_p + 0.5 * pv[None, :]).sum(1)
    return 1 - (2 * h_mix - h_lib - _xlogx(pv).sum()) / np.log(4)



def query_peaks(queries):
    offs, mzs, its = [0], [], []
    for mz, it in zip(queries.ms2_mzs, queries.ms2_normalized_intensities):
        mz, it = np.asarray(mz), np.asarray(it)
        if len(mz) > TOP_PEAKS:
            sel = np.sort(np.argpartition(-it, TOP_PEAKS)[:TOP_PEAKS])
            mz, it = mz[sel], it[sel]
        mzs.append(mz)
        its.append(it)
        offs.append(offs[-1] + len(mz))
    return np.array(offs), np.concatenate(mzs), np.concatenate(its)


def neutral_loss_peaks(offsets, mz, inten, prec):
    """Peaks re-expressed as neutral losses prec − m/z (0.5–NL_MAX Da), same CSR layout."""
    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    loss = prec[rows] - mz
    keep = (loss > 0.5) & (loss < NL_MAX)
    counts = np.bincount(rows[keep], minlength=len(offsets) - 1)
    return np.concatenate([[0], np.cumsum(counts)]), loss[keep], inten[keep]


def spectrum_views(offsets, mz, inten, prec, n_bins):
    """(fragment cosine, fragment entropy, neutral-loss cosine, neutral-loss entropy) matrices."""
    mz = mz.astype(np.float64)
    nl = neutral_loss_peaks(offsets, mz, inten, prec)
    return (bin_matrix(offsets, mz, inten, n_bins), entropy_matrix(offsets, mz, inten, n_bins),
            bin_matrix(*nl, n_bins), entropy_matrix(*nl, n_bins))


def top_analogs(q_mat, l_mat, k):
    """Per query row: indices and cosines of the k most similar library rows."""
    nq = q_mat.shape[0]
    best_i = np.zeros((nq, 0), np.int64)
    best_s = np.zeros((nq, 0), np.float32)
    qd = q_mat.T.toarray()
    for start in range(0, l_mat.shape[0], LIB_CHUNK):
        s = (l_mat[start:start + LIB_CHUNK] @ qd).T  # nq x chunk
        kk = min(k, s.shape[1])
        idx = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
        best_i = np.hstack([best_i, idx + start])
        best_s = np.hstack([best_s, np.take_along_axis(s, idx, 1)])
        if best_i.shape[1] > k:
            o = np.argsort(-best_s, axis=1)[:, :k]
            best_i = np.take_along_axis(best_i, o, 1)
            best_s = np.take_along_axis(best_s, o, 1)
    return best_i, best_s


def zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def tanimoto(a_bits, b_bits):
    a = np.unpackbits(a_bits, axis=1).astype(np.float32)
    b = np.unpackbits(b_bits, axis=1).astype(np.float32)
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter + 1e-9)


FEATURES = [
    "analog", "analog_p1_k10", "analog_max", "top1_tanimoto", "top1_tanimoto_cos",
    "model", "model_max", "z_analog", "z_model", "fused", "rank_analog", "rank_model",
    "log_n_cand", "abs_ppm", "popcount", "mol_max_cos", "n_spectra",
    "same_mass_analog", "analog_dmass", "mol_same_mass_frac",
]
FUSED = FEATURES.index("fused")
QUERY_CHUNK = 500
DUPLICATE_COS = 0.98
PREFETCH = 200  # per view: cosine candidates per query, re-ranked by spectral entropy similarity
NL_MAX = 500.0
SIM_FILE = None  # simnet checkpoint in MODEL_DIR (fpmodel.train_sim); None = no learned similarity
SIM_WEIGHT = 1.0  # learned similarity enters as max(entropy sims, SIM_WEIGHT · embedding cosine)
# Similarity multiplier for timsTOF (same-instrument) library analogs; 1.0 = off. Not validatable locally:
# np-examples truths are never in enveda-180 (local gain partly artefact); LB v10 confirmed: 0.266 → 0.272.
TIMS_ANALOG_FACTOR = 0.9
SOURCE_FACTORS: dict[str, float] = {}  # optional per-ingest_lib similarity multipliers (library_meta.ingest_lib)
EMB_CHUNK = 100_000
# DreaMS (public fe_D backbone) neighbours: cache/dreams_nn.npz (spectrum_id, idx library rows, cos), dreams_emb.py.
DREAMS_WEIGHT = 1.0  # 0 = off
DREAMS_FLOOR = 0.4


def emb_top(q_emb: np.ndarray, l_emb: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k library embeddings with the highest cosine to each query embedding."""
    best_i = np.zeros((len(q_emb), 0), np.int64)
    best_s = np.zeros((len(q_emb), 0), np.float32)
    q = q_emb.astype(np.float32)
    for start in range(0, len(l_emb), EMB_CHUNK):
        s = q @ l_emb[start:start + EMB_CHUNK].astype(np.float32).T
        kk = min(k, s.shape[1])
        idx = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
        best_i = np.hstack([best_i, idx + start])
        best_s = np.hstack([best_s, np.take_along_axis(s, idx, 1)])
        o = np.argsort(-best_s, axis=1)[:, :k]
        best_i, best_s = np.take_along_axis(best_i, o, 1), np.take_along_axis(best_s, o, 1)
    return best_i


def analog_search(queries, q_views, l_views, lib_pool, lib_mode, exclude, lib_source=None, exclude_lib=None,
                  q_emb=None, l_emb=None, lib_factor=None, nn=None):
    """Top-K_ANALOGS same-polarity library analogs per query row.

    Candidates: PREFETCH best by fragment cosine ∪ PREFETCH best by neutral-loss cosine (analogs that
    differ by a substituent keep either their fragments or their losses) [∪ PREFETCH best by learned
    embedding cosine]. Similarity: max of the fragment and neutral-loss spectral entropy similarities
    [and SIM_WEIGHT · embedding cosine]. Views come from spectrum_views().

    exclude: optional per-row pool index whose spectra must not be used (leave-structure-out);
    with exclude_lib (per-row ingest_lib, "" = any) only that structure's spectra from that library,
    plus its near-duplicates of the query (fragment cos > DUPLICATE_COS: mirrored copies across public
    libraries), are dropped (leave-library-out; lib_source = library_meta ingest_lib).
    nn: optional precomputed embedding neighbours (DreaMS, dreams_emb.py): (idx [n_queries, K] library rows best
    first, -1 = none; cos [n_queries, K]); its top PREFETCH join the candidates and its similarity is
    DREAMS_WEIGHT · max(cos − DREAMS_FLOOR, 0) / (1 − DREAMS_FLOOR). Fusion keeps the larger
    similarity and adds 0.25 · smaller · max(1 − larger, 0), rewarding agreement without requiring it.
    Returns analog pool indices and similarities (clipped at 0), both [n_queries, K_ANALOGS].
    """
    q_cos, q_ent, q_nl_cos, q_nl_ent = q_views
    l_cos, l_ent, l_nl_cos, l_nl_ent = l_views
    k = PREFETCH + (64 if exclude is not None else 0)
    pool_idx = np.zeros((len(queries), K_ANALOGS), np.int64)
    sim = np.zeros((len(queries), K_ANALOGS), np.float32)
    for mode in ("positive", "negative"):
        li = np.nonzero(lib_mode == mode)[0]
        q_rows = np.nonzero(queries.ionization_mode.to_numpy() == mode)[0]
        l_emb_mode = l_emb[li] if l_emb is not None else None
        for start in range(0, len(q_rows), QUERY_CHUNK):
            qi = q_rows[start:start + QUERY_CHUNK]
            by_frag, _ = top_analogs(q_cos[qi], l_cos[li], k)
            by_loss, _ = top_analogs(q_nl_cos[qi], l_nl_cos[li], k)
            by_emb = emb_top(q_emb[qi], l_emb_mode, k) if l_emb is not None else by_frag[:, :0]
            for j, q in enumerate(qi):
                extra = by_emb[j]
                nn_s = None
                if nn is not None:
                    ni, nc = nn[0][q], nn[1][q].astype(np.float32)
                    ok = (ni >= 0)
                    ok[ok] = lib_mode[ni[ok]] == mode
                    ni, nc = ni[ok], nc[ok]
                    nn_s = dict(zip(ni.tolist(), (DREAMS_WEIGHT * np.clip((nc - DREAMS_FLOOR) / (1 - DREAMS_FLOOR), 0, None)).tolist()))
                    extra = np.concatenate([li.searchsorted(ni[:PREFETCH])[np.isin(ni[:PREFETCH], li)], extra])
                rows = np.unique(li[np.concatenate([by_frag[j], by_loss[j], extra])])
                s = np.maximum(entropy_similarity(q_ent[q], l_ent[rows]),
                               entropy_similarity(q_nl_ent[q], l_nl_ent[rows]))
                if l_emb is not None:
                    s = np.maximum(s, SIM_WEIGHT * (l_emb[rows].astype(np.float32) @ q_emb[q].astype(np.float32)))
                if nn_s is not None:
                    d = np.array([nn_s.get(r, 0.0) for r in rows.tolist()], np.float32)
                    high, low = np.maximum(s, d), np.minimum(s, d)
                    s = high + 0.25 * low * np.maximum(1.0 - high, 0.0)
                if lib_factor is not None:
                    s = np.clip(s, 0, None) * lib_factor[rows]
                if exclude is not None:
                    drop = lib_pool[rows] == exclude[q]
                    if exclude_lib is not None and exclude_lib[q] != "":
                        cos = (l_cos[rows] @ q_cos[q].T).toarray().ravel()
                        drop &= (lib_source[rows] == exclude_lib[q]) | (cos > DUPLICATE_COS)
                    s = np.where(drop, -np.inf, s)
                o = np.argsort(-s, kind="stable")[:K_ANALOGS]
                pool_idx[q, :len(o)] = lib_pool[rows[o]]
                sim[q, :len(o)] = np.clip(s[o], 0, None)
    return pool_idx, sim


def window_features(cand, rows, fps, masses, target, analog_pool, analog_cos, model_groups):
    """Feature matrix [len(cand), len(FEATURES)] for one molecule's candidate window.

    model_groups: [(packed target fingerprints of the pool, logits)], one per target fingerprint file;
    model score = dot(candidate bits, summed logits), z-scored and summed when there are several groups.
    A group may carry a third element mapping global pool indices to rows of a compact packed store
    (the public adapter packs only the selected query-window union).
    """
    bits = np.unpackbits(fps[cand], axis=1).astype(np.float32)
    pop = bits.sum(1)
    analog = np.zeros(len(cand))
    analog_p1 = np.zeros(len(cand))
    analog_max = np.zeros(len(cand))
    top1 = np.zeros(len(cand))
    top1_cos = np.zeros(len(cand))
    same_mass = np.zeros(len(cand))
    analog_dm = np.zeros(len(cand))
    same_frac = 0.0
    for r in rows:
        a_bits = np.unpackbits(fps[analog_pool[r]], axis=1).astype(np.float32)
        inter = bits @ a_bits.T
        tani = inter / (pop[:, None] + a_bits.sum(1)[None, :] - inter + 1e-9)
        c = analog_cos[r]
        w = c ** POWER
        if w.sum() > 0:
            # an analog spectrum of the candidate itself (Tanimoto 1) is discounted by c^SELF_POWER: a
            # moderately similar own spectrum is often a known isomer rather than a re-measurement
            self_match = analog_pool[r][None, :] == cand[:, None]
            s = (tani ** TANIMOTO_POWER * np.where(self_match, (c ** SELF_POWER)[None, :], 1.0)) @ w / w.sum()
            analog += s
            analog_max = np.maximum(analog_max, s)
        if c[:10].sum() > 0:
            analog_p1 += tani[:, :10] @ c[:10] / c[:10].sum()
        top1 = np.maximum(top1, tani[:, 0])
        top1_cos = np.maximum(top1_cos, tani[:, 0] * c[0])
        dm = np.abs(masses[analog_pool[r]] - target)
        near = dm < target * 10e-6
        if near.any():
            same_mass = np.maximum(same_mass, (tani[:, near] * c[near]).max(1))
        wd = w * np.exp(-dm / 20.0)
        if wd.sum() > 0:
            analog_dm += tani @ wd / wd.sum()
        same_frac += near[:10].mean() / len(rows)

    def group_bits(group):
        """[len(cand), logits width] float32 bits for one model group; padded packing trimmed."""
        g_fps, g_logits = group[0], group[1]
        if len(group) > 2:
            sel = group[2][cand]
            if (sel < 0).any():
                raise ValueError("packed fingerprint store is missing selected candidates")
            return np.unpackbits(g_fps[sel], axis=1, count=g_logits.shape[1]).astype(np.float32)
        if g_fps is fps:
            return bits
        return np.unpackbits(g_fps[cand], axis=1, count=g_logits.shape[1]).astype(np.float32)

    g_bits = [group_bits(group) for group in model_groups]
    scores = [b @ group[1][rows].sum(0) for b, group in zip(g_bits, model_groups)]
    model = scores[0] if len(scores) == 1 else sum(zscore(s) for s in scores)
    model_max = (g_bits[0] @ model_groups[0][1][rows].T).max(1)
    z_a, z_m = zscore(analog), zscore(model)
    n = len(cand)
    rank = lambda x: np.argsort(np.argsort(-x, kind="stable"), kind="stable") / max(n - 1, 1)
    cols = [
        analog, analog_p1, analog_max, top1, top1_cos, model, model_max, z_a, z_m,
        z_a + MODEL_WEIGHT * z_m, rank(analog), rank(model),
        np.full(n, np.log(n)), np.abs(masses[cand] - target) / target * 1e6, pop,
        np.full(n, analog_cos[rows, 0].max()), np.full(n, len(rows)),
        same_mass, analog_dm, np.full(n, same_frac),
    ]
    return np.stack(cols, 1).astype(np.float32)


def candidate_windows(queries: pd.DataFrame, order: np.ndarray, sorted_mass: np.ndarray,
                      neutral: np.ndarray):
    """(molecule_id, query rows, target neutral mass, lo, hi, candidate pool indices) per molecule.

    lo/hi index the mass-sorted pool (for nearest-mass fill); the generator keeps query group order.
    """
    for mol, g in queries.groupby("molecule_id", sort=False):
        rows = g.index.to_numpy()
        target = float(np.median(neutral[rows]))
        tol = target * PPM * 1e-6
        lo, hi = np.searchsorted(sorted_mass, [target - tol, target + tol])
        yield mol, rows, target, lo, hi, order[lo:hi]


def candidate_features(queries: pd.DataFrame, cache: Path, exclude: np.ndarray | None = None,
                       exclude_lib: np.ndarray | None = None):
    """Yield (molecule_id, target neutral mass, lo, hi, candidate pool indices, features).

    lo/hi index the mass-sorted pool (for nearest-mass fill); exclude/exclude_lib as in analog_search.
    """
    # Public adapter is resolved lazily (import kept off the default path); names mirror public_fp.
    use_public = ("CASMI_PUBLIC_FP_ROOT" in os.environ) or ("CASMI_PUBLIC_FP_BITS" in os.environ)
    pool = pd.read_parquet(cache / "pool.parquet",
                           columns=["mass"] + (["smiles"] if use_public else []))
    fps = np.load(cache / "pool_fp.npy")
    cols = ["pool_idx", "ionization_mode", "precursor_mz", "instrument_type"]
    if exclude_lib is not None or SOURCE_FACTORS:
        cols.append("ingest_lib")
    lib = pd.read_parquet(cache / "library_meta.parquet", columns=cols)
    peaks = np.load(cache / "library_peaks.npz")

    n_bins = int(2000 * BIN_SCALE)
    queries = queries.reset_index(drop=True)
    l_views = spectrum_views(peaks["offsets"], peaks["mz"], peaks["intensity"],
                             lib.precursor_mz.to_numpy(np.float64), n_bins)
    q_views = spectrum_views(*query_peaks(queries), queries.precursor_mz.to_numpy(np.float64), n_bins)
    lib_source = lib.ingest_lib.astype(str).to_numpy() if exclude_lib is not None else None
    device = fpmodel.device()
    q_emb = l_emb = None
    sim_path = os.environ.get("CASMI_SIM_MODEL") or (
        str(Path(os.environ.get("CASMI_MODEL_DIR", MODEL_DIR)) / SIM_FILE) if SIM_FILE else None)
    q_spectra = fpmodel.query_spectra(queries) if not use_public or sim_path else None
    if sim_path:
        sim_net = fpmodel.load(Path(sim_path), device)
        q_emb = fpmodel.embed(sim_net, q_spectra, device)
        l_emb = fpmodel.embed(sim_net, fpmodel.library_spectra(cache)[0], device)
    lib_factor = np.where(lib.instrument_type.astype(str) == "timsTOF", TIMS_ANALOG_FACTOR, 1.0)
    if SOURCE_FACTORS:
        lib_factor = lib_factor * lib.ingest_lib.astype(str).map(SOURCE_FACTORS).fillna(1.0).to_numpy()
    nn = None
    if DREAMS_WEIGHT > 0 and (cache / "dreams_nn.npz").exists():
        d = np.load(cache / "dreams_nn.npz", allow_pickle=True)
        pos = pd.Series(np.arange(len(d["spectrum_id"])), index=d["spectrum_id"])
        r = pos.reindex(queries.spectrum_id.to_numpy())
        miss = r.isna().to_numpy()
        r = r.fillna(0).to_numpy(np.int64)
        idx = np.where(miss[:, None], -1, d["idx"][r])
        nn = (idx, d["cos"][r])
    analog_pool, analog_cos = analog_search(queries, q_views, l_views, lib.pool_idx.to_numpy(),
                                            lib.ionization_mode.to_numpy(), exclude, lib_source, exclude_lib,
                                            q_emb, l_emb, lib_factor, nn)
    masses = pool.mass.to_numpy()
    order = np.argsort(masses, kind="stable")
    sorted_mass = masses[order]
    neutral = np.array([neutral_mass(m, a, md) for m, a, md in
                        zip(queries.precursor_mz, queries.adduct, queries.ionization_mode)])
    windows = candidate_windows(queries, order, sorted_mass, neutral)
    if use_public:
        import public_fp  # frozen public FPNet0 adapter; only reachable with CASMI_PUBLIC_FP_* set
        public = public_fp.from_env(device=os.environ.get(public_fp.DEVICE_ENV, device))
        windows = list(windows)  # the exact query-window union drives the packed candidate store
        union = (np.unique(np.concatenate([cand for *_, cand in windows])) if windows
                 else np.zeros(0, dtype=np.int64))
        packed, logits, locate, receipt = public.group(queries, pool.smiles.to_numpy(), union)
        print(json.dumps(receipt), flush=True)
        model_groups = [(packed, logits, locate)]
    else:
        paths = (os.environ["CASMI_MODEL"].split(",") if "CASMI_MODEL" in os.environ
                 else [Path(os.environ.get("CASMI_MODEL_DIR", MODEL_DIR)) / f for f in MODEL_FILES])
        nets = [fpmodel.load(Path(p), device) for p in paths]
        q_fine = {False: q_spectra}
        for net in nets:
            if getattr(net, "fine", False) and True not in q_fine:
                q_fine[True] = fpmodel.query_spectra(queries, fine=True)
        model_groups = []  # one (pool target fingerprints, mean logits) per target fingerprint file
        for fp_file in dict.fromkeys(net.fp_file for net in nets):
            group = [net for net in nets if net.fp_file == fp_file]
            g_logits = np.mean([fpmodel.predict_logits(net, q_fine[getattr(net, "fine", False)], device)
                                for net in group], axis=0)
            pool_dir = (cache / "pool_fp.npy").resolve().parent  # extra pool arrays beside pool_fp.npy
            model_groups.append((fps if fp_file == "pool_fp.npy" else np.load(pool_dir / fp_file),
                                 g_logits))

    for mol, rows, target, lo, hi, cand in windows:
        feats = (window_features(cand, rows, fps, masses, target, analog_pool, analog_cos, model_groups)
                 if len(cand) else np.zeros((0, len(FEATURES)), np.float32))
        yield mol, target, lo, hi, cand, feats


def predict(queries: pd.DataFrame, cache: Path) -> dict[str, list[str]]:
    pool = pd.read_parquet(cache / "pool.parquet", columns=["key14", "mass"])
    keys, masses = pool.key14.to_numpy(), pool.mass.to_numpy()
    order = np.argsort(masses, kind="stable")
    ranker = gbdt.load(Path(os.environ.get("CASMI_RANKER", DEFAULT_RANKER))) if USE_RANKER else None
    preds = {}
    for mol, target, lo, hi, cand, feats in candidate_features(queries, cache):
        if len(cand):
            score = gbdt.predict(ranker, feats) if ranker is not None else feats[:, FUSED].astype(np.float64)
            score = score - 1e-6 * np.abs(masses[cand] - target)  # tie-break by mass error
            cand = cand[np.argsort(-score, kind="stable")]
        ranked = list(keys[cand[:25]])
        if len(ranked) < 25:  # nearest-mass fill
            near = order[max(0, lo - 25):hi + 25]
            near = near[np.argsort(np.abs(masses[near] - target))]
            ranked += [k for k in keys[near] if k not in set(ranked)][: 25 - len(ranked)]
        preds[mol] = ranked
    return preds
