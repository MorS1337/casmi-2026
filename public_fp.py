"""Frozen public FPNet0 spectral-score adapter (label-blind, opt-in).

Scores spectra with the frozen public ``casmi.fpnet`` FPNet0 checkpoint exactly as the frozen
fpnet0 A/B exporter does: native ``prep_peaks``/``collate``/``load_model``, one individual spectrum
per row (``n_merged=1``), float32, no autocast, fixed batch 8, seed 0, one thread. A candidate score
is ``bits(candidate) · Σ_spectra logits`` where ``bits`` is ``raw_fingerprint(exact SMILES)``
projected onto the frozen informative raw-bit coordinates and packed; the zero padding of the packed
vector is trimmed to the logits width when it is unpacked.

Enabled only through the environment::

    CASMI_PUBLIC_FP_ROOT   directory holding ``fpnet_0.pt`` and ``code/`` (the native casmi package)
    CASMI_PUBLIC_FP_BITS   full path to ``v2pool/fp_bits.npy``; its directory must also hold
                           ``pool_meta.parquet`` and ``pool_fp.npy`` for the exact-SMILES parity check
Optional::

    CASMI_PUBLIC_FP_DEVICE  cpu | mps | cuda   (default: mps if available else cpu)

Both required variables absent -> disabled (callers keep their own model). Partial or malformed
configuration, SHA mismatches, invalid fingerprints, known-adduct/polarity disagreement, unknown
ionization modes and non-finite logits are fatal: there is no silent fallback. Adducts outside the
native vocabulary keep the native ``<unk>`` index. No labels, quality metrics, training or checkpoint
updates are read or written.

The same helpers back ``artifacts/fpnet0_retrieval_ab_20261010/export_public.py`` so the exporter and
the production adapter share one native preprocessing convention.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT_ENV = "CASMI_PUBLIC_FP_ROOT"
BITS_ENV = "CASMI_PUBLIC_FP_BITS"
DEVICE_ENV = "CASMI_PUBLIC_FP_DEVICE"

MODEL_FILE = "fpnet_0.pt"
CODE_SUBDIR = "code"
POOL_META_FILE = "pool_meta.parquet"
POOL_FP_FILE = "pool_fp.npy"
MODEL_SHA256 = "edccf479a2a2e53461a06bc5e1aee4341b22abb32302c4f6d2c45281000d742a"
BITS_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"
BATCH_SIZE = 8
SEED = 0
N_MERGED = 1


class FrozenContractError(RuntimeError):
    """A frozen input or configuration violates the public adapter contract."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise FrozenContractError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_device(requested: str | None = None) -> str:
    if requested is None:
        return "mps" if torch.backends.mps.is_available() else "cpu"
    require(requested in ("cpu", "mps", "cuda"), f"unknown device {requested!r}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise FrozenContractError("--device cuda requested but CUDA is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise FrozenContractError("--device mps requested but MPS is unavailable")
    return requested


def collapse_ce(ce_ev) -> tuple[float, float]:
    """Reduce a recorded collision-energy field to one finite scalar + known flag.

    Same convention as the existing native fpnet cache probe: a missing/empty or
    non-finite CE set is "unknown" (0.0, flag 0); otherwise the mean of the finite
    absolute values is used. The spectrum itself stays a single row (n_merged=1).
    """
    if ce_ev is None:
        return 0.0, 0.0
    ce = np.abs(np.asarray(ce_ev, dtype=np.float64)).ravel()
    ok = ce.size > 0 and bool(np.isfinite(ce).all())
    return (float(ce.mean()), 1.0) if ok else (0.0, 0.0)


def verify_frozen(model_path: Path, bits_path: Path) -> tuple[str, str]:
    """SHA-check the frozen checkpoint and informative-bit map; returns both digests."""
    require(Path(model_path).is_file(), f"checkpoint missing: {model_path}")
    require(Path(bits_path).is_file(), f"bit map missing: {bits_path}")
    model_sha = sha256_file(model_path)
    require(model_sha == MODEL_SHA256, f"checkpoint sha mismatch: {model_sha} != {MODEL_SHA256}")
    bits_sha = sha256_file(bits_path)
    require(bits_sha == BITS_SHA256, f"bit map sha mismatch: {bits_sha} != {BITS_SHA256}")
    return model_sha, bits_sha


def load_native(root: Path):
    """Import the native ``casmi`` package from ``<root>/code`` (prep_peaks / collate / load_model)."""
    root = Path(root)
    require(root.is_dir(), f"public root not found: {root}")
    code = root / CODE_SUBDIR
    require(code.is_dir(), f"native casmi code not found: {code}")
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    from casmi import chem, fpnet  # noqa: E402  (import after sys.path setup)
    for module in (chem, fpnet):
        require(Path(module.__file__).resolve() == (code / "casmi" / f"{module.__name__.split('.')[-1]}.py").resolve(),
                f"native module resolved outside requested public root: {module.__name__}")

    return chem, fpnet


def load_bits(path: Path, chem=None) -> np.ndarray:
    """Informative raw-bit coordinates as int64; with ``chem`` also checks the raw-bit range."""
    require(Path(path).is_file(), f"bit map missing: {path}")
    bits = np.load(path, allow_pickle=False)
    require(bits.ndim == 1 and bits.dtype.kind in "iu", "fp_bits must be a 1-D integer array")
    bits = bits.astype(np.int64)
    if chem is not None:
        require(int(bits.min()) >= 0 and int(bits.max()) < chem.FP_RAW_BITS,
                "fp_bits contains an out-of-range raw fingerprint coordinate")
    return bits


def load_model(model_path: Path, bits: np.ndarray, fpnet, device: str):
    """Strict FP32 eval load; the model width must equal the informative-bit count."""
    require(Path(model_path).is_file(), f"checkpoint missing: {model_path}")
    model = fpnet.load_model(str(model_path), device=device).float().eval()
    n_bits = int(bits.shape[0])
    require(int(model.nbits) == n_bits, f"model nbits {model.nbits} != bit map {n_bits}")
    return model


def spectrum_items(queries: pd.DataFrame, chem, fpnet) -> list[dict]:
    """Native per-spectrum model inputs: individual rows, n_merged=1, adduct/mode agreement.

    Mode comes from the declared ionization_mode (positive/negative -> +1/-1, else fatal). For adducts
    the native vocabulary knows, its polarity must agree; an unknown adduct keeps the native ``<unk>``
    index with the valid declared mode (chem.adduct_index), never a failure we invent here.
    """
    spectrum_ids = queries["spectrum_id"].astype(str).to_numpy()
    items = []
    for i in range(len(queries)):
        row = queries.iloc[i]
        prec = float(row["precursor_mz"])
        require(np.isfinite(prec), f"non-finite precursor m/z for {spectrum_ids[i]}")
        mz, it = fpnet.prep_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], prec)
        require(np.isfinite(mz).all() and np.isfinite(it).all(),
                f"non-finite peaks for {spectrum_ids[i]}")
        adduct = str(row["adduct"])
        mode = {"positive": 1, "negative": -1}.get(str(row["ionization_mode"]))
        require(mode is not None, f"unknown ionization_mode for {spectrum_ids[i]}")
        if adduct in chem.ADDUCTS:
            polarity = chem.ADDUCTS[adduct][3]
            require(polarity in (-1, 1), f"unknown polarity for adduct {adduct!r}")
            require(polarity == mode, f"adduct/polarity disagreement for {spectrum_ids[i]}")
        ce, ce_known = collapse_ce(row["collision_energy_ev"])
        items.append(dict(mz=mz, it=it, prec=prec, adduct_ix=chem.adduct_index(adduct),
                          ce=ce, ce_known=ce_known, n_merged=N_MERGED, mode=float(mode)))
    return items


@torch.inference_mode()
def predict_logits(items: list[dict], model, fpnet, device: str,
                    batch: int = BATCH_SIZE) -> np.ndarray:
    """(n, model.nbits) float32 native logits; individual rows, no autocast, fixed batch."""
    n_bits = int(model.nbits)
    parts: list[np.ndarray] = []
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        for s in range(0, len(items), batch):
            args_batch = fpnet.collate(items[s:s + batch], device)
            out = model(*args_batch)[0]
            parts.append(out.detach().to("cpu", dtype=torch.float32).numpy())
    logits = np.concatenate(parts, axis=0) if parts else np.zeros((0, n_bits), np.float32)
    require(logits.shape == (len(items), n_bits),
            f"logits shape {logits.shape} != ({len(items)}, {n_bits})")
    require(logits.dtype == np.float32, "logits must be float32")
    require(bool(np.isfinite(logits).all()), "non-finite logits produced")
    return logits


def pack_fingerprints(smiles, chem, bits: np.ndarray) -> np.ndarray:
    """Packed uint8 candidate bits ``(len(smiles), ceil(len(bits)/8))`` from native raw fingerprints."""
    n_bytes = (len(bits) + 7) // 8
    packed = np.empty((len(smiles), n_bytes), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        fp = chem.raw_fingerprint(str(smi))
        require(fp is not None, f"invalid fingerprint for candidate row {i}: {smi!r}")
        require(len(fp) == chem.FP_RAW_BITS, f"raw fingerprint width {len(fp)} != {chem.FP_RAW_BITS}")
        packed[i] = np.packbits(fp[bits])
    return packed


def parity_report(cand_smiles, packed: np.ndarray, meta_path: Path, fp_path: Path) -> dict:
    """Exact-SMILES bitwise parity of packed candidate bits against the public pool fingerprints.

    All selected candidate rows are retained; rows whose exact SMILES is absent from the public pool
    are counted, never dropped or narrowed to an intersection.
    """
    n_bytes = packed.shape[1]
    pool_meta = pd.read_parquet(Path(meta_path), columns=["smiles"])
    pool_fp = np.load(Path(fp_path), mmap_mode="r")
    require(pool_fp.ndim == 2 and pool_fp.shape == (len(pool_meta), n_bytes),
            f"pool_fp shape {pool_fp.shape} != ({len(pool_meta)}, {n_bytes})")
    wanted = set(map(str, cand_smiles))
    meta_smiles = pool_meta["smiles"].astype(str)
    ref_rows = np.nonzero(meta_smiles.isin(wanted).to_numpy())[0]
    by_smiles: dict[str, list[int]] = {}
    for row_i in ref_rows:
        by_smiles.setdefault(meta_smiles.iat[row_i], []).append(int(row_i))

    compared_rows = compared_refs = mismatches = 0
    for i, smiles in enumerate(cand_smiles):
        rows = by_smiles.get(str(smiles))
        if not rows:
            continue
        compared_rows += 1
        for ref_i in rows:
            compared_refs += 1
            if not np.array_equal(packed[i], np.asarray(pool_fp[ref_i])):
                mismatches += 1
    require(mismatches == 0,
            f"fingerprint parity mismatch vs public pool_fp.npy: {mismatches} rows")
    return {
        "reference": str(fp_path),
        "match": "exact SMILES (never key14 alone)",
        "compared_candidate_rows": int(compared_rows),
        "compared_reference_rows": int(compared_refs),
        "mismatch_count": int(mismatches),
        "candidates_absent_from_public_pool": int(len(cand_smiles) - compared_rows),
        "pool_meta_rows": int(len(pool_meta)),
    }


class PublicFP:
    """Frozen public FPNet0 scorer: native logits + exact-SMILES candidate bit parity."""

    def __init__(self, root: Path, bits_path: Path, device: str | None = None):
        self.root = Path(root)
        self.bits_path = Path(bits_path)
        self.model_sha, self.bits_sha = verify_frozen(self.root / MODEL_FILE, self.bits_path)
        self.chem, self.fpnet = load_native(self.root)
        self.bits = load_bits(self.bits_path, self.chem)
        self.n_bits = int(self.bits.shape[0])
        self.n_bytes = (self.n_bits + 7) // 8
        self.device = resolve_device(device)
        self.model = load_model(self.root / MODEL_FILE, self.bits, self.fpnet, self.device)

    def logits(self, queries: pd.DataFrame) -> np.ndarray:
        """Per-individual-spectrum native logits in query row order, deterministic seed/thread."""
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        return predict_logits(spectrum_items(queries, self.chem, self.fpnet),
                              self.model, self.fpnet, self.device)

    def pack(self, smiles) -> np.ndarray:
        return pack_fingerprints(smiles, self.chem, self.bits)

    def parity(self, smiles, packed: np.ndarray) -> dict:
        """Parity against the ``pool_meta.parquet``/``pool_fp.npy`` siblings of the bit map."""
        parent = self.bits_path.parent
        return parity_report(smiles, packed, parent / POOL_META_FILE, parent / POOL_FP_FILE)

    def group(self, queries: pd.DataFrame, pool_smiles, union: np.ndarray):
        """Compact public spectral-score group for the selected query-window union.

        Returns ``(packed, logits, locate, receipt)``: packed exact-SMILES candidate bits for the
        union rows only, per-spectrum logits, a global-pool-index -> packed-row map (-1 when absent)
        for ``solution.window_features``, and label-blind execution metadata for the run log.
        """
        pool_smiles = np.asarray(pool_smiles)
        smiles = pool_smiles[union]
        packed = self.pack(smiles)
        logits = self.logits(queries)
        parity = self.parity(smiles, packed)
        locate = np.full(len(pool_smiles), -1, dtype=np.int64)
        locate[union] = np.arange(len(union))
        receipt = {
            "public_fp": "frozen casmi.fpnet FPNet0 (native prep_peaks/collate/load_model)",
            "root": str(self.root),
            "checkpoint": MODEL_FILE,
            "checkpoint_sha256": self.model_sha,
            "fp_bits": str(self.bits_path),
            "fp_bits_sha256": self.bits_sha,
            "device": self.device,
            "dtype": "float32",
            "autocast": False,
            "batch_size": BATCH_SIZE,
            "threads": int(torch.get_num_threads()),
            "seed": SEED,
            "n_merged": N_MERGED,
            "n_spectra": int(len(queries)),
            "logits_shape": list(logits.shape),
            "n_bits": self.n_bits,
            "n_bytes": self.n_bytes,
            "candidate_rows_packed": int(len(union)),
            "parity": parity,
        }
        return packed, logits, locate, receipt


def from_env(device: str | None = None) -> PublicFP | None:
    """Adapter built from ``CASMI_PUBLIC_FP_*``; None when both required variables are absent."""
    root = os.environ.get(ROOT_ENV)
    bits = os.environ.get(BITS_ENV)
    if root is None and bits is None:
        return None
    require(bool(root) and bool(bits), f"{ROOT_ENV} and {BITS_ENV} must be set together")
    return PublicFP(Path(root), Path(bits), device if device is not None else os.environ.get(DEVICE_ENV))
