"""Spectrum->fingerprint transformer trainer (hypothesis 1: stronger spectrum->fingerprint).

Trains a peak-token transformer on the competition TRAIN spectra (the same data the deployed
fpnet_full1 saw) to predict the pool fingerprint space (Morgan r2 2048 by default), with either a
plain BCE or an optional BCE + hard-negative ranking objective (--ranking-weight). Molecular
retrieval evaluation is NOT performed here: the authoritative metric-grouped evaluator lives in
kaggle/fp_transformer_eval.py and runs its CLI on the saved checkpoint.

Design notes
------------
* Features: peak tokens (7 physical features: clipped m/z / PPM_HIGH, log-intensity, two fixed m/z
  sinusoid pairs, precursor m/z / PPM_HIGH), adduct and ionization-mode embeddings. This
  architecture has no CE or instrument embedding.
* Mass encoding (--mass-encoding, default `legacy`): the opt-in `fourier` branch adds a
  zero-initialised projection (Linear(128, d_model, bias=False)) of 128 fixed sin/cos features of
  the very same clipped physical m/z already carried by feature 0, at 64 logarithmically spaced
  periods from 0.01 to 1000 Da. Periods, angle rule and projection are fixed constants recorded in
  the checkpoint config and the training report. Because the new branch starts at exactly zero and
  construction does not consume RNG, a legacy checkpoint upgraded to `fourier` produces identical
  initial outputs and stays comparable to a paired legacy run under the same seed.
* Multi-view recipe (--views-per-molecule, --view-objective; default single-view): with
  --views-per-molecule 2 the trainer groups eligible TRAIN rows by (metric identity, exact
  normalized SMILES), samples two distinct rows per group, and keeps BOTH objectives on the same
  seeded row stream (a SHA256 digest of the flattened row indices proves identical observations
  and order). 'per-spectrum' applies the existing BCE+ranking to both view logits independently;
  'mean-logits' averages the pair's RAW logits before the very same BCE+ranking. The shared
  ranking window is the median of the pair's adduct-corrected neutral masses, so mass-window
  selection is not a second between-arm factor. Singleton groups are excluded identically in both
  objectives (never repeated as a fake second view), and both arms run exactly --batch-size
  encoder observations per update.
* Targets: the row's own fingerprint (offset 0), i.e. 2048-bit Morgan radius 2 by default or the
  pipeline informative bits with --space pipeline10226, computed from normalized_smiles.
* Split: the conservative metric-identity split owned by kaggle/fp_transformer_eval.py. One metric
  identity (tautomer-canonical InChIKey14) never spans train and validation. Because a run may load
  only a prefix of the eligible rows (--limit), the partition of the loaded rows is resolved against
  the full eligible-corpus audit (metadata_inventory) so a metric group observed only partially
  cannot be classified from incomplete evidence. Validation spectra are never trained on.
* Ranking term (--ranking-weight, default 0 = pure BCE): for each truth the candidates are the same
  adduct-corrected mass window the evaluator uses (--rank-ppm), every metric-equivalent candidate of
  that truth is removed, and the hardest up to --n-neg of the remaining candidates are ranked
  against the row's own fingerprint with a cross-entropy whose positive slot is the truth. The
  candidate score uses the differentiable version of fp_transformer_eval.score_candidates
  (--rank-score, default `logit` = raw f.logits as in fpmodel.py; `cosine` available).
  That is the TRAINING OBJECTIVE: inference scoring is selected separately on development.
  Mining is detached; only the truth's mass window is unpacked, with a bounded cache keyed
  by identity and observed neutral mass (--rank-cache).
* Checkpoints record identities seen in actual updates plus ancestor exclusions. For legacy
  checkpoints without an identity manifest, ancestry is reconstructed conservatively from
  the full original eligible corpus, not asserted to be an exact update log.

Usage (local smoke test):
    python kaggle/fp_transformer_train.py --smoke
Usage (Kaggle GPU):
    python kaggle/fp_transformer_train.py --out-dir /kaggle/working --epochs 6 --device cuda
Usage (bounded BCE/ranking arm comparison):
    python kaggle/fp_transformer_train.py --limit 20000 --max-steps 32 --ranking-weight 0.5
Usage (mass-encoding experiment; shared seed/dropout/batch order with the legacy arm):
    python kaggle/fp_transformer_train.py --init-from <legacy.pt> --mass-encoding fourier --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / 'cache/pool.parquet'
POOL_FP = ROOT / 'cache/pool_fp.npy'
NBITS = 2048
MAX_PEAKS = 128
PEAK_SELECTION_POLICY = 'intensity-desc-mz-asc__tokens-mz-asc-intensity-desc/v1'
PPM_LOW, PPM_HIGH = 0.0, 1500.0
INPUT_FEATURES = 7
# Peak m/z encoding. `legacy` is the 7-feature input projection every deployed checkpoint uses;
# `fourier` is the opt-in experiment (fixed log-spaced periods, sine+cosine features).
MASS_ENCODINGS = ('legacy', 'fourier')
MASS_ENCODER_PERIODS = 64
MASS_ENCODER_PERIOD_LOW, MASS_ENCODER_PERIOD_HIGH = 0.01, 1000.0
MASS_ENCODER_FEATURES = 2 * MASS_ENCODER_PERIODS
ARCH = {'d_model': 256, 'layers': 6, 'heads': 8}
# Ranking objective score rule: raw f.logits by default, as in fpmodel.py. This is the training
# objective only; the deployed/evaluator score rule is selected separately on the development split.
RANK_SCORE_RULES = ('logit', 'cosine')
# Opt-in paired multi-view recipe. The default (1 view, per-spectrum) is the previous trainer
# behavior, unchanged; views2 keeps both objectives on one seeded row stream.
VIEWS_PER_MOLECULE = (1, 2)
VIEW_OBJECTIVES = ('per-spectrum', 'mean-logits')
# Pair grouping key: exact normalized SMILES inside a metric identity, so two rows are only ever
# averaged when they carry the same fingerprint target (tautomer aliases stay in separate groups).
GROUP_POLICY = '(metric_key, row normalized_smiles)'
WINDOW_POLICY = ('median of the adduct-corrected neutral masses of the chosen pair, reused by both '
                 'view losses (per-spectrum) or the single mean-logit loss')
SCHEMA_REPORT = 'fp-transformer-training/2'
# Source hash captured at import time, so downstream reports pin the trainer that actually ran.
loaded_source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------- data ---------

def canonical_key(smiles: str) -> str:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ''
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


_MORGAN_CACHE: dict[str, np.ndarray | None] = {}
_PIPELINE_CACHE: dict[str, np.ndarray | None] = {}
_PIPELINE_STATE: dict = {'sel': None, 'chem': None}


def pipeline_bits(smiles: str):
    """The pipeline's informative-bit fingerprint: chem.raw_fingerprint(smiles)[fp_bits].

    Requires the engine package (casmi.chem) and fp_bits.npy to be importable/mounted; both come
    from the public engine datasets. Cached per canonical structure.
    """
    import importlib
    import sys
    if _PIPELINE_STATE['sel'] is None:
        candidates = sorted(Path('/kaggle/input').glob('**/fp_bits.npy'))
        if not candidates:
            raise FileNotFoundError('fp_bits.npy not mounted')
        _PIPELINE_STATE['sel'] = np.load(candidates[0])
        roots = [p for p in Path('/kaggle/input').glob('**/code') if (p / 'casmi' / 'chem.py').is_file()]
        if not roots:
            raise FileNotFoundError('casmi/chem.py not mounted')
        sys.path.insert(0, str(roots[0]))
        _PIPELINE_STATE['chem'] = importlib.import_module('casmi.chem')
    key = canonical_key(smiles)
    if not key:
        return None
    if key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[key]
    raw = _PIPELINE_STATE['chem'].raw_fingerprint(key)
    bits = None if raw is None else raw[_PIPELINE_STATE['sel']].astype(np.float32)
    _PIPELINE_CACHE[key] = bits
    return bits


def target_bits(smiles: str, space: str):
    return pipeline_bits(smiles) if space == 'pipeline10226' else morgan_bits(smiles)


def morgan_bits(smiles: str, nbits: int = NBITS, radius: int = 2):
    """2048-bit Morgan radius-2 target, cached per canonical structure (bit-exact with the pool)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    key = canonical_key(smiles)
    if not key:
        return None
    if key in _MORGAN_CACHE:
        return _MORGAN_CACHE[key]
    mol = Chem.MolFromSmiles(key)
    if mol is None:
        _MORGAN_CACHE[key] = None
        return None
    vec = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    bits = np.array([int(b) for b in vec.ToBitString()], dtype=np.float32)
    _MORGAN_CACHE[key] = bits
    return bits


def find_train_parquet(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    local = ROOT / 'train.parquet'
    if local.is_file():
        return local
    mounts = sorted(Path('/kaggle/input').glob('**/train.parquet'))
    if not mounts:
        raise FileNotFoundError('train.parquet not found (pass --train-parquet)')
    return mounts[0]


def load_rows(train_path: Path, limit: int | None, instrument: str, modes: tuple[str, ...],
              adducts: tuple[str, ...]):
    """Stream the competition train file and keep the test-relevant instrument/adduct rows."""
    pf = pq.ParquetFile(train_path)
    cols = ['normalized_smiles', 'ionization_mode', 'instrument_type', 'adduct', 'precursor_mz',
            'ms2_mzs', 'ms2_normalized_intensities', 'num_peaks']
    kept = []
    for batch in pf.iter_batches(batch_size=100000, columns=cols):
        data = batch.to_pydict()
        for i in range(batch.num_rows):
            if data['instrument_type'][i] != instrument:
                continue
            if data['ionization_mode'][i] not in modes or data['adduct'][i] not in adducts:
                continue
            mz = data['ms2_mzs'][i]
            it = data['ms2_normalized_intensities'][i]
            if not mz or len(mz) < 2:
                continue
            kept.append({
                'smiles': data['normalized_smiles'][i],
                'precursor_mz': float(data['precursor_mz'][i]),
                'adduct': data['adduct'][i],
                'mode': data['ionization_mode'][i],
                'mz': np.asarray(mz, np.float32),
                'it': np.asarray(it, np.float32),
            })
            if limit and len(kept) >= limit:
                return kept
    return kept


def featurize(row, np_module=np):
    """Top-intensity peaks with the fixed 7 physical features; returns (feats, intensity) arrays.

    The peak tensor is identical under both mass encodings: `--mass-encoding` selects an
    architecture branch inside SpectrumFpNet, never a different featurization.
    Cutoff ties use lower m/z, matching deployed own-model inference. Tokens use
    m/z then descending intensity, so even duplicate-m/z inputs are permutation invariant.
    """
    mz, it = row['mz'], row['it']
    if len(mz) > MAX_PEAKS:
        idx = np_module.lexsort((mz, -it))[:MAX_PEAKS]
        mz, it = mz[idx], it[idx]
    order = np_module.lexsort((-it, mz))
    mz, it = mz[order], it[order]
    mz = np_module.clip(mz, PPM_LOW, PPM_HIGH)
    feats = np_module.stack([
        mz / PPM_HIGH,
        np_module.log1p(it),
        np_module.sin(mz * 0.02),
        np_module.cos(mz * 0.02),
        np_module.sin(mz * 0.005),
        np_module.cos(mz * 0.005),
        row['precursor_mz'] / PPM_HIGH * np_module.ones_like(mz),
    ], axis=1).astype(np_module.float32)
    return feats, it.astype(np_module.float32)


# -------------------------------------------------------------------------------------- model ---------

def mass_encoder_report(encoding: str) -> dict:
    """The exact fixed settings of a peak m/z encoding, as recorded in configs and reports.

    Recording the parameters (not only the name) is what makes an old checkpoint reproducible: a
    warm start refuses a fourier checkpoint whose recorded parameters differ from these constants.
    """
    if encoding == 'legacy':
        return {'version': 'mass-encoder/legacy-v1', 'encoding': 'legacy', 'features': INPUT_FEATURES}
    if encoding != 'fourier':
        raise ValueError(f'Unknown mass encoding: {encoding!r}')
    return {'version': 'mass-encoder/fourier-log64-v1',
            'encoding': 'fourier',
            'features': MASS_ENCODER_FEATURES,
            'periods': MASS_ENCODER_PERIODS,
            'period_low': MASS_ENCODER_PERIOD_LOW,
            'period_high': MASS_ENCODER_PERIOD_HIGH,
            'spacing': 'torch.logspace(log10(period_low), log10(period_high), periods)',
            'angle': '2*pi*mz/period',
            'mz_source': 'feats[..., 0] * PPM_HIGH (the clipped m/z featurize already produced)',
            'projection': f'Linear({MASS_ENCODER_FEATURES}, d_model, bias=False), zero-initialised, '
                          'added to the input projection'}


def mass_encoder_periods() -> torch.Tensor:
    """The fixed logarithmically spaced periods (Da), ascending from 0.01 to 1000."""
    return torch.logspace(math.log10(MASS_ENCODER_PERIOD_LOW), math.log10(MASS_ENCODER_PERIOD_HIGH),
                          MASS_ENCODER_PERIODS)


def fourier_mz_features(feats: torch.Tensor, angular_frequency: torch.Tensor) -> torch.Tensor:
    """sin/cos of the physical m/z already stored in feats[..., 0], one pair per fixed period.

    Padded token rows carry zeros, hence m/z 0 and a constant encoding; they are key-masked out of
    attention, so this cannot leak into the pooled representation.
    """
    mz = feats[..., 0] * PPM_HIGH
    angles = mz.unsqueeze(-1) * angular_frequency
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class SpectrumFpNet(nn.Module):
    """Peak-token transformer with a multi-label fingerprint head.

    `mass_encoding` is part of the architecture: 'legacy' (default) is the 7-feature input
    projection and is bitwise-compatible with every deployed checkpoint, 'fourier' additionally
    projects the fixed sin/cos encoding of the same physical m/z. The extra projection is
    zero-initialised and its construction preserves the RNG state, so a legacy checkpoint upgraded
    to 'fourier' starts with identical outputs and paired runs keep the same dropout/batch order.
    """

    def __init__(self, d_model=256, layers=6, heads=8, dropout=0.1, nbits=NBITS, adducts=18,
                 mass_encoding='legacy'):
        super().__init__()
        if mass_encoding not in MASS_ENCODINGS:
            raise ValueError(f'Unknown mass encoding: {mass_encoding!r}')
        self.mass_encoding = mass_encoding
        self.inp = nn.Linear(INPUT_FEATURES, d_model)
        encoder = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=4 * d_model,
                                             dropout=dropout, batch_first=True, activation='gelu',
                                             norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder, num_layers=layers)
        self.adduct = nn.Embedding(adducts, d_model)
        self.mode = nn.Embedding(2, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                  nn.Linear(d_model, nbits))
        if mass_encoding == 'fourier':
            # Zero branch, built without touching the global RNG: the legacy modules above already
            # consumed exactly the same stream as in a pure legacy run, and dropout masks, batch
            # order and any other seeded draw stay identical between the paired arms.
            with torch.random.fork_rng(devices=[]):
                self.mass = nn.Linear(MASS_ENCODER_FEATURES, d_model, bias=False)
            nn.init.zeros_(self.mass.weight)
            # Non-persistent: derived from the constants above, so it cannot drift or be loaded.
            self.register_buffer('mass_angular_frequency', 2 * math.pi / mass_encoder_periods(),
                                 persistent=False)
        else:
            self.mass = None

    def forward(self, feats, mask, adduct_idx, mode_idx):
        x = self.inp(feats)
        if self.mass is not None:
            x = x + self.mass(fourier_mz_features(feats, self.mass_angular_frequency))
        x = x + self.adduct(adduct_idx).unsqueeze(1) + self.mode(mode_idx).unsqueeze(1)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        pad = torch.cat([torch.zeros(mask.shape[0], 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=pad)
        pooled = self.norm(x[:, 0])
        return self.head(pooled)


# -------------------------------------------------------------------------- shared contract ---------

if __package__:                     # imported as kaggle.fp_transformer_train
    from . import fp_transformer_eval as shared
else:                               # executed as a script from the kaggle directory
    import fp_transformer_eval as shared

IDENTITY_CACHE = shared.IDENTITY_CACHE


def ranking_scores(logits, bits, method: str):
    """Differentiable torch form of the shared candidate score rules used by the objective."""
    if method == 'logit':
        return bits @ logits
    if method == 'cosine':
        probability = torch.sigmoid(logits)
        denominator = torch.clamp(bits.norm(dim=1) * probability.norm(), min=1e-12)
        return (bits @ probability) / denominator
    raise SystemExit(f'unknown ranking score rule {method!r}')




# --------------------------------------------------------------------------------------- split ---------

def partition_rows(rows, train_path: Path, identity_cache: str):
    """Attach metric identities (shared `split_rows`) and assign each loaded row to a partition.

    The partition comes from the complete eligible-corpus audit (the evaluator's authority), not from
    the loaded prefix: under --limit a metric group can be observed only partially, and its full
    ancestry decides whether it may be trained on.
    """
    _, info = shared.split_rows(rows)       # sets row['canonical_key'], row['metric_key']
    groups, training_keys, audit = shared.metadata_inventory(train_path, identity_cache, 4)
    partition = {key: ('train' if key in training_keys else shared.holdout_partition(key))
                 for key in groups}
    buckets = {'train': [], 'development': [], 'test': []}
    unclassified = 0
    for row in rows:
        part = partition.get(row.get('metric_key') or '')
        if part is None:
            unclassified += 1
            continue
        buckets[part].append(row)
    if unclassified:
        print(f'{unclassified} loaded rows have no audited metric identity and are excluded', flush=True)
    return buckets, {'metric_split_policy': info['policy'], 'audit': audit,
                     'rows_missing_from_audit': unclassified}, training_keys


def split_of(smiles: str, holdout_fraction: float = 0.1) -> str:
    """Legacy canonical-SMILES hash split, still used by the frozen deployed-eval scripts."""
    key = canonical_key(smiles)
    if not key:
        return 'drop'
    digest = hashlib.sha256(key.encode()).hexdigest()
    return 'holdout' if (int(digest[:8], 16) % 1000) < int(holdout_fraction * 1000) else 'train'


# ------------------------------------------------------------------------- warm start / checkpoint ---

def validate_warmstart(config: dict, nbits: int, space: str, adduct_vocab: dict,
                       mass_encoding: str = 'legacy') -> None:
    """Refuse a warm start whose fingerprint space, adduct or mass encoding differs from this run.

    A missing `mass_encoding` means legacy (every checkpoint written before the experiment), so
    legacy -> legacy is unchanged. Legacy -> fourier is the supported upgrade; the reverse
    downgrade is refused instead of silently dropping the trained zero branch.
    """
    problems = []
    if config.get('nbits', nbits) != nbits:
        problems.append(f"nbits {config.get('nbits')} != {nbits}")
    if config.get('space', space) != space:
        problems.append(f"space {config.get('space')!r} != {space!r}")
    for key, expected in ARCH.items():
        if config.get(key, expected) != expected:
            problems.append(f'{key} {config.get(key)} != {expected}')
    if config.get('max_peaks', MAX_PEAKS) != MAX_PEAKS:
        problems.append(f"max_peaks {config.get('max_peaks')} != {MAX_PEAKS}")
    previous_adducts = config.get('adduct_vocab')
    if previous_adducts != adduct_vocab:
        problems.append(f'adduct vocab {previous_adducts!r} != {adduct_vocab!r}')
    previous_encoding = config.get('mass_encoding', 'legacy')
    if previous_encoding not in MASS_ENCODINGS:
        problems.append(f'unknown checkpoint mass encoding {previous_encoding!r}')
    elif previous_encoding == 'fourier' and mass_encoding == 'legacy':
        problems.append('fourier -> legacy mass-encoding downgrade is not supported')
    elif previous_encoding == 'fourier':
        recorded = config.get('mass_encoder')
        if recorded != mass_encoder_report('fourier'):
            problems.append(f'fourier encoder parameters {recorded!r} != '
                            f'{mass_encoder_report("fourier")!r}')
    if problems:
        raise SystemExit('incompatible warm-start checkpoint: ' + '; '.join(problems))


def mass_encoder_keys(model: 'SpectrumFpNet') -> set[str]:
    """Checkpoint keys owned by the opt-in Fourier branch (absent from every legacy checkpoint)."""
    return set() if model.mass is None else {f'mass.{key}' for key in model.mass.state_dict()}


def load_warmstart_state(model: 'SpectrumFpNet', state_dict: dict, source_encoding: str,
                         target_encoding: str) -> list[str]:
    """Load a warm-start state strictly; returns the keys of the zero branch left at init.

    Only a legacy -> fourier upgrade may omit keys, and exactly the Fourier branch keys: anything
    else missing or unexpected raises before a single weight is copied, so no parameter can be
    silently ignored or partially initialised. Every other combination is a strict load.
    """
    for encoding in (source_encoding, target_encoding):
        if encoding not in MASS_ENCODINGS:
            raise SystemExit(f'unknown mass encoding {encoding!r}')
    if source_encoding == 'fourier' and target_encoding == 'legacy':
        raise SystemExit('fourier -> legacy warm start is not supported')
    expected = set(model.state_dict())
    added: list[str] = []
    state_dict = dict(state_dict)
    if source_encoding == 'legacy' and target_encoding == 'fourier':
        new_keys = sorted(mass_encoder_keys(model))
        missing = sorted(expected - set(state_dict))
        unexpected = sorted(set(state_dict) - expected)
        if missing != new_keys or unexpected:
            raise SystemExit('legacy -> fourier warm start must add exactly the zero branch '
                             f'{new_keys}: missing {missing}, unexpected {unexpected}')
        initial = model.state_dict()
        state_dict.update({key: initial[key] for key in missing})
        added = missing
    model.load_state_dict(state_dict, strict=True)
    return added


# ------------------------------------------------------------------ mass-window hard negatives -------

class MassWindowCache:
    """Bounded mass-window cache; identity filtering happens after score ordering."""

    def __init__(self, pool, ppm: float, capacity: int):
        self.pool = pool
        self.ppm = ppm
        self.capacity = max(1, capacity)
        self.entries: OrderedDict[float, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.candidates = 0

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, neutral_mass: float) -> np.ndarray:
        cache_key = float(neutral_mass)
        entry = self.entries.get(cache_key)
        if entry is not None:
            self.hits += 1
            self.entries.move_to_end(cache_key)
            return entry
        self.misses += 1
        entry = np.asarray(self.pool.window(neutral_mass, self.ppm), dtype=np.int64)
        self.entries[cache_key] = entry
        self.candidates += int(entry.size)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return entry


def select_hard_negatives(pool, indices, order, truth_key, n_neg,
                          same_formula_negatives=0, truth_formula=None):
    """Select distinct negative identities; optional formula quotas backfill by score."""
    if not 0 <= same_formula_negatives <= n_neg:
        raise ValueError('Same-formula quota must lie between zero and n_neg')
    if same_formula_negatives and not truth_formula:
        raise ValueError('Formula quotas require the TRAIN positive formula')
    seen, skipped_aliases = {truth_key}, 0
    buckets = ([], [])
    for rank, position in enumerate(order):
        index = int(indices[position])
        same = bool(same_formula_negatives and pool.formula(index) == truth_formula)
        bucket = buckets[int(same)]
        # Even fallback cannot consume more than n_neg members of one class.
        if len(bucket) >= n_neg:
            continue
        key = pool.key(index)
        if not key or key == truth_key:
            continue
        if key in seen:
            skipped_aliases += 1
            continue
        seen.add(key)
        bucket.append((rank, int(position)))
        if not same_formula_negatives:
            if len(bucket) == n_neg:
                break
        elif (len(buckets[1]) >= same_formula_negatives
              and len(buckets[0]) >= n_neg - same_formula_negatives):
            break
    if not same_formula_negatives:
        selected = buckets[0]
    else:
        other_quota = n_neg - same_formula_negatives
        selected = buckets[1][:same_formula_negatives] + buckets[0][:other_quota]
        overflow = sorted(buckets[1][same_formula_negatives:] + buckets[0][other_quota:])
        selected.extend(overflow[:n_neg - len(selected)])
        selected.sort()
    return [position for _, position in selected], skipped_aliases


def ranking_loss(logits, targets, pool, indices_per_row, truth_keys, method: str, n_neg: int,
                 *, same_formula_negatives=0, truth_formulas=None):
    """Listwise CE with one highest-scoring representative per negative metric identity.

    Formula-aware mining is TRAIN-only; the zero-quota control takes the hardest distinct
    identities regardless of formula. Both paths exclude all truth aliases, break exact
    score ties by physical pool index, and give empty negative sets no gradient.
    """
    if truth_formulas is not None and len(truth_formulas) != len(truth_keys):
        raise ValueError('Training formulas and truth identities must be aligned')
    if same_formula_negatives and truth_formulas is None:
        raise ValueError('Formula-aware mining requires TRAIN formulas')
    detached = logits.detach()
    rows, counts = [], []
    stats = {'candidates': 0, 'negatives': 0, 'zero_negative_rows': 0,
             'duplicate_negative_aliases_skipped': 0, 'same_formula_negatives': 0,
             'formula_classified_negatives': 0}
    for index, indices in enumerate(indices_per_row):
        positive = ranking_scores(logits[index], targets[index:index + 1], method)
        stats['candidates'] += len(indices)
        hardest = []
        if len(indices):
            candidates = torch.from_numpy(pool.bits(indices)).to(logits.device)
            with torch.no_grad():
                scores = ranking_scores(detached[index], candidates, method).cpu().numpy()
            order = np.lexsort((indices, -scores))
            hardest, aliases = select_hard_negatives(
                pool, indices, order, truth_keys[index], n_neg, same_formula_negatives,
                truth_formulas[index] if truth_formulas is not None else None)
            stats['duplicate_negative_aliases_skipped'] += aliases
            if truth_formulas is not None:
                stats['same_formula_negatives'] += sum(
                    pool.formula(int(indices[position])) == truth_formulas[index] for position in hardest)
                stats['formula_classified_negatives'] += len(hardest)
        if not hardest:
            rows.append(positive)
            counts.append(0)
            stats['zero_negative_rows'] += 1
            continue
        rows.append(torch.cat([positive, ranking_scores(logits[index], candidates[hardest], method)]))
        counts.append(len(hardest))
        stats['negatives'] += len(hardest)
    if not any(counts):
        return logits.sum() * 0.0, stats
    width = max(counts) + 1
    padded = torch.stack([torch.cat([row, row.new_full((width - row.numel(),), -1e9)]) for row in rows])
    valid = torch.tensor([count > 0 for count in counts], dtype=torch.bool, device=logits.device)
    log_probability = torch.log_softmax(padded, dim=1)
    return -log_probability[valid, 0].mean(), stats


# ------------------------------------------------------------------ paired multi-view (R04) --------

def eligible_view_groups(train_rows):
    """Group training rows by (metric identity, exact normalized SMILES) for the paired recipe.

    The SMILES term in the key is what prevents averaging conflicting tautomer fingerprints inside
    one metric identity: only rows with the same normalized structure share a group, so the two
    observations of a pair always carry identical fingerprint targets. A group is eligible only
    with >= 2 spectral rows; singleton groups are excluded identically in both objectives (their
    spectra are never repeated to fake a second view).
    """
    buckets: 'OrderedDict[tuple, list[int]]' = OrderedDict()
    for index, row in enumerate(train_rows):
        buckets.setdefault((row.get('metric_key'), row['smiles']), []).append(index)
    groups = OrderedDict((key, indices) for key, indices in buckets.items() if len(indices) >= 2)
    singletons = [indices for indices in buckets.values() if len(indices) < 2]
    stats = {'groups_total': len(buckets), 'eligible_groups': len(groups),
             'excluded_singleton_groups': len(singletons),
             'excluded_singleton_rows': sum(len(indices) for indices in singletons),
             'grouping_policy': GROUP_POLICY}
    return groups, stats


def build_view_cohort(train_rows, batch_size):
    """Eligible paired cohort plus the fixed groups per update; refuses a short cohort."""
    groups, stats = eligible_view_groups(train_rows)
    groups_per_update = batch_size // 2
    if groups_per_update < 1:
        raise SystemExit('--views-per-molecule 2 needs --batch-size >= 2 encoder observations')
    if len(groups) < groups_per_update:
        raise SystemExit(
            f'views2 cohort cannot form a full minibatch: {len(groups)} eligible groups < '
            f'{groups_per_update} groups per update ({batch_size} encoder observations)')
    return groups, groups_per_update, stats


def iter_paired_epoch(group_keys, group_rows, groups_per_update, rng):
    """One epoch of seeded pair sampling: a random group permutation, two distinct rows per group.

    Both objectives consume this identical stream. Each group contributes exactly two distinct row
    indices (sampled without replacement), and the flattened emission order defines the encoder
    observations and the digest, so per-spectrum and mean-logits arms see the same rows in the
    same order.
    """
    permutation = rng.permutation(len(group_keys))
    for start in range(0, len(group_keys) - groups_per_update + 1, groups_per_update):
        groups = []
        for slot in permutation[start:start + groups_per_update]:
            candidates = group_rows[int(slot)]
            chosen = rng.choice(len(candidates), size=2, replace=False)
            groups.append((group_keys[int(slot)], [candidates[int(index)] for index in chosen]))
        yield groups


def group_window_median(rows, cache):
    """The pair's shared ranking window: median of the adduct-corrected neutral masses.

    Reused identically by both individual-view losses (control) and the single mean-logit loss
    (treatment), so mass-window selection is never a second between-arm factor. An all-missing pair
    yields an empty window, exactly as a single row without a usable mass does in views1.
    """
    masses = [row['neutral_mass'] for row in rows if row.get('neutral_mass') is not None]
    if not masses:
        return np.empty(0, np.int64)
    return cache.get(float(np.median(masses)))


def multi_view_loss(logits, targets, objective, nbits):
    """Loss inputs for the paired recipe: per-spectrum keeps both views, mean-logits averages them.

    'mean-logits' averages the RAW logits of each pair before the shared BCE (and ranking); it is
    NOT the mean of the per-view losses. 'per-spectrum' returns the observations untouched, so the
    control objective applies the same BCE+ranking to both view logits independently. The single
    representative target is safe because the group key pins the exact normalized SMILES.
    """
    if objective == 'per-spectrum':
        return logits, targets
    if objective == 'mean-logits':
        return (logits.reshape(-1, 2, nbits).mean(dim=1),
                targets.reshape(-1, 2, nbits)[:, 0, :])
    raise ValueError(f'unknown view objective {objective!r}')


# ------------------------------------------------------------------------------------ evaluation ------

def load_pool():
    """Pool smiles/masses/packed fingerprints (kept for the frozen deployed-eval scripts)."""
    pf = pq.ParquetFile(POOL)
    table = pf.read(columns=['smiles', 'mass'])
    smiles = table.column('smiles').to_pylist()
    masses = np.asarray(table.column('mass').to_pylist(), dtype=np.float64)
    fp = np.load(POOL_FP, mmap_mode='r')
    return smiles, masses, np.asarray(fp, dtype=np.uint8)


PROTON = 1.007276466621
NEUTRON_DIFF = 0.000548579909065  # electron mass, for the neutral-mass convention


# ----------------------------------------------------------------------------------------- main -------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', default=str(ROOT / 'artifacts/fp_transformer'))
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--limit', type=int, default=0, help='cap rows read (0 = all test-relevant rows)')
    parser.add_argument('--max-steps', type=int, default=0,
                        help='hard cap on optimiser updates across all epochs (0 = uncapped)')
    parser.add_argument('--eval-rows', type=int, default=200,
                        help='development rows for fingerprint diagnostics (0 = none); not molecule retrieval')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true', help='tiny CPU run that validates the whole path')
    parser.add_argument('--train-parquet', default=None)
    parser.add_argument('--pos-weight', type=float, default=1.0,
                        help='positive-class weight for the sparse fingerprint BCE')
    parser.add_argument('--space', default='morgan2048', choices=['morgan2048', 'pipeline10226'],
                        help='fingerprint target space: our Morgan r2 2048 or the pipeline informative bits')
    parser.add_argument('--init-from', default=None,
                        help='checkpoint whose weights initialise this run (continues training)')
    parser.add_argument('--mass-encoding', default='legacy', choices=MASS_ENCODINGS,
                        help="peak m/z encoding: 'legacy' 7-feature input projection (default, "
                             "bitwise-compatible with deployed checkpoints) or the opt-in 'fourier' "
                             'branch (64 log-spaced periods 0.01-1000 Da, 128 sin/cos features, '
                             'zero-initialised projection)')
    parser.add_argument('--ranking-weight', type=float, default=0.0,
                        help='weight of the mass-window hard-negative ranking term (0 = pure BCE)')
    parser.add_argument('--views-per-molecule', type=int, default=1, choices=list(VIEWS_PER_MOLECULE),
                        help='1 = existing single-view batching (default); 2 = paired multi-view '
                             'recipe sampling two distinct rows per (metric identity, SMILES) group')
    parser.add_argument('--view-objective', default='per-spectrum', choices=list(VIEW_OBJECTIVES),
                        help="paired-recipe objective: 'per-spectrum' applies BCE+ranking to both "
                             "view logits independently; 'mean-logits' averages each pair's raw "
                             'logits before the same BCE+ranking (requires --views-per-molecule 2)')
    parser.add_argument('--n-neg', type=int, default=32, help='hardest candidates per truth in the ranking term')
    parser.add_argument('--same-formula-negatives', type=int, default=0,
                        help='TRAIN-only quota among n-neg; 0 selects hardest distinct identities '
                             'without formula quotas; missing quota is filled by remaining hardest')
    parser.add_argument('--rank-score', default='logit', choices=RANK_SCORE_RULES,
                        help="candidate score rule for the ranking objective (shared score_candidates)")
    parser.add_argument('--rank-ppm', type=float, default=20.0, help='mass window (ppm) for ranking candidates')
    parser.add_argument('--rank-cache', type=int, default=65536,
                        help='bounded number of cached per-truth mass windows')
    parser.add_argument('--pool', default=str(POOL), help='candidate pool parquet (ranking term)')
    parser.add_argument('--pool-fp', default=str(POOL_FP), help='candidate pool packed fingerprints (ranking term)')
    parser.add_argument('--identity-cache', default=str(IDENTITY_CACHE),
                        help='identity audit cache shared with kaggle/fp_transformer_eval.py')
    args = parser.parse_args()
    if not math.isfinite(args.ranking_weight) or args.ranking_weight < 0:
        parser.error('--ranking-weight must be finite and nonnegative')
    if not math.isfinite(args.pos_weight) or args.pos_weight <= 0:
        parser.error('--pos-weight must be finite and positive')
    if args.batch_size <= 0 or args.epochs <= 0 or args.max_steps < 0 or args.n_neg <= 0:
        parser.error('batch size, epochs and n-neg must be positive; max-steps must be nonnegative')
    if not 0 <= args.same_formula_negatives <= args.n_neg:
        parser.error('--same-formula-negatives must be between zero and --n-neg')
    if args.same_formula_negatives and args.ranking_weight == 0:
        parser.error('--same-formula-negatives requires a positive --ranking-weight')
    if args.view_objective == 'mean-logits' and args.views_per_molecule != 2:
        parser.error('--view-objective mean-logits requires --views-per-molecule 2')
    if args.views_per_molecule == 2 and args.batch_size % 2 != 0:
        parser.error('--views-per-molecule 2 requires an even --batch-size (encoder observations)')
    if args.smoke:
        args.limit = args.limit or 2000
        args.epochs = 1
        args.batch_size = 16
        args.eval_rows = 8
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    train_path = find_train_parquet(args.train_parquet)
    print('train parquet', train_path, flush=True)
    rows = load_rows(train_path, args.limit or None, 'timsTOF', ('positive',), ('[M+H]+', '[M+Na]+'))
    print(f'rows kept {len(rows)} ({time.monotonic() - started:.1f}s)', flush=True)
    buckets, split_info, legacy_training_keys = partition_rows(rows, train_path, args.identity_cache)
    train_rows, validation_rows = buckets['train'], buckets['development']
    partitions = {name: {'rows': len(part), 'metric_identities': len({r['metric_key'] for r in part})}
                  for name, part in buckets.items()}
    parent_sha = None
    print(f"train {partitions['train']['rows']} development {partitions['development']['rows']} "
          f"test {partitions['test']['rows']} ({time.monotonic() - started:.1f}s)", flush=True)
    print(f"split policy {split_info['metric_split_policy']}", flush=True)
    if not train_rows:
        raise SystemExit(f'no train rows among {len(rows)} loaded rows; raise --limit or check the corpus')
    adduct_vocab = {a: i for i, a in enumerate(sorted({r['adduct'] for r in rows}))}
    mode_vocab = {'positive': 1, 'negative': 0}

    def collate(batch_rows):
        feats, masks, ads, modes, targets = [], [], [], [], []
        for row in batch_rows:
            f, _ = featurize(row)
            bits = target_bits(row['smiles'], args.space)
            if bits is None:
                raise ValueError(f'Missing fingerprint target for audited structure {row["metric_key"]}')
            n = f.shape[0]
            pad = np.zeros((MAX_PEAKS - n, f.shape[1]), np.float32)
            feats.append(np.vstack([f, pad]))
            masks.append(np.concatenate([np.zeros(n, bool), np.ones(MAX_PEAKS - n, bool)]))
            ads.append(adduct_vocab[row['adduct']])
            modes.append(mode_vocab[row['mode']])
            targets.append(bits)
        if not feats:
            return None
        return (torch.from_numpy(np.stack(feats)), torch.from_numpy(np.stack(masks)),
                torch.tensor(ads), torch.tensor(modes), torch.from_numpy(np.stack(targets)))

    nbits = NBITS if args.space == 'morgan2048' else 10226
    print(f'mass encoding {args.mass_encoding}: {mass_encoder_report(args.mass_encoding)}', flush=True)
    model = SpectrumFpNet(nbits=nbits, adducts=len(adduct_vocab),
                          mass_encoding=args.mass_encoding).to(args.device)
    inherited_keys: set[str] = set()
    previous_cumulative = 0
    initialised_mass_keys: list[str] = []
    if args.init_from:
        previous = torch.load(args.init_from, map_location='cpu', weights_only=False)
        config = previous.get('config') or {}
        previous_encoding = config.get('mass_encoding', 'legacy')
        validate_warmstart(config, nbits, args.space, adduct_vocab, args.mass_encoding)
        initialised_mass_keys = load_warmstart_state(model, previous['state_dict'],
                                                     previous_encoding, args.mass_encoding)
        parent_sha = shared.sha256_file(args.init_from)
        inherited_keys = set(previous.get('training_metric_keys') or config.get('training_metric_keys')
                             or legacy_training_keys)
        previous_cumulative = config.get('cumulative_epochs', previous.get('cumulative_epochs'))
        print(f'initialised from {args.init_from} ({len(inherited_keys)} inherited training identities; '
              f'warm-start mass encoding {previous_encoding} -> {args.mass_encoding}'
              + (f', zero branch kept at init: {initialised_mass_keys}' if initialised_mass_keys else '')
              + ')', flush=True)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, device=args.device))

    window_cache = None
    pool_index = None
    rows_without_window = 0
    if args.ranking_weight > 0:
        pool_path, pool_fp_path = Path(args.pool), Path(args.pool_fp)
        if not (pool_path.is_file() and pool_fp_path.is_file()):
            raise SystemExit(f'ranking needs the candidate pool: {pool_path} / {pool_fp_path} not found')
        pool_index = shared.PoolIndex(pool_path, pool_fp_path)
        if pool_index.nbits != nbits:
            raise SystemExit(f'pool fingerprints are {pool_index.nbits}-bit, target space is {nbits}-bit')
        window_cache = MassWindowCache(pool_index, args.rank_ppm, args.rank_cache)
        for row in train_rows:
            try:
                row['neutral_mass'] = shared.neutral_mass(row['precursor_mz'], row['adduct'])
            except ValueError:
                row['neutral_mass'] = None
                rows_without_window += 1
        print(f'ranking term enabled: weight {args.ranking_weight} n_neg {args.n_neg} '
              f'ppm {args.rank_ppm} pool {len(pool_index.masses)} rows '
              f'({rows_without_window} train rows have no usable neutral mass)', flush=True)

    paired = args.views_per_molecule == 2
    sampled_digest = hashlib.sha256()
    window_missing_rows = 0
    view_cohort_stats = None
    group_keys = group_rows = groups_per_update = plan_rng = None
    if paired:
        cohort, groups_per_update, view_cohort_stats = build_view_cohort(train_rows, args.batch_size)
        group_keys = list(cohort)
        group_rows = [cohort[key] for key in group_keys]
        plan_rng = np.random.default_rng(args.seed)
        print(f'views2 cohort: {view_cohort_stats["eligible_groups"]} eligible groups, '
              f'{view_cohort_stats["excluded_singleton_groups"]} singleton groups excluded '
              f'({view_cohort_stats["excluded_singleton_rows"]} rows); '
              f'{groups_per_update} groups per update', flush=True)

    steps_per_epoch = max(1, len(train_rows) // args.batch_size)
    budget = args.max_steps if args.max_steps > 0 else None
    steps = updates_rows = loss_rows = 0
    seen_training_keys = set()
    epochs_completed = 0
    epoch_loss: list[float] = []
    epoch_bce: list[float] = []
    epoch_rank: list[float] = []
    rank_stats = {'candidates': 0, 'negatives': 0, 'zero_negative_rows': 0, 'steps': 0,
                  'duplicate_negative_aliases_skipped': 0, 'same_formula_negatives': 0,
                  'formula_classified_negatives': 0}
    stopped_by_budget = False
    for epoch in range(args.epochs):
        model.train()
        epoch_loss, epoch_bce, epoch_rank = [], [], []
        if paired:
            batch_iter = iter_paired_epoch(group_keys, group_rows, groups_per_update, plan_rng)
        else:
            permutation = np.random.permutation(len(train_rows))
            batch_iter = (permutation[step * args.batch_size:(step + 1) * args.batch_size]
                          for step in range(steps_per_epoch))
        for spec in batch_iter:
            if budget is not None and steps >= budget:
                stopped_by_budget = True
                break
            groups = None
            flat_indices = None
            if paired:
                groups = spec
                flat_indices = [index for _, indices in groups for index in indices]
                batch_rows = [train_rows[index] for index in flat_indices]
            else:
                batch_rows = [train_rows[index] for index in spec]
            collated = collate(batch_rows)
            if collated is None:
                continue
            sampled_digest.update(np.asarray(flat_indices if paired else spec, dtype='<i8').tobytes())
            feats, masks, ads, modes, targets = collated
            logits = model(feats.to(args.device), masks.to(args.device), ads.to(args.device),
                           modes.to(args.device))
            loss_logits, loss_targets = (multi_view_loss(logits, targets, args.view_objective, nbits)
                                         if paired else (logits, targets))
            bce = loss_fn(loss_logits, loss_targets.to(args.device))
            rank_loss = None
            if window_cache is not None:
                if paired:
                    windows = [group_window_median([train_rows[index] for index in indices], window_cache)
                               for _, indices in groups]
                    if args.view_objective == 'mean-logits':
                        entries = windows
                        truth_keys = [key[0] for key, _ in groups]
                    else:
                        # Both individual-view losses reuse the pair's single shared window.
                        entries = [window for window in windows for _ in range(2)]
                        truth_keys = [key[0] for key, _ in groups for _ in range(2)]
                    window_missing_rows += sum(1 for window in entries if window.size == 0)
                else:
                    entries = [window_cache.get(row['neutral_mass'])
                               if row.get('metric_key') and row.get('neutral_mass') is not None
                               else np.empty(0, np.int64) for row in batch_rows]
                    truth_keys = [row['metric_key'] for row in batch_rows]
                formula_rows = batch_rows[::2] if paired and args.view_objective == 'mean-logits' else batch_rows
                truth_formulas = [shared.molecular_formula(row['smiles']) for row in formula_rows]
                rank_loss, stats = ranking_loss(
                    loss_logits, loss_targets.to(args.device), pool_index, entries,
                    truth_keys, args.rank_score, args.n_neg,
                    same_formula_negatives=args.same_formula_negatives, truth_formulas=truth_formulas)
                rank_stats['steps'] += 1
                for key, value in stats.items():
                    rank_stats[key] += value
            loss = bce if rank_loss is None else bce + args.ranking_weight * rank_loss
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            steps += 1
            updates_rows += int(feats.shape[0])
            loss_rows += int(loss_logits.shape[0])
            seen_training_keys.update(row['metric_key'] for row in batch_rows)
            epoch_loss.append(loss.detach().item())
            epoch_bce.append(bce.detach().item())
            if rank_loss is not None:
                epoch_rank.append(rank_loss.detach().item())
        if not stopped_by_budget:
            epochs_completed += 1
        if budget is not None and steps >= budget and epochs_completed < args.epochs:
            stopped_by_budget = True
        print(f'epoch {epoch} loss {np.mean(epoch_loss):.5f} bce {np.mean(epoch_bce):.5f}'
              + (f' rank {np.mean(epoch_rank):.5f}' if epoch_rank else '')
              + f' updates {steps} ({time.monotonic() - started:.0f}s)', flush=True)
        if stopped_by_budget:
            print(f'step budget reached after {steps} updates', flush=True)
            break

    # ---- held-out FINGERPRINT validation (row level; molecular retrieval is the evaluator's job) ---
    model.eval()
    validation = validation_rows[:max(0, args.eval_rows)]
    cosines = []
    with torch.no_grad():
        for start in range(0, len(validation), args.batch_size):
            collated = collate(validation[start:start + args.batch_size])
            if collated is None:
                continue
            feats, masks, ads, modes, targets = collated
            logits = model(feats.to(args.device), masks.to(args.device), ads.to(args.device),
                           modes.to(args.device))
            probability = torch.sigmoid(logits).cpu().numpy()
            truth = targets.numpy()
            denominator = np.linalg.norm(probability, axis=1) * np.linalg.norm(truth, axis=1) + 1e-9
            cosines.extend((np.einsum('bd,bd->b', probability, truth) / denominator).tolist())
    trained_keys = sorted(seen_training_keys | inherited_keys)
    keys_digest = hashlib.sha256('\n'.join(trained_keys).encode()).hexdigest()
    ranking_report = {
        'enabled': window_cache is not None,
        'weight': args.ranking_weight,
        'n_neg': args.n_neg,
        'negative_identity_policy': 'one highest-scoring representative per metric identity',
        'same_formula_quota': args.same_formula_negatives,
        'formula_quota_fallback': 'remaining hardest distinct identities',
        'duplicate_negative_aliases_skipped': rank_stats['duplicate_negative_aliases_skipped'],
        'same_formula_negatives': rank_stats['same_formula_negatives'],
        'formula_classified_negatives': rank_stats['formula_classified_negatives'],
        'ppm': args.rank_ppm,
        'score_rule': args.rank_score,
        'score_rule_note': ('objective score rule only (shared fp_transformer_eval.score_candidates); '
                            'the deployed/evaluator rule is selected separately on development'),
        'cache_capacity': args.rank_cache,
        'steps': rank_stats['steps'],
        'candidates_mean_per_row': (rank_stats['candidates'] / updates_rows) if rank_stats['steps'] else None,
        'negatives_mean_per_row': (rank_stats['negatives'] / updates_rows) if rank_stats['steps'] else None,
        'zero_negative_rows': rank_stats['zero_negative_rows'],
        'rows_without_window': rows_without_window,
        'window_cache_entries': len(window_cache) if window_cache is not None else 0,
        'window_cache_hits': window_cache.hits if window_cache is not None else 0,
        'window_cache_misses': window_cache.misses if window_cache is not None else 0,
        'final_rank_loss': float(np.mean(epoch_rank)) if epoch_rank else None,
    }
    view_training = {
        'views_per_molecule': args.views_per_molecule,
        'objective': args.view_objective,
        'paired': paired,
        'grouping': GROUP_POLICY if paired else None,
        'window_policy': WINDOW_POLICY if paired else None,
        'eligible_groups': view_cohort_stats['eligible_groups'] if paired else None,
        'excluded_singleton_groups': view_cohort_stats['excluded_singleton_groups'] if paired else None,
        'excluded_singleton_rows': view_cohort_stats['excluded_singleton_rows'] if paired else None,
        'groups_per_update': groups_per_update if paired else None,
        'pair_seed': args.seed if paired else None,
        'encoder_observations': updates_rows,
        'loss_rows': loss_rows,
        'loss_rows_without_window': window_missing_rows if paired else None,
        'sampled_rows_sha256': sampled_digest.hexdigest() if paired else None,
    }
    report = {
        'schema': SCHEMA_REPORT,
        'rows_read': len(rows),
        'train_rows': len(train_rows),
        'development_rows': len(buckets['development']),
        'test_rows': len(buckets['test']),
        'partitions': partitions,
        'updates': steps,
        'rows_seen_in_updates': updates_rows,
        'training_row_order_sha256': sampled_digest.hexdigest(),
        'epochs_completed': epochs_completed,
        'max_steps': budget,
        'stopped_by_step_budget': stopped_by_budget,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'device': args.device,
        'seed': args.seed,
        'smoke': bool(args.smoke),
        'pos_weight': args.pos_weight,
        'space': args.space,
        'nbits': nbits,
        'mass_encoding': args.mass_encoding,
        'mass_encoder': mass_encoder_report(args.mass_encoding),
        'warmstart_mass_encoder_keys_initialised': initialised_mass_keys,
        'init_from': Path(args.init_from).name if args.init_from else None,
        'optimizer_reset': True,
        'optimizer_state_resumed': False,
        'cumulative_epochs': (previous_cumulative + epochs_completed)
                             if isinstance(previous_cumulative, int) else None,
        'cumulative_epochs_known': isinstance(previous_cumulative, int),
        'training_metric_keys': len(trained_keys),
        'training_metric_keys_sha256': keys_digest,
        'inherited_training_metric_keys': len(inherited_keys),
        'observed_training_metric_keys': len(seen_training_keys),
        'legacy_ancestry_conservative': bool(args.init_from and not previous.get('training_metric_keys')
                                           and not config.get('training_metric_keys')),
        'split_policy': split_info,
        'parent_sha256': parent_sha,
        'ranking': ranking_report,
        'view_training': view_training,
        'trainer_source_sha256': loaded_source_sha256,
        'peak_selection_policy': PEAK_SELECTION_POLICY,
        'evaluator_source_sha256': shared.sha256_file(shared.__file__),
        'runtime_versions': {'rdkit': shared.rdkit.__version__, 'torch': torch.__version__,
                             'numpy': np.__version__},
        'final_loss': float(np.mean(epoch_loss)) if epoch_loss else None,
        'final_bce': float(np.mean(epoch_bce)) if epoch_bce else None,
        'fingerprint_validation_rows': len(cosines),
        'fingerprint_validation_partition': 'development',
        'fingerprint_cosine_mean': float(np.mean(cosines)) if cosines else None,
        'fingerprint_cosine_median': float(np.median(cosines)) if cosines else None,
        'molecular_retrieval': 'not performed by the trainer; run kaggle/fp_transformer_eval.py',
        'seconds': time.monotonic() - started,
        'no_quality_claim': True,
    }
    ckpt = out_dir / 'fp_transformer.pt'
    torch.save({'state_dict': model.state_dict(),
                'training_metric_keys': trained_keys,
                'view_training': view_training,
                'config': {'d_model': ARCH['d_model'], 'layers': ARCH['layers'], 'heads': ARCH['heads'],
                           'nbits': nbits, 'space': args.space, 'max_peaks': MAX_PEAKS,
                           'peak_selection_policy': PEAK_SELECTION_POLICY,
                           'mass_encoding': args.mass_encoding,
                           'mass_encoder': mass_encoder_report(args.mass_encoding),
                           'adduct_vocab': adduct_vocab, 'pos_weight': args.pos_weight,
                           'epochs': args.epochs, 'epochs_completed': epochs_completed,
                           'stopped_by_step_budget': stopped_by_budget, 'cumulative_epochs': report['cumulative_epochs'],
                           'cumulative_epochs_known': report['cumulative_epochs_known'],
                           'ranking_weight': args.ranking_weight, 'n_neg': args.n_neg,
                           'same_formula_negatives': args.same_formula_negatives,
                           'negative_identity_policy': ranking_report['negative_identity_policy'],
                           'rdkit_version': shared.rdkit.__version__,
                           'training_row_order_sha256': report['training_row_order_sha256'],
                           'rank_ppm': args.rank_ppm, 'rank_score': args.rank_score,
                           'parent_sha256': parent_sha, 'seed': args.seed,
                           'optimizer_reset': True, 'init_from': report['init_from'],
                           'training_metric_keys_sha256': keys_digest,
                           'view_training': view_training}},
               ckpt)
    (out_dir / 'fp_transformer_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
