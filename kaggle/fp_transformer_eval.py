"""Metric-grouped, adduct-aware evaluation for the standalone FP transformer.

Legacy checkpoints used a canonical-SMILES hash split. A metric identity is eligible
only when *every* observed variant was held out. Development selects a score rule;
test evaluates that frozen choice. Neither partition validates public fpnet_full1.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rdkit
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
SPLIT_POLICY = 'legacy-canonical-hash-conservative-metric-v1'
EXPECTED_RDKIT_VERSION = '2026.03.3'
IDENTITY_CACHE = ROOT / 'artifacts/fp_transformer/metric_identities_rdkit2026033.json'
METHODS = ('cosine', 'logit', 'corrected_logit')
ADDUCT_DELTAS = {'[M+H]+': 1.00782503223 - 0.000548579909065,
                 '[M+Na]+': 22.9897692820 - 0.000548579909065}
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()
RDLogger.DisableLog('rdApp.warning')


def require_metric_runtime():
    """The official answer identities are tied to this RDKit release, not just the code."""
    if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
        raise RuntimeError(
            f'Metric identities require RDKit {EXPECTED_RDKIT_VERSION}; found {rdkit.__version__}. '
            'Run with: uv run --no-sync --with rdkit==2026.3.3 python ...')


@lru_cache(maxsize=250000)
def canonical_key(smiles: str) -> str:
    require_metric_runtime()
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return ''
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=250000)
def metric_key(smiles: str) -> str:
    require_metric_runtime()
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return ''
    Chem.RemoveStereochemistry(mol)
    key = Chem.MolToInchiKey(_TAUTOMERS.Canonicalize(mol))
    return key[:14] if key else ''


@lru_cache(maxsize=250000)
def molecular_formula(smiles: str) -> str:
    require_metric_runtime()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ''
    return rdMolDescriptors.CalcMolFormula(mol)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def legacy_train(key: str) -> bool:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 1000 >= 100


def holdout_partition(key: str) -> str:
    return 'development' if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 2 == 0 else 'test'


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    if adduct not in ADDUCT_DELTAS:
        raise ValueError(f'Unsupported transformer adduct: {adduct}')
    value = float(precursor_mz) - ADDUCT_DELTAS[adduct]
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'Invalid neutral mass: {value}')
    return value


def split_rows(rows):
    groups = defaultdict(list)
    dropped = 0
    for row in rows:
        ck, mk = canonical_key(row['smiles']), metric_key(row['smiles'])
        if not ck or not mk:
            dropped += 1
            continue
        row['canonical_key'], row['metric_key'] = ck, mk
        groups[mk].append(row)
    splits = {'train': [], 'development': [], 'test': []}
    mixed = 0
    for key, group in groups.items():
        flags = {legacy_train(row['canonical_key']) for row in group}
        mixed += len(flags) > 1
        part = 'train' if True in flags else holdout_partition(key)
        splits[part].extend(group)
    return splits, {'policy': SPLIT_POLICY, 'metric_groups': len(groups),
                    'mixed_legacy_groups_excluded_from_holdout': mixed, 'invalid_rows': dropped,
                    'partition_molecules': {p: len({r['metric_key'] for r in rs}) for p, rs in splits.items()}}


class PoolIndex:
    def __init__(self, pool_path, fp_path):
        require_metric_runtime()
        table = pq.read_table(pool_path, columns=['smiles', 'mass'])
        self.smiles = table['smiles'].to_pylist()
        self.masses = table['mass'].to_numpy().astype(np.float64)
        self.packed = np.load(fp_path, mmap_mode='r')
        if self.packed.ndim != 2 or len(self.packed) != len(self.smiles):
            raise ValueError('Pool fingerprint rows do not match structure rows')
        self.nbits = self.packed.shape[1] * 8
        self.order = np.argsort(self.masses, kind='stable')
        self.sorted_masses = self.masses[self.order]
        self._keys = {}

    def window(self, neutral, ppm):
        if not math.isfinite(neutral) or neutral <= 0 or not math.isfinite(ppm) or ppm <= 0:
            raise ValueError('Mass and ppm must be finite and positive')
        lo, hi = neutral * (1 - ppm * 1e-6), neutral * (1 + ppm * 1e-6)
        return self.order[np.searchsorted(self.sorted_masses, lo):
                          np.searchsorted(self.sorted_masses, hi, side='right')]

    def bits(self, indices):
        return np.unpackbits(self.packed[np.asarray(indices, dtype=np.int64)], axis=1).astype(np.float32)

    def key(self, index):
        index = int(index)
        if index not in self._keys:
            self._keys[index] = metric_key(self.smiles[index])
        return self._keys[index]

    def formula(self, index):
        return molecular_formula(self.smiles[int(index)])


def score_candidates(logits, bits, method, pos_weight):
    logits = np.asarray(logits, dtype=np.float32)
    bits = np.asarray(bits, dtype=np.float32)
    if not math.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError('pos_weight must be finite and positive')
    if method == 'cosine':
        from scipy.special import expit
        probability = expit(logits)
        return (bits @ probability) / np.maximum(np.linalg.norm(bits, axis=1) * np.linalg.norm(probability), 1e-12)
    if method == 'logit':
        return bits @ logits
    if method == 'corrected_logit':
        # Weighted BCE shifts its population-optimal log odds by log(pos_weight).
        return bits @ (logits - np.float32(math.log(pos_weight)))
    raise ValueError(f'Unknown score rule: {method}')


def rank_window(pool, indices, scores):
    """One slot per metric identity; retain its highest-scoring representation."""
    out, seen = [], set()
    # Physical pool index breaks exact score ties, independently of truth.
    order = np.lexsort((indices, -np.asarray(scores)))
    for position in order:
        index = int(indices[position])
        key = pool.key(index)
        if key and key not in seen:
            seen.add(key)
            out.append({'key': key, 'smiles': pool.smiles[index], 'score': float(scores[position])})
            if len(out) == 25:
                break
    return out


def summarize(rows, method):
    ranks = [r['ranks'][method] for r in rows]
    rr = np.array([1 / rank if rank is not None else 0.0 for rank in ranks])
    covered = np.array([r['truth_in_window'] for r in rows], bool)
    return {'molecules': len(rows), 'mrr25': float(rr.mean()) if len(rr) else None,
            'top1': sum(r == 1 for r in ranks) / len(ranks) if ranks else None,
            'top10': sum(r is not None and r <= 10 for r in ranks) / len(ranks) if ranks else None,
            'top25': sum(r is not None for r in ranks) / len(ranks) if ranks else None,
            'candidate_coverage': float(covered.mean()) if len(rows) else None,
            'conditional_mrr25': float(rr[covered].mean()) if covered.any() else None}


def paired_interval(rows, treatment, control='cosine', seed=42):
    delta = np.array([(1 / r['ranks'][treatment] if r['ranks'][treatment] else 0) -
                      (1 / r['ranks'][control] if r['ranks'][control] else 0) for r in rows])
    if not len(delta):
        return None
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(2000)])
    return {'delta_mrr25': float(delta.mean()), 'molecule_bootstrap_ci95': np.quantile(samples, [.025, .975]).tolist(),
            'improved': int((delta > 0).sum()), 'worsened': int((delta < 0).sum()), 'unchanged': int((delta == 0).sum())}


def load_trainer():
    path = Path(__file__).with_name('fp_transformer_train.py')
    source = path.read_bytes()
    name = f'{__package__}.fp_transformer_train' if __package__ else 'fp_transformer_train'
    spec = importlib.util.spec_from_file_location(name, path)
    trainer = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), 'exec'), trainer.__dict__)
    trainer.loaded_source_sha256 = hashlib.sha256(source).hexdigest()
    return trainer


def infer_logits(model, trainer, rows, adduct_vocab, device, batch_size=64):
    results = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            features = np.zeros((len(batch), trainer.MAX_PEAKS, trainer.INPUT_FEATURES), np.float32)
            masks = np.ones((len(batch), trainer.MAX_PEAKS), bool)
            for i, row in enumerate(batch):
                values, _ = trainer.featurize(row)
                features[i, :len(values)] = values
                masks[i, :len(values)] = False
            logits = model(torch.from_numpy(features).to(device), torch.from_numpy(masks).to(device),
                           torch.tensor([adduct_vocab[r['adduct']] for r in batch], device=device),
                           torch.tensor([1 if r['mode'] == 'positive' else 0 for r in batch], device=device))
            results.append(logits.cpu().numpy())
    return np.concatenate(results) if results else np.empty((0, model.head[-1].out_features), np.float32)


def build_model(trainer, config: dict, state_dict: dict, device):
    """Rebuild a checkpoint's architecture, including its peak m/z encoding (missing = legacy).

    The encoding is read from the checkpoint config and passed to the constructor, which is what
    makes the state load strict: a legacy state under a fourier config (or the reverse) fails on
    its key set instead of silently scoring with an untrained or ignored branch.
    """
    mass_encoding = config.get('mass_encoding', 'legacy')
    if mass_encoding not in trainer.MASS_ENCODINGS:
        raise ValueError(f'Unknown checkpoint mass encoding: {mass_encoding!r}')
    if mass_encoding == 'fourier' and config.get('mass_encoder') != trainer.mass_encoder_report('fourier'):
        raise ValueError('Checkpoint Fourier parameters differ from the implemented encoding')
    model = trainer.SpectrumFpNet(d_model=config['d_model'], layers=config['layers'], heads=config['heads'],
                                  nbits=config['nbits'], adducts=len(config['adduct_vocab']),
                                  mass_encoding=mass_encoding)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def _identity_pair(smiles):
    return canonical_key(smiles), metric_key(smiles)


def metadata_inventory(train_path, cache_path=None, workers=4):
    """Audit the entire legacy eligible corpus, not just a prefix used for evaluation.

    Include even low-peak/invalid-mass eligible metadata in the ancestry audit:
    conservative exclusion cannot falsely certify a trained identity as held out.
    """
    require_metric_runtime()
    source_hash = sha256_file(train_path)
    metadata = pq.read_table(train_path, columns=['normalized_smiles', 'instrument_type', 'ionization_mode',
                                                 'adduct', 'precursor_mz', 'num_peaks', 'ingest_lib'])
    metadata = metadata.append_column('row_index', pa.array(np.arange(len(metadata), dtype=np.int64)))
    eligible = pc.and_(pc.and_(pc.equal(metadata['instrument_type'], 'timsTOF'),
                              pc.equal(metadata['ionization_mode'], 'positive')),
                       pc.is_in(metadata['adduct'], value_set=pa.array(list(ADDUCT_DELTAS))))
    metadata = metadata.filter(eligible)
    unique_smiles = sorted({s for s in metadata['normalized_smiles'].to_pylist() if isinstance(s, str)})
    identity_map = None
    if cache_path and Path(cache_path).is_file():
        saved = json.loads(Path(cache_path).read_text())
        if saved.get('rdkit_version') != EXPECTED_RDKIT_VERSION:
            raise ValueError(
                f'Identity cache {cache_path} lacks the required RDKit {EXPECTED_RDKIT_VERSION} '
                'binding; preserve it and use a new cache path.')
        if saved.get('train_sha256') == source_hash and saved.get('policy') == SPLIT_POLICY:
            identity_map = saved['identities']
    if identity_map is None:
        print(f'Canonicalizing {len(unique_smiles)} distinct eligible structures', flush=True)
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers) as executor:
                identities = list(executor.map(_identity_pair, unique_smiles, chunksize=128))
        else:
            identities = [_identity_pair(s) for s in unique_smiles]
        identity_map = dict(zip(unique_smiles, identities))
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(json.dumps({'train_sha256': source_hash, 'policy': SPLIT_POLICY,
                                                   'rdkit_version': EXPECTED_RDKIT_VERSION,
                                                   'identities': identity_map}) + '\n')
    groups = defaultdict(list)
    invalid = 0
    for row in metadata.to_pylist():
        ck, mk = identity_map.get(row['normalized_smiles'], ('', ''))
        if not ck or not mk:
            invalid += 1
            continue
        row.update(canonical_key=ck, metric_key=mk)
        groups[mk].append(row)
    training_keys, mixed = set(), set()
    for key, group in groups.items():
        flags = {legacy_train(row['canonical_key']) for row in group}
        if True in flags:
            training_keys.add(key)
        if len(flags) > 1:
            mixed.add(key)
    return groups, training_keys, {'train_sha256': source_hash, 'policy': SPLIT_POLICY,
                                  'rdkit_version': EXPECTED_RDKIT_VERSION,
                                  'eligible_metadata_rows': len(metadata), 'metric_groups': len(groups),
                                  'legacy_training_metric_groups': len(training_keys),
                                  'mixed_legacy_groups_excluded': len(mixed), 'invalid_identity_rows': invalid}


def load_selected_spectra(train_path, selected):
    index_to_key = {r['row_index']: key for key, rows in selected.items() for r in rows}
    wanted = pa.array(sorted(index_to_key), type=pa.int64())
    result = defaultdict(list)
    offset = 0
    columns = ['normalized_smiles', 'precursor_mz', 'adduct', 'ionization_mode',
               'ms2_mzs', 'ms2_normalized_intensities', 'ingest_lib']
    for batch in pq.ParquetFile(train_path).iter_batches(batch_size=50000, columns=columns):
        table = pa.Table.from_batches([batch])
        table = table.append_column('row_index', pa.array(np.arange(offset, offset + len(batch), dtype=np.int64)))
        offset += len(batch)
        table = table.filter(pc.is_in(table['row_index'], value_set=wanted))
        for r in table.to_pylist():
            if not r['ms2_mzs'] or len(r['ms2_mzs']) < 2:
                continue
            if len(r['ms2_mzs']) != len(r['ms2_normalized_intensities']):
                raise ValueError(f'Unaligned peaks at row {r["row_index"]}')
            neutral_mass(r['precursor_mz'], r['adduct'])
            result[index_to_key[r['row_index']]].append({'smiles': r['normalized_smiles'],
                'precursor_mz': r['precursor_mz'], 'adduct': r['adduct'], 'mode': r['ionization_mode'],
                'mz': np.asarray(r['ms2_mzs'], np.float32),
                'it': np.asarray(r['ms2_normalized_intensities'], np.float32), 'library': r['ingest_lib']})
    return result


def evaluate_checkpoint(args):
    require_metric_runtime()
    if args.molecules <= 0 or args.batch_size <= 0:
        raise ValueError('molecules and batch_size must be positive')
    evaluation_source_sha256 = sha256_file(__file__)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    if config.get('space', 'morgan2048') != 'morgan2048' or config['nbits'] != 2048:
        raise ValueError('This pool evaluator requires a Morgan2048 checkpoint and matching pool')
    pos_weight = config.get('pos_weight', checkpoint.get('pos_weight'))
    if pos_weight is None:
        if args.pos_weight is None:
            raise ValueError('Legacy checkpoint lacks pos_weight; supply its recorded --pos-weight')
        pos_weight = args.pos_weight
    elif args.pos_weight is not None and not math.isclose(pos_weight, args.pos_weight):
        raise ValueError('Explicit pos_weight disagrees with checkpoint')
    groups, legacy_training_keys, audit = metadata_inventory(args.train_parquet, args.identity_cache, args.workers)
    # Conservative legacy audit also covers any old checkpoint ancestors of a new model.
    recorded_training = set(checkpoint.get('training_metric_keys', config.get('training_metric_keys', [])))
    training_keys = legacy_training_keys | recorded_training
    prior_rows = sorted((row for group in groups.values() for row in group
                         if not legacy_train(row['canonical_key']) and (row['num_peaks'] or 0) >= 2),
                        key=lambda row: row['row_index'])[:500]
    prior_evaluation_keys = {row['metric_key'] for row in prior_rows}
    audit['previous_first500_evaluation_identities_excluded_from_test'] = len(prior_evaluation_keys)
    reference = json.loads(Path(args.reference_report).read_text()) if args.reference_report else None
    if reference and (reference['split_audit']['train_sha256'] != audit['train_sha256']
                      or reference['ppm'] != args.ppm):
        raise ValueError('Frozen evaluation reference has a different corpus or mass window')
    selected, partitions = {}, {}
    for part in ('development', 'test'):
        eligible = [key for key, rows in groups.items() if key not in training_keys
                    and holdout_partition(key) == part
                    and (part != 'test' or key not in prior_evaluation_keys)
                    and any((r['num_peaks'] or 0) >= 2 for r in rows)]
        eligible.sort(key=lambda key: hashlib.sha256(('fp-eval-v2:' + key).encode()).hexdigest())
        partitions[part] = eligible[:args.molecules]
        if reference:
            partitions[part] = reference['selection'][part]
            if not set(partitions[part]).issubset(eligible):
                raise ValueError(f'Frozen {part} panel contains missing or trained identities')
        selected.update({key: groups[key] for key in partitions[part]})
    if any(not keys for keys in partitions.values()):
        raise ValueError('Both development and test need clean metric identities')
    print('Selected molecule partitions', {p: len(k) for p, k in partitions.items()}, flush=True)
    spectra = load_selected_spectra(args.train_parquet, selected)
    trainer = load_trainer()
    # The peak m/z encoding is part of the architecture: build_model reads it from the checkpoint
    # config (missing = legacy), so a checkpoint is always scored with the branch it was trained with.
    model = build_model(trainer, config, checkpoint['state_dict'], args.device)
    mass_encoding = config.get('mass_encoding', 'legacy')
    pool = PoolIndex(args.pool, args.pool_fp)
    pool_sha, pool_fp_sha = sha256_file(args.pool), sha256_file(args.pool_fp)
    if reference and (reference['pool_sha256'] != pool_sha or reference['pool_fp_sha256'] != pool_fp_sha):
        raise ValueError('Frozen evaluation reference uses different candidates or fingerprints')
    if pool.nbits != config['nbits']:
        raise ValueError('Pool/checkpoint fingerprint dimensions differ')
    records = {'development': [], 'test': []}
    selected_method = reference['selected_on_development'] if reference else None
    if reference and selected_method not in METHODS:
        raise ValueError('Unknown frozen scoring method')
    development_methods = (selected_method,) if reference else METHODS
    for part in ('development', 'test'):
        methods = development_methods if part == 'development' else tuple(dict.fromkeys(('cosine', selected_method)))
        for number, key in enumerate(partitions[part]):
            rows = spectra.get(key, [])
            record = {'key': key, 'spectra': len(rows), 'adducts': sorted({r['adduct'] for r in rows}),
                      'libraries': sorted({r['library'] for r in rows}), 'truth_in_window': False,
                      'ranks': {method: None for method in methods}, 'candidates': {}, 'window_size': 0}
            if rows:
                logits = infer_logits(model, trainer, rows, config['adduct_vocab'], args.device, args.batch_size).mean(axis=0)
                mass = float(np.median([neutral_mass(r['precursor_mz'], r['adduct']) for r in rows]))
                indices = pool.window(mass, args.ppm)
                record.update(neutral_mass=mass, window_size=len(indices))
                record['truth_in_window'] = any(pool.key(i) == key for i in indices)
                bits = pool.bits(indices)
                for method in methods:
                    ranked = rank_window(pool, indices, score_candidates(logits, bits, method, pos_weight))
                    record['candidates'][method] = ranked
                    record['ranks'][method] = next((i for i, item in enumerate(ranked, 1) if item['key'] == key), None)
            records[part].append(record)
            if (number + 1) % 50 == 0:
                print(f'{part}: {number + 1}/{len(partitions[part])} molecules', flush=True)
        if part == 'development' and not reference:
            selected_method = max(METHODS, key=lambda method: summarize(records[part], method)['mrr25'])
            print('Development selected score rule:', selected_method, flush=True)
    report = {'schema': 'fp-transformer-molecular-eval/2',
              'checkpoint_sha256': sha256_file(args.checkpoint), 'checkpoint': str(args.checkpoint),
              'evaluation_source_sha256': evaluation_source_sha256, 'trainer_source_sha256': trainer.loaded_source_sha256,
              'peak_selection_policy': trainer.PEAK_SELECTION_POLICY,
              'checkpoint_training_peak_selection_policy': config.get('peak_selection_policy'),
              'runtime_versions': {'python': sys.version, 'executable': sys.executable,
                                   'rdkit': rdkit.__version__, 'torch': torch.__version__,
                                   'numpy': np.__version__},
              'pool_sha256': pool_sha, 'pool_fp_sha256': pool_fp_sha,
              'split_audit': audit, 'legacy_ancestry_policy': 'exclude full eligible legacy training union',
              'mass_encoding': mass_encoding, 'mass_encoder': trainer.mass_encoder_report(mass_encoding),
              'pos_weight': pos_weight, 'ppm': args.ppm, 'aggregation': 'mean logits; median adduct-corrected mass',
              'selected_on_development': selected_method,
              'score_selection_reference_sha256': sha256_file(args.reference_report) if reference else None,
              'development': {m: summarize(records['development'], m) for m in development_methods},
              'test': {m: summarize(records['test'], m) for m in dict.fromkeys(('cosine', selected_method))},
              'test_paired': paired_interval(records['test'], selected_method) if selected_method != 'cosine' else None,
              'interpretation': 'Own-model heldout timsTOF ranking, not final pipeline or public LB; random chemical-domain split',
              'selection': partitions}
    for part, rs in records.items():
        (output / f'{part}_rankings.json').write_text(json.dumps(rs, indent=2) + '\n')
    (output / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'selection'}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-report',
                        help='reuse a previous report panel and selected score rule, without reselecting for this checkpoint')
    parser.add_argument('--train-parquet', default=str(ROOT / 'train.parquet'))
    parser.add_argument('--pool', default=str(ROOT / 'cache/pool.parquet'))
    parser.add_argument('--pool-fp', default=str(ROOT / 'cache/pool_fp.npy'))
    parser.add_argument('--identity-cache', default=str(IDENTITY_CACHE))
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--molecules', type=int, default=200, help='unique identities PER development/test partition')
    parser.add_argument('--pos-weight', type=float)
    parser.add_argument('--ppm', type=float, default=20.0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    evaluate_checkpoint(parser.parse_args())


if __name__ == '__main__':
    main()
