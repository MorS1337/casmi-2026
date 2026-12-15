"""Replay conditional engine-2 rank-2 insertion without rerunning either public engine.

The score rule is selected on our model's development split, never on query labels.
The saved visible E006 fixture is engineering evidence only: public engines saw TRAIN.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

if __package__:
    from . import fp_transformer_eval as evaluation
else:
    import fp_transformer_eval as evaluation

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'artifacts/e006_reproduction_20261010/private_run'


def insert_rank2(tokens, candidate):
    """Preserve rank 1 and relative order; a metric alias consumes no extra slot."""
    identity = evaluation.metric_key(candidate)
    if not tokens or not identity or identity == evaluation.metric_key(tokens[0]):
        return list(tokens)
    ranked, seen = [], set()
    for smiles in tokens[:1] + [candidate] + tokens[1:]:
        key = evaluation.metric_key(smiles)
        if not key:
            raise ValueError(f'Invalid active baseline candidate: {smiles}')
        if key not in seen:
            ranked.append(smiles)
            seen.add(key)
        if len(ranked) == 25:
            break
    return ranked


def supported_rows(frame, vocabulary):
    rows = []
    for r in frame.to_dict('records'):
        if r['adduct'] not in vocabulary or r['ionization_mode'] != 'positive' or r['instrument_type'] != 'timsTOF':
            continue
        mz, intensity = r['ms2_mzs'], r['ms2_normalized_intensities']
        if mz is None or len(mz) < 2:
            continue
        if len(mz) != len(intensity):
            raise ValueError('Unaligned query peaks')
        evaluation.neutral_mass(r['precursor_mz'], r['adduct'])
        rows.append({'smiles': '', 'mz': np.asarray(mz, np.float32), 'it': np.asarray(intensity, np.float32),
                     'adduct': r['adduct'], 'mode': r['ionization_mode'], 'precursor_mz': r['precursor_mz']})
    return rows


def run(args):
    torch.set_num_threads(args.threads)
    paths = {'checkpoint': Path(args.checkpoint), 'baseline': Path(args.baseline_csv),
             'engine2': Path(args.engine2_json), 'queries': Path(args.query_parquet),
             'development_selection': Path(args.development_eval)}
    hashes = {name: evaluation.sha256_file(path) for name, path in paths.items()}
    selection = json.loads(paths['development_selection'].read_text())
    if selection['checkpoint_sha256'] != hashes['checkpoint']:
        raise ValueError('Development score selection belongs to a different checkpoint')
    method, pos_weight = selection['selected_on_development'], selection['pos_weight']
    if method not in evaluation.METHODS:
        raise ValueError('Unknown development-selected scoring method')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    control_path, treatment_path = out / 'control_rank2.csv', out / 'treatment_rank2.csv'
    if any(path.resolve() in {p.resolve() for p in paths.values()} for path in (control_path, treatment_path, out / 'arbitration.json')):
        raise ValueError('Output would overwrite an input')
    baseline = pd.read_csv(paths['baseline'], dtype=str, keep_default_na=False)
    if list(baseline.columns) != ['molecule_id', 'smiles'] or not baseline.molecule_id.is_unique:
        raise ValueError('Invalid baseline schema or duplicate molecule IDs')
    engine = json.loads(paths['engine2'].read_text())['engine2']
    queries = pq.read_table(paths['queries'], columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type',
                    'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
    queries['molecule_id'] = queries.molecule_id.astype(str)
    groups = {mid: frame for mid, frame in queries.groupby('molecule_id', sort=False)}
    checkpoint = torch.load(paths['checkpoint'], map_location='cpu', weights_only=False)
    config = checkpoint['config']
    if config.get('space', 'morgan2048') != 'morgan2048' or config['nbits'] != 2048:
        raise ValueError('Arbitration requires the measured Morgan2048 model')
    trainer = evaluation.load_trainer()
    model = evaluation.build_model(trainer, config, checkpoint['state_dict'], args.device)
    control, treatment, details = [], [], []
    for mid, value in baseline.itertuples(index=False, name=None):
        tokens = value.split(';')
        candidate_list = engine.get(mid, {}).get('smiles', [])
        record = {'molecule_id': mid, 'status': 'missing_engine2', 'spectra': 0}
        control_tokens = treatment_tokens = tokens
        if candidate_list:
            candidate = candidate_list[0]
            key = evaluation.metric_key(candidate) if candidate != 'CCO' else ''
            if not key:
                record['status'] = 'invalid_engine2_leader'
            elif key == evaluation.metric_key(tokens[0]):
                record['status'] = 'agreement'
            else:
                control_tokens = insert_rank2(tokens, candidate)
                rows = supported_rows(groups[mid], config['adduct_vocab']) if mid in groups else []
                record.update(status='unsupported_query' if mid in groups else 'missing_query', spectra=len(rows))
                if rows:
                    logits = evaluation.infer_logits(model, trainer, rows, config['adduct_vocab'], args.device).mean(axis=0)
                    bits = np.stack([trainer.morgan_bits(tokens[0]), trainer.morgan_bits(candidate)])
                    scores = evaluation.score_candidates(logits, bits, method, pos_weight)
                    promote = bool(scores[1] > scores[0])
                    treatment_tokens = control_tokens if promote else tokens
                    record.update(status='promote' if promote else 'keep', baseline_score=float(scores[0]),
                                  engine2_score=float(scores[1]), score_margin=float(scores[1] - scores[0]))
        if control_tokens[0] != tokens[0] or treatment_tokens[0] != tokens[0]:
            raise AssertionError('Arbitration changed rank 1')
        control_value, treatment_value = ';'.join(control_tokens), ';'.join(treatment_tokens)
        record.update(control_changed=control_value != value, treatment_changed=treatment_value != value,
                      arms_differ=control_value != treatment_value)
        control.append((mid, control_value))
        treatment.append((mid, treatment_value))
        details.append(record)
    pd.DataFrame(control, columns=baseline.columns).to_csv(control_path, index=False)
    pd.DataFrame(treatment, columns=baseline.columns).to_csv(treatment_path, index=False)
    if evaluation.sha256_file(paths['baseline']) != hashes['baseline']:
        raise AssertionError('Baseline was modified')
    from collections import Counter
    report = {'schema': 'fp-transformer-arbitration/2', 'evidence_class': 'engineering_only',
              'quality_evaluable_molecules': 0,
              'quality_blocker': 'Saved visible fixture overlaps TRAIN seen by the public engines; no independent pipeline labels',
              'truth_used_for_action': False, 'score_method_selected_on_development': method,
              'input_sha256': hashes, 'trainer_source_sha256': trainer.loaded_source_sha256,
              'source_sha256': evaluation.sha256_file(__file__),
              'rows': len(baseline), 'status_counts': dict(Counter(r['status'] for r in details)),
              'control_changed': sum(r['control_changed'] for r in details),
              'treatment_changed': sum(r['treatment_changed'] for r in details),
              'arms_differ': sum(r['arms_differ'] for r in details), 'changed_top1': 0,
              'output_sha256': {'control': evaluation.sha256_file(control_path),
                                'treatment': evaluation.sha256_file(treatment_path)}, 'details': details}
    (out / 'arbitration.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'details'}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--development-eval', required=True)
    parser.add_argument('--baseline-csv', default=str(FIXTURE / 'submission.csv'))
    parser.add_argument('--engine2-json', default=str(FIXTURE / 'e004_candidate_inputs.json'))
    parser.add_argument('--query-parquet', default=str(ROOT / 'test.parquet'))
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
