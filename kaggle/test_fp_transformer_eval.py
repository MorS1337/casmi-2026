"""Regression coverage for molecule identity, adduct windows and ranking denominators."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors

from kaggle.fp_transformer_eval import (
    ADDUCT_DELTAS, PoolIndex, canonical_key, legacy_train, metric_key, neutral_mass,
    rank_window, score_candidates, split_rows, summarize,
)


class PeakFeaturizationTest(unittest.TestCase):
    def test_cutoff_ties_keep_high_intensity_then_low_mass_independent_of_order(self):
        from kaggle.fp_transformer_train import MAX_PEAKS, PPM_HIGH, featurize
        mz = np.arange(1, MAX_PEAKS + 6, dtype=np.float32)
        intensity = np.full(len(mz), .5, np.float32)
        intensity[-1] = 1.
        expected_mz = np.concatenate((mz[:MAX_PEAKS - 1], mz[-1:]))
        expected_intensity = np.concatenate((intensity[:MAX_PEAKS - 1], intensity[-1:]))
        permutations = (np.arange(len(mz)), np.arange(len(mz))[::-1],
                        np.random.default_rng(123).permutation(len(mz)))
        for order in permutations:
            features, selected_intensity = featurize(
                {'mz': mz[order], 'it': intensity[order], 'precursor_mz': 300.})
            np.testing.assert_array_equal(features[:, 0], expected_mz / PPM_HIGH)
            np.testing.assert_array_equal(selected_intensity, expected_intensity)
            np.testing.assert_array_equal(features[:, 1], np.log1p(expected_intensity))

    def test_short_duplicate_mass_spectra_have_canonical_tokens_and_aligned_intensities(self):
        import itertools
        from kaggle.fp_transformer_train import PPM_HIGH, featurize
        mz = np.array([20., 20., 25., 20.], np.float32)
        intensity = np.array([.2, .9, .4, .9], np.float32)
        expected_intensity = np.array([.9, .9, .2, .4], np.float32)
        for order in itertools.permutations(range(len(mz))):
            features, selected_intensity = featurize(
                {'mz': mz[list(order)], 'it': intensity[list(order)], 'precursor_mz': 100.})
            np.testing.assert_array_equal(features[:, 0], np.array([20., 20., 20., 25.], np.float32) / PPM_HIGH)
            np.testing.assert_array_equal(selected_intensity, expected_intensity)
            np.testing.assert_array_equal(features[:, 1], np.log1p(expected_intensity))


class MolecularEvaluationTest(unittest.TestCase):
    def test_both_adducts_retrieve_the_same_neutral_structure(self):
        smiles = 'CC(=O)Oc1ccccc1C(=O)O'
        mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(smiles))
        with tempfile.TemporaryDirectory() as directory:
            pool_path, bits_path = Path(directory) / 'pool.parquet', Path(directory) / 'fp.npy'
            pq.write_table(pa.table({'smiles': [smiles], 'mass': [mass]}), pool_path)
            np.save(bits_path, np.zeros((1, 256), np.uint8))
            pool = PoolIndex(pool_path, bits_path)
            # Independent physical constants, not a round trip through the implementation table.
            for adduct, delta in (('[M+H]+', 1.007276452320935), ('[M+Na]+', 22.989220702090936)):
                with self.subTest(adduct=adduct):
                    indices = pool.window(neutral_mass(mass + delta, adduct), 20)
                    self.assertEqual(indices.tolist(), [0])
                    self.assertEqual(pool.key(indices[0]), metric_key(smiles))
            with self.assertRaises(ValueError):
                neutral_mass(mass, '[M-H]-')

    def test_tautomer_crossing_legacy_split_is_never_held_out(self):
        keto, enol = 'CCCCCCCCCCC(=O)C', 'CCCCCCCCCCC(O)=C'
        self.assertNotEqual(legacy_train(canonical_key(keto)), legacy_train(canonical_key(enol)))
        self.assertEqual(metric_key(keto), metric_key(enol))
        splits, audit = split_rows([{'smiles': keto}, {'smiles': enol}])
        self.assertEqual({r['smiles'] for r in splits['train']}, {keto, enol})
        self.assertEqual(splits['development'], [])
        self.assertEqual(splits['test'], [])
        self.assertEqual(audit['mixed_legacy_groups_excluded_from_holdout'], 1)

    def test_metric_duplicates_do_not_consume_top25_slots(self):
        smiles = ['CC(=O)C', 'C=C(O)C', 'CCO']
        with tempfile.TemporaryDirectory() as directory:
            pool_path, bits_path = Path(directory) / 'pool.parquet', Path(directory) / 'fp.npy'
            pq.write_table(pa.table({'smiles': smiles, 'mass': [58.0, 58.0, 46.0]}), pool_path)
            np.save(bits_path, np.zeros((3, 256), np.uint8))
            pool = PoolIndex(pool_path, bits_path)
            ranked = rank_window(pool, np.array([0, 1, 2]), np.array([3.0, 2.0, 1.0]))
            self.assertEqual([r['key'] for r in ranked], [metric_key(smiles[0]), metric_key(smiles[2])])

    def test_empty_window_counts_as_failure_not_removed_denominator(self):
        rows = [{'truth_in_window': True, 'ranks': {'cosine': 1}},
                {'truth_in_window': False, 'ranks': {'cosine': None}}]
        result = summarize(rows, 'cosine')
        self.assertEqual(result['mrr25'], .5)
        self.assertEqual(result['candidate_coverage'], .5)
        self.assertEqual(result['conditional_mrr25'], 1.)
        self.assertEqual(result['molecules'], 2)

    def test_positive_weight_correction_removes_extra_bit_reward(self):
        logits = np.array([2., -.1], np.float32) + np.log(4.)
        candidates = np.array([[1., 0.], [1., 1.]], np.float32)
        self.assertGreater(score_candidates(logits, candidates, 'logit', 4)[1],
                           score_candidates(logits, candidates, 'logit', 4)[0])
        corrected = score_candidates(logits, candidates, 'corrected_logit', 4)
        np.testing.assert_allclose(corrected, [2., 1.9], atol=1e-6)
        self.assertGreater(corrected[0], corrected[1])

    def test_arbitration_preserves_winner_and_drops_only_displaced_tail(self):
        from kaggle.fp_transformer_arbitrate import insert_rank2
        tokens = ['C' * n for n in range(1, 26)]
        result = insert_rank2(tokens, 'CCN')
        self.assertEqual(result, tokens[:1] + ['CCN'] + tokens[1:24])
        self.assertEqual(insert_rank2(tokens, 'C'), tokens)

    def test_arbitration_existing_metric_alias_uses_one_slot(self):
        from kaggle.fp_transformer_arbitrate import insert_rank2
        result = insert_rank2(['CCO', 'CCN', 'CCC'], 'NCC')
        self.assertEqual([metric_key(s) for s in result],
                         [metric_key(s) for s in ['CCO', 'CCN', 'CCC']])

    def test_ranking_gradient_favors_truth_and_empty_rows_have_zero_gradient(self):
        import torch
        from types import SimpleNamespace
        from kaggle.fp_transformer_train import ranking_loss
        logits = torch.tensor([[-1., 2.], [1., -1.]], requires_grad=True)
        targets = torch.tensor([[1., 0.], [1., 0.]])
        bits = np.array([[0., 1.], [1., 1.]], np.float32)
        pool = SimpleNamespace(bits=lambda indices: bits[indices], key=lambda index: 'negative')
        indices = [np.array([0, 1]), np.array([], dtype=int)]
        loss, stats = ranking_loss(logits, targets, pool, indices, ['truth', 'truth'], 'logit', 1)
        loss.backward()
        self.assertLess(logits.grad[0, 0].item(), 0)
        self.assertGreater(logits.grad[0, 1].item(), 0)
        self.assertEqual(logits.grad[1].abs().sum().item(), 0)
        self.assertEqual(stats['negatives'], 1)
        empty_logits = torch.zeros((1, 2), requires_grad=True)
        empty_loss, _ = ranking_loss(empty_logits, targets[:1], pool, indices[1:], ['truth'], 'logit', 1)
        empty_loss.backward()
        self.assertEqual(empty_loss.item(), 0)
        self.assertEqual(empty_logits.grad.abs().sum().item(), 0)

    def test_mining_excludes_truth_tautomers_and_respects_each_observed_mass(self):
        import torch
        from kaggle.fp_transformer_train import MassWindowCache, ranking_loss
        with tempfile.TemporaryDirectory() as directory:
            pool_path, bits_path = Path(directory) / 'pool.parquet', Path(directory) / 'fp.npy'
            pq.write_table(pa.table({'smiles': ['CC(=O)C', 'C=C(O)C', 'CCO', 'CCN'],
                                    'mass': [200., 200., 199.997, 200.005]}), pool_path)
            # Truth aliases score 5, genuine negatives score 2 and -1.
            bits = np.array([[1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0],
                             [0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]], np.uint8)
            np.save(bits_path, np.packbits(bits, axis=1))
            pool = PoolIndex(pool_path, bits_path)
            windows = MassWindowCache(pool, 20., 2)
            truth = metric_key('CC(=O)C')
            logits = torch.tensor([[3., 2., -1., 0., 0., 0., 0., 0.]], requires_grad=True)
            targets = torch.tensor([[1., 0., 0., 0., 0., 0., 0., 0.]])
            for mass, negative_score in ((200., 2.), (200.002, -1.)):
                loss, stats = ranking_loss(logits, targets, pool, [windows.get(mass)],
                                           [truth], 'logit', 1)
                self.assertAlmostEqual(loss.item(), torch.nn.functional.softplus(
                    torch.tensor(negative_score - 3.)).item(), places=6)
                self.assertEqual(stats['negatives'], 1)
            no_negative, _ = ranking_loss(logits, targets, pool, [np.array([0, 1])],
                                          [truth], 'logit', 2)
            no_negative.backward()
            self.assertEqual(no_negative.item(), 0.)
            self.assertEqual(logits.grad.abs().sum().item(), 0.)

    def test_duplicate_negative_identity_does_not_change_loss_or_gradient(self):
        import torch
        from types import SimpleNamespace
        from kaggle.fp_transformer_train import ranking_loss
        bits = np.array([[0., 1.], [0., 1.]], np.float32)
        pool = SimpleNamespace(bits=lambda indices: bits[indices], key=lambda index: 'same-negative')
        target = torch.tensor([[1., 0.]])
        results = []
        for indices in (np.array([0]), np.array([0, 1])):
            logits = torch.tensor([[0.4, -0.2]], requires_grad=True)
            loss, stats = ranking_loss(logits, target, pool, [indices], ['truth'], 'logit', 32)
            loss.backward()
            results.append((loss.detach(), logits.grad.clone()))
            self.assertEqual(stats['negatives'], 1)
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)

    def test_formula_quota_uses_distinct_negatives_and_backfills_missing_class(self):
        from types import SimpleNamespace
        from kaggle.fp_transformer_train import select_hard_negatives
        keys = ['truth', 'a', 'a', 'b', 'c', 'd']
        formulas = ['S', 'S', 'S', 'S', 'D', 'D']
        pool = SimpleNamespace(key=lambda index: keys[index], formula=lambda index: formulas[index])
        indices = np.arange(6)
        balanced, _ = select_hard_negatives(pool, indices, np.arange(6), 'truth', 3, 1, 'S')
        self.assertEqual(balanced, [1, 4, 5])
        control, _ = select_hard_negatives(pool, indices, np.arange(6), 'truth', 3)
        self.assertEqual(control, [1, 3, 4])
        short, _ = select_hard_negatives(pool, indices[:4], np.arange(4), 'truth', 3, 1, 'S')
        self.assertEqual(short, [1, 3])
        other_only, _ = select_hard_negatives(pool, indices[4:], np.arange(2), 'truth', 3, 1, 'S')
        self.assertEqual(other_only, [0, 1])

    def test_hard_negative_score_ties_use_physical_pool_index(self):
        import torch
        from types import SimpleNamespace
        from kaggle.fp_transformer_train import ranking_loss
        bits = np.array([[1., 0.], [0., 1.]], np.float32)
        pool = SimpleNamespace(bits=lambda indices: bits[indices], key=lambda index: str(index))
        logits = torch.zeros((1, 2), requires_grad=True)
        loss, _ = ranking_loss(logits, torch.ones((1, 2)), pool, [np.array([1, 0])],
                               ['truth'], 'logit', 1)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[0., -0.5]]), rtol=0, atol=0)

    def test_official_metric_runtime_preserves_complex_tautomer_identity(self):
        from unittest.mock import patch
        from kaggle import fp_transformer_eval as evaluation
        smiles = 'C[C@H]1CC(=O)N2CCCC3=C(CCC2)C(=O)C=C(C1)O3'
        self.assertEqual(metric_key(smiles), 'PQQVTCJNCABDCQ')
        # A different RDKit release maps this exact structure to UYBUYLHDFVTWEU.
        # Refuse it before opening a pool rather than silently mixing answer identities.
        with patch.object(evaluation.rdkit, '__version__', '2026.03.6'):
            with self.assertRaises(RuntimeError):
                PoolIndex('unused.parquet', 'unused.npy')

    def test_unversioned_or_mismatched_identity_cache_is_not_reused_or_overwritten(self):
        from kaggle import fp_transformer_eval as evaluation
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / 'train.parquet'
            cache = Path(directory) / 'identities.json'
            pq.write_table(pa.table({
                'normalized_smiles': ['CCO'], 'instrument_type': ['timsTOF'],
                'ionization_mode': ['positive'], 'adduct': ['[M+H]+'],
                'precursor_mz': [47.04914], 'num_peaks': [3], 'ingest_lib': ['fixture'],
            }), train)
            groups, _, _ = evaluation.metadata_inventory(train, cache, workers=1)
            self.assertEqual(set(groups), {metric_key('CCO')})
            valid = json.loads(cache.read_text())
            for version in (None, '2026.03.6'):
                with self.subTest(version=version):
                    invalid = {**valid, 'rdkit_version': version}
                    cache.write_text(json.dumps(invalid))
                    before = cache.read_bytes()
                    with self.assertRaises(ValueError):
                        evaluation.metadata_inventory(train, cache, workers=1)
                    self.assertEqual(cache.read_bytes(), before)


class MassEncodingTest(unittest.TestCase):
    """Opt-in Fourier m/z branch: legacy parity, fixed parameters and explicit load rules."""

    ADDUCTS = {'[M+H]+': 0, '[M+Na]+': 1}
    MODEL = {'d_model': 32, 'layers': 1, 'heads': 4, 'nbits': 16, 'adducts': len(ADDUCTS)}

    def build(self, encoding):
        from kaggle.fp_transformer_train import SpectrumFpNet
        return SpectrumFpNet(mass_encoding=encoding, **self.MODEL)

    def checkpoint_config(self, encoding):
        """A warm-start config fixture shaped like a real checkpoint.

        validate_warmstart compares the config against the fixed trainer ARCH constants (and the run's
        nbits/space/max_peaks/adduct vocabulary), so this fixture uses those exact values and is
        independent from the tiny forward-pass MODEL above.
        """
        from kaggle.fp_transformer_train import ARCH, MAX_PEAKS, mass_encoder_report
        return {**ARCH, 'nbits': 2048, 'space': 'morgan2048', 'max_peaks': MAX_PEAKS,
                'adduct_vocab': self.ADDUCTS, 'mass_encoding': encoding,
                'mass_encoder': mass_encoder_report(encoding)}

    def legacy_config(self):
        """A real pre-experiment checkpoint config: the ARCH fields, no mass-encoding keys at all."""
        return {k: v for k, v in self.checkpoint_config('legacy').items()
                if k not in ('mass_encoding', 'mass_encoder')}

    def probe(self):
        """A small deterministic batch: two rows, real peaks only in the first eight slots."""
        import torch
        from kaggle.fp_transformer_train import INPUT_FEATURES, MAX_PEAKS, PPM_HIGH
        torch.manual_seed(0)
        peaks = 8
        feats = torch.zeros(2, MAX_PEAKS, INPUT_FEATURES)
        feats[:, :peaks, 0] = torch.linspace(50., 900., peaks) / PPM_HIGH
        feats[:, :peaks, 1] = torch.rand(2, peaks) * 3
        feats[:, :peaks, 6] = 0.6
        mask = torch.ones(2, MAX_PEAKS, dtype=torch.bool)
        mask[:, :peaks] = False
        return feats, mask, torch.tensor([0, 1]), torch.tensor([1, 0])

    @staticmethod
    def logits(model, probe):
        import torch
        with torch.no_grad():
            return model(*probe)


    def test_fourier_construction_does_not_consume_rng(self):
        import torch
        from kaggle.fp_transformer_train import SpectrumFpNet
        torch.manual_seed(17)
        legacy = SpectrumFpNet(**self.MODEL)
        after_legacy = torch.get_rng_state()
        torch.manual_seed(17)
        fourier = SpectrumFpNet(mass_encoding='fourier', **self.MODEL)
        # Identical stream after construction: paired legacy/fourier runs keep the same dropout
        # masks, batch permutation and any other seeded draw.
        self.assertTrue(torch.equal(after_legacy, torch.get_rng_state()))
        for key, value in legacy.state_dict().items():
            self.assertTrue(torch.equal(value, fourier.state_dict()[key]), key)
        self.assertEqual(int(torch.count_nonzero(fourier.mass.weight)), 0)

    def test_fourier_branch_reacts_to_a_small_mz_shift_under_a_known_projection(self):
        """The new branch is a live function of m/z, not a constant decoration."""
        import math
        import torch
        from kaggle.fp_transformer_train import INPUT_FEATURES, PPM_HIGH, fourier_mz_features
        model = self.build('fourier')
        with torch.no_grad():
            model.mass.weight.zero_()
            # The shortest period resolves a 1 mDa shift into a substantial phase change.
            model.mass.weight[0, 0] = 1.0
        feats = torch.zeros(1, 1, INPUT_FEATURES)
        feats[0, 0, 0] = 125.0 / PPM_HIGH
        shifted = feats.clone()
        shifted[0, 0, 0] = 125.001 / PPM_HIGH          # 1 mDa, far below the ppm window
        with torch.no_grad():
            plain = model.mass(fourier_mz_features(feats, model.mass_angular_frequency))[0, 0, 0]
            moved = model.mass(fourier_mz_features(shifted, model.mass_angular_frequency))[0, 0, 0]
        self.assertAlmostEqual(float(plain), 0., delta=0.01)
        expected = math.sin(2 * math.pi * 0.001 / 0.01)
        self.assertAlmostEqual(float(moved - plain), expected, delta=0.01)

    def test_legacy_checkpoint_upgraded_to_fourier_starts_identical(self):
        import torch
        from kaggle.fp_transformer_train import (MAX_PEAKS, SpectrumFpNet, load_warmstart_state,
                                                 validate_warmstart)
        torch.manual_seed(5)
        legacy = SpectrumFpNet(**self.MODEL).eval()
        state = legacy.state_dict()
        validate_warmstart(self.legacy_config(), 2048, 'morgan2048', self.ADDUCTS, 'fourier')
        torch.manual_seed(99)                       # a different stream: the zero branch must not matter
        upgraded = SpectrumFpNet(mass_encoding='fourier', **self.MODEL).eval()
        self.assertEqual(load_warmstart_state(upgraded, state, 'legacy', 'fourier'), ['mass.weight'])
        probe = self.probe()
        self.assertTrue(torch.equal(self.logits(legacy, probe), self.logits(upgraded, probe)))
        # The branch is a live path, not a decorative module: a nonzero projection moves the outputs.
        with torch.no_grad():
            upgraded.mass.weight.fill_(0.25)
        moved = self.logits(upgraded, probe)
        self.assertFalse(torch.equal(self.logits(legacy, probe), moved))
        self.assertTrue(bool(torch.isfinite(moved).all()))

    def test_mass_encoding_mismatches_are_refused(self):
        import torch
        from kaggle.fp_transformer_train import (SpectrumFpNet, load_warmstart_state,
                                                 mass_encoder_report, validate_warmstart)
        with self.assertRaises(SystemExit):            # fourier -> legacy drops a trained branch
            validate_warmstart(self.checkpoint_config('fourier'), 2048, 'morgan2048', self.ADDUCTS,
                               'legacy')
        drifted = {**self.checkpoint_config('fourier'),
                   'mass_encoder': {**mass_encoder_report('fourier'), 'periods': 32}}
        with self.assertRaises(SystemExit):            # silent parameter drift inside fourier
            validate_warmstart(drifted, 2048, 'morgan2048', self.ADDUCTS, 'fourier')
        with self.assertRaises(SystemExit):            # unknown recorded encoding
            validate_warmstart({**self.checkpoint_config('fourier'), 'mass_encoding': 'linear'},
                               2048, 'morgan2048', self.ADDUCTS, 'fourier')
        # Legacy warm starts stay valid, with or without the new config keys, and are the valid
        # source of the upgrade.
        validate_warmstart(self.legacy_config(), 2048, 'morgan2048', self.ADDUCTS, 'legacy')
        validate_warmstart(self.checkpoint_config('legacy'), 2048, 'morgan2048', self.ADDUCTS, 'legacy')
        validate_warmstart(self.checkpoint_config('legacy'), 2048, 'morgan2048', self.ADDUCTS, 'fourier')
        torch.manual_seed(31)
        fourier_state = dict(SpectrumFpNet(mass_encoding='fourier', **self.MODEL).state_dict())
        self.assertEqual(load_warmstart_state(SpectrumFpNet(mass_encoding='fourier', **self.MODEL),
                                              fourier_state, 'fourier', 'fourier'), [])
        self.assertEqual(load_warmstart_state(SpectrumFpNet(**self.MODEL),
                                              dict(SpectrumFpNet(**self.MODEL).state_dict()),
                                              'legacy', 'legacy'), [])
        with self.assertRaises(SystemExit):            # downgrade refused before copying weights
            load_warmstart_state(SpectrumFpNet(**self.MODEL), fourier_state, 'fourier', 'legacy')
        legacy_state = dict(SpectrumFpNet(**self.MODEL).state_dict())
        with self.assertRaises(SystemExit):            # upgrade may omit exactly the zero branch
            load_warmstart_state(SpectrumFpNet(mass_encoding='fourier', **self.MODEL),
                                 {k: v for k, v in legacy_state.items() if k != 'inp.bias'},
                                 'legacy', 'fourier')
        with self.assertRaises(SystemExit):            # unexpected keys cannot be ignored
            load_warmstart_state(SpectrumFpNet(mass_encoding='fourier', **self.MODEL),
                                 {**legacy_state, 'alias.weight': torch.zeros(1)}, 'legacy', 'fourier')

    def test_fourier_checkpoint_roundtrips_through_the_evaluator_config(self):
        import torch
        from kaggle.fp_transformer_eval import build_model, load_trainer
        from kaggle.fp_transformer_train import mass_encoder_report
        torch.manual_seed(23)
        trained = self.build('fourier')
        with torch.no_grad():
            trained.mass.weight.normal_()           # a trained branch is not the zero branch any more
        probe = self.probe()
        # Tiny dims keep this a fast CPU test; the config records exactly the keys the trainer writes.
        config = {'d_model': self.MODEL['d_model'], 'layers': self.MODEL['layers'],
                  'heads': self.MODEL['heads'], 'nbits': self.MODEL['nbits'], 'space': 'morgan2048',
                  'adduct_vocab': self.ADDUCTS, 'mass_encoding': 'fourier',
                  'mass_encoder': mass_encoder_report('fourier')}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fp_transformer.pt'
            torch.save({'state_dict': trained.state_dict(), 'config': config}, path)
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        trainer = load_trainer()
        restored = build_model(trainer, checkpoint['config'], checkpoint['state_dict'], 'cpu')
        self.assertEqual(restored.mass_encoding, 'fourier')
        self.assertTrue(torch.equal(self.logits(trained.eval(), probe), self.logits(restored, probe)))
        # A missing encoding means legacy, and the state of a fourier model is then refused, not
        # silently reloaded with an ignored branch (and vice versa).
        without_encoding = {k: v for k, v in config.items() if k != 'mass_encoding'}
        with self.assertRaises(RuntimeError):
            build_model(trainer, without_encoding, checkpoint['state_dict'], 'cpu')
        with self.assertRaises(RuntimeError):
            build_model(trainer, config, dict(self.build('legacy').state_dict()), 'cpu')
        with self.assertRaises(ValueError):
            build_model(trainer, {**config, 'mass_encoding': 'chebyshev'},
                        checkpoint['state_dict'], 'cpu')
        with self.assertRaises(ValueError):
            build_model(trainer, {**config, 'mass_encoder': {**config['mass_encoder'], 'period_low': 0.02}},
                        checkpoint['state_dict'], 'cpu')


class MultiViewTrainingTest(unittest.TestCase):
    """Paired views2 recipe: grouping boundaries, objective identity and CLI guards."""

    @staticmethod
    def rows(key_smiles):
        return [{'metric_key': key, 'smiles': smiles} for key, smiles in key_smiles]

    def test_singleton_groups_are_excluded_and_pairs_use_distinct_rows(self):
        import numpy as np
        from kaggle.fp_transformer_train import eligible_view_groups, iter_paired_epoch
        rows = self.rows([('k1', 'CCO'), ('k1', 'CCO'), ('k2', 'CCN')])
        groups, stats = eligible_view_groups(rows)
        self.assertEqual(list(groups), [('k1', 'CCO')])
        self.assertEqual(groups[('k1', 'CCO')], [0, 1])
        self.assertEqual(stats['eligible_groups'], 1)
        self.assertEqual(stats['excluded_singleton_groups'], 1)
        self.assertEqual(stats['excluded_singleton_rows'], 1)
        batches = list(iter_paired_epoch(list(groups), [groups[key] for key in groups], 1,
                                         np.random.default_rng(42)))
        self.assertEqual(len(batches), 1)
        ((key, chosen),) = batches[0]
        self.assertEqual(key, ('k1', 'CCO'))
        self.assertEqual(sorted(chosen), [0, 1])       # two distinct rows: never repeat a singleton

    def test_pair_epoch_keeps_full_batches_and_never_reuses_a_group(self):
        from kaggle.fp_transformer_train import iter_paired_epoch
        keys = [('a', 'CCO'), ('b', 'CCN'), ('c', 'CCC'), ('d', 'CCCO'), ('e', 'CCCN')]
        rows = [[0, 1], [2, 3], [4, 5, 6], [7, 8], [9, 10]]
        batches = list(iter_paired_epoch(keys, rows, 2, np.random.default_rng(42)))
        self.assertEqual(len(batches), 2)
        selected_keys = []
        for batch in batches:
            self.assertEqual(len(batch), 2)
            for key, chosen in batch:
                selected_keys.append(key)
                self.assertEqual(len(chosen), 2)
                self.assertNotEqual(chosen[0], chosen[1])
                self.assertTrue(set(chosen).issubset(rows[keys.index(key)]))
        self.assertEqual(len(set(selected_keys)), 4)

    def test_mean_logits_averages_raw_logits_not_per_view_losses(self):
        import torch
        from kaggle.fp_transformer_train import multi_view_loss
        logits = torch.tensor([[1., 3.], [2., 0.]], requires_grad=True)   # one pair, two views
        targets = torch.tensor([[1., 0.], [1., 0.]])
        mean_logits, mean_targets = multi_view_loss(logits, targets, 'mean-logits', 2)
        self.assertEqual(tuple(mean_logits.shape), (1, 2))
        torch.testing.assert_close(mean_logits, torch.tensor([[1.5, 1.5]]))
        torch.testing.assert_close(mean_targets, torch.tensor([[1., 0.]]))
        mean_logits.sum().backward()
        # Both views of the pair contribute (average of raw logits, not one representative row).
        torch.testing.assert_close(logits.grad, torch.full((2, 2), 0.5))
        # ...and it is NOT the mean of the per-view losses (BCE is nonlinear).
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        per_view = torch.stack([bce(logits.detach()[i], targets[i]) for i in range(2)]).mean()
        self.assertNotAlmostEqual(bce(mean_logits.detach(), mean_targets).item(),
                                  per_view.item(), places=6)
        control_logits = logits.detach().clone().requires_grad_()
        kept, kept_targets = multi_view_loss(control_logits, targets, 'per-spectrum', 2)
        bce(kept, kept_targets).backward()
        expected_gradient = (control_logits.detach().sigmoid() - targets) / targets.numel()
        torch.testing.assert_close(control_logits.grad, expected_gradient)
        self.assertFalse(torch.allclose(control_logits.grad[0], control_logits.grad[1]))
        with self.assertRaises(ValueError):
            multi_view_loss(control_logits, targets, 'mean-loss', 2)

    def test_conflicting_tautomer_targets_are_never_averaged(self):
        import torch
        from kaggle.fp_transformer_eval import metric_key
        from kaggle.fp_transformer_train import eligible_view_groups, multi_view_loss
        keto, enol = 'CCCCCCCCCCC(=O)C', 'CCCCCCCCCCC(O)=C'
        self.assertEqual(metric_key(keto), metric_key(enol))
        groups, stats = eligible_view_groups(self.rows([(metric_key(keto), keto),
                                                         (metric_key(keto), enol)]))
        self.assertEqual(groups, {})                   # conflicting tautomers stay separate
        self.assertEqual(stats['excluded_singleton_groups'], 2)
        groups, _ = eligible_view_groups(self.rows([(metric_key(keto), keto),
                                                    (metric_key(keto), keto)]))
        self.assertEqual(list(groups), [(metric_key(keto), keto)])
        # Identical normalized SMILES pin one target per pair, so the representative is exact.
        targets = torch.tensor([[1., 0.], [1., 0.]])
        _, picked = multi_view_loss(torch.zeros(2, 2), targets, 'mean-logits', 2)
        self.assertTrue(torch.equal(picked, targets[0:1]))

    def test_invalid_view_cli_and_short_cohort_are_refused(self):
        import contextlib
        import io
        import sys
        from kaggle import fp_transformer_train as trainer
        original = sys.argv

        def cli(argv):
            sys.argv = ['fp_transformer_train.py'] + argv
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        trainer.main()
                    self.assertEqual(raised.exception.code, 2)
            finally:
                sys.argv = original

        cli(['--view-objective', 'mean-logits'])                  # mean-logits needs views 2
        cli(['--views-per-molecule', '2', '--batch-size', '3'])    # odd observation count
        cli(['--view-objective', 'bogus'])                         # unknown objective choice
        with self.assertRaises(SystemExit):
            trainer.build_view_cohort(self.rows([('k1', 'CCO'), ('k1', 'CCO')]), 64)


if __name__ == '__main__':
    unittest.main()
