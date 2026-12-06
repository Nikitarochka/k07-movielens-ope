"""Проверки аналитического этапа: знаменатели, undefined, метрики и происхождение примеров."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from stage1 import evaluate_log, prepare_tasks, read_csv, write_csv
from stage3 import (ROOT, group_runs, load_runs, run, summarize,
                    verify_saved_metrics)
from stage2 import conditions


def sample(wis, naive=0.75):
    return {'wis': wis, 'naive': naive, 'ess': 0 if wis is None else 1,
            'wis_ci_low': None if wis is None else wis,
            'wis_ci_high': None if wis is None else wis,
            'naive_ci_low': 0.7, 'naive_ci_high': 0.8}


class SummaryTests(unittest.TestCase):
    def test_conditional_denominators_and_mse_decomposition(self):
        metric = summarize([sample(0), sample(0.5), sample(1), sample(None)], 'wis', 0.5)
        self.assertEqual(metric['runs_in_scope'], 4)
        self.assertEqual(metric['defined_runs'], 3)
        self.assertEqual(metric['undefined_fraction'], 0.25)
        self.assertEqual(metric['bias_defined'], 0)
        self.assertAlmostEqual(metric['variance_defined'], 1 / 6)
        self.assertAlmostEqual(metric['rmse_defined'], math.sqrt(1 / 6))
        self.assertAlmostEqual(metric['large_error_fraction_defined'], 2 / 3)
        self.assertAlmostEqual(metric['ci_coverage_defined'], 1 / 3)
        shifted = summarize([sample(0.6), sample(0.8)], 'wis', 0.5)
        self.assertAlmostEqual(shifted['bias_defined'], 0.2)
        self.assertAlmostEqual(shifted['variance_defined'], 0.01)
        self.assertAlmostEqual(shifted['rmse_defined'], math.sqrt(0.05))

    def test_no_support_is_not_zero_error(self):
        metric = summarize([sample(None), sample(None)], 'wis', 0.5)
        self.assertEqual(metric['undefined_fraction'], 1)
        self.assertTrue(metric['wis_unreliable'])
        for field in ('mean_estimate_defined', 'bias_defined', 'variance_defined',
                      'rmse_defined', 'ci_coverage_defined', 'large_error_fraction_defined'):
            self.assertIsNone(metric[field])

    def test_duplicate_repetition_is_rejected(self):
        rows = [dict(epsilon=0.5, events_per_user=100, repetition=0, spawn_key=str(i))
                for i in range(2)]
        with self.assertRaisesRegex(ValueError, 'repetition'):
            group_runs(rows, [(0.5, 100)], 2)


class Stage3IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.output = Path(cls.temp.name) / 'stage3'
        cls.summary = run(ROOT / 'data', ROOT / 'results', cls.output)
        cls.metrics = read_csv(cls.output / 'metrics.csv')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def assert_close_structure(self, actual, expected):
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_close_structure(actual[key], expected[key])
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_close_structure(left, right)
        elif isinstance(expected, float):
            self.assertTrue(math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-12),
                            f'{actual} != {expected}')
        else:
            self.assertEqual(actual, expected)

    def test_saved_analysis_is_reproducible(self):
        # Допуск учитывает округление между версиями NumPy и системами.
        for name in ('metrics.csv', 'error_cases.csv'):
            actual = read_csv(self.output / name)
            expected = read_csv(ROOT / 'results/stage3' / name)
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assertEqual(left.keys(), right.keys())
                for key in right:
                    with self.subTest(file=name, field=key):
                        try:
                            value = float(right[key])
                        except ValueError:
                            self.assertEqual(left[key], right[key])
                        else:
                            self.assert_close_structure(float(left[key]), value)
        saved = json.loads((ROOT / 'results/stage3/summary.json').read_text(encoding='utf-8'))
        self.assert_close_structure(self.summary, saved)
        checks = json.loads((self.output / 'checks.json').read_text(encoding='utf-8'))
        saved_checks = json.loads((ROOT / 'results/stage3/checks.json').read_text(encoding='utf-8'))
        self.assertTrue(checks['passed'])
        self.assertEqual(checks['checks'], saved_checks['checks'])
        self.assertEqual(set(checks['source_sha256']), set(saved_checks['source_sha256']))
        # SHA-256 относится к байтам текущего checkout: Git может менять CRLF/LF.
        for name, digest in checks['source_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(self.summary['source_runs'], {'stage1': 500, 'stage2': 5000})

    def test_baseline_comparison_uses_same_defined_runs(self):
        source = read_csv(ROOT / 'results/stage2/runs.csv')
        for epsilon, expected_count in [(0.001, 490), (0.0005, 431)]:
            paired = [r for r in source if float(r['epsilon']) == epsilon and r['wis'] != '']
            metric = next(r for r in self.metrics if r['stage'] == 'stage2'
                          and float(r['epsilon']) == epsilon and r['method'] == 'naive'
                          and r['run_scope'] == 'wis_defined_runs')
            self.assertEqual(int(metric['runs_in_scope']), expected_count)
            expected_rmse = math.sqrt(math.fsum((float(r['naive']) - .476) ** 2
                                                for r in paired) / len(paired))
            self.assertAlmostEqual(float(metric['rmse_defined']), expected_rmse, places=12)

    def test_exact_baseline_value_and_zero_overlap(self):
        # При epsilon=0 выбираются только 750 популярных пар: 527 успехов.
        metric = next(r for r in self.metrics if r['stage'] == 'stage2'
                      and float(r['epsilon']) == 0 and r['method'] == 'naive')
        self.assertAlmostEqual(float(metric['behavior_value']), 527 / 750)
        wis = next(r for r in self.metrics if r['stage'] == 'stage2'
                   and float(r['epsilon']) == 0 and r['method'] == 'wis')
        self.assertEqual(wis['defined_runs'], '0')
        self.assertEqual(wis['undefined_fraction'], '1.0')
        self.assertEqual(wis['rmse_defined'], '')

    def test_examples_can_be_replayed_from_root_seed_and_spawn_key(self):
        reward, _ = prepare_tasks(ROOT / 'data')
        examples = read_csv(self.output / 'error_cases.csv')
        selected = [examples[0], next(r for r in examples if r['selection'] == 'undefined_example'),
                    next(r for r in examples if r['epsilon'] == '0.005')]
        for example in selected:
            epsilon, n = float(example['epsilon']), int(example['events_per_user'])
            key = tuple(map(int, example['spawn_key'].split('.')))
            seed = np.random.SeedSequence(int(example['root_seed']), spawn_key=key)
            propensity = np.full(20, epsilon / 20)
            propensity[15:] += (1 - epsilon) / 5
            actions = np.random.default_rng(seed).choice(20, (len(reward), n), p=propensity)
            result, _, _ = evaluate_log(reward, propensity, actions)
            for name in ('wis', 'ess', 'naive'):
                if example[name] == '':
                    self.assertIsNone(result[name])
                else:
                    self.assertAlmostEqual(float(example[name]), result[name], places=12)

    def test_modified_saved_metric_is_rejected(self):
        configs = [json.loads((ROOT / f'configs/stage{i}.json').read_text()) for i in (1, 2)]
        rows1 = load_runs(ROOT / 'results/stage1/runs.csv', configs[0]['events_per_user'])
        rows2 = load_runs(ROOT / 'results/stage2/runs.csv', configs[1]['overlap_events_per_user'])
        groups1 = group_runs(rows1, [(configs[0]['epsilon'], configs[0]['events_per_user'])], 500)
        groups2 = group_runs(rows2, conditions(configs[1]), 500)
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            for stage in ('stage1', 'stage2'):
                (results / stage).mkdir()
                rows = read_csv(ROOT / 'results' / stage / 'metrics.csv')
                if stage == 'stage2':
                    rows[0]['rmse_defined'] = '0.9'
                write_csv(results / stage / 'metrics.csv', rows)
            with self.assertRaisesRegex(ValueError, 'rmse_defined'):
                verify_saved_metrics(groups1, groups2, configs, .476, results)

    def test_output_cannot_overwrite_previous_stages(self):
        for stage in ('stage1', 'stage2'):
            with self.assertRaisesRegex(ValueError, 'перезаписывать'):
                run(ROOT / 'data', ROOT / 'results', ROOT / 'results' / stage)


if __name__ == '__main__':
    unittest.main()
