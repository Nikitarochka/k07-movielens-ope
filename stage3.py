"""Этап 3: анализ сохранённых запусков, без новых симуляций и изменения этапов 1–2."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from stage1 import ROOT, prepare_tasks, read_csv, write_csv
from stage2 import conditions

ERROR_THRESHOLD = 0.10
UNDEFINED_THRESHOLD = 0.05
EXAMPLES_PER_CONDITION = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, label):
    if expected is None:
        require(actual in ('', None), f'{label}: ожидалось пустое значение')
    else:
        require(actual not in ('', None) and math.isclose(
            float(actual), expected, rel_tol=1e-10, abs_tol=1e-12),
            f'{label}: {actual} != {expected}')


def load_runs(path, default_n):
    rows = read_csv(path)
    for row in rows:
        row['events_per_user'] = int(row.get('events_per_user', default_n))
        for key in ('repetition', 'target_events', 'users_without_target'):
            row[key] = int(row[key])
        for key in ('epsilon', 'wis', 'naive', 'ess', 'wis_ci_low',
                    'wis_ci_high', 'naive_ci_low', 'naive_ci_high'):
            row[key] = float(row[key]) if row[key] != '' else None
            require(row[key] is None or math.isfinite(row[key]), f'{path}: {key} не конечен')
        require(0 <= row['naive'] <= 1, f'{path}: недопустимый naive')
        defined = row['wis'] is not None
        require(defined == (row['target_events'] > 0), f'{path}: неверная обработка undefined')
        require(defined == (row['wis_ci_low'] is not None)
                == (row['wis_ci_high'] is not None), f'{path}: неверный интервал WIS')
        require(not defined or 0 <= row['wis'] <= 1, f'{path}: недопустимый WIS')
        compare(row['ess'], row['target_events'], f'{path}: ESS = число целевых событий')
    return rows


def group_runs(rows, expected_conditions, repetitions):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['epsilon'], row['events_per_user'])].append(row)
    require(set(groups) == set(expected_conditions), 'Набор условий не совпал с конфигурацией')
    for key, group in groups.items():
        require(len(group) == repetitions, f'{key}: неверное число запусков')
        require({r['repetition'] for r in group} == set(range(repetitions)),
                f'{key}: повторяющиеся или отсутствующие repetition')
        require(len({r['spawn_key'] for r in group}) == repetitions,
                f'{key}: повторяющиеся spawn_key')
    return groups


def summarize(rows, method, oracle):
    """Все показатели *_defined условны на существовании оценки; ddof=0 для MSE."""
    require(bool(rows), 'Пустая область сравнения')
    defined = [row for row in rows if row[method] is not None]
    values = np.array([row[method] for row in defined], dtype=float)
    errors = values - oracle
    result = {
        'runs_in_scope': len(rows), 'defined_runs': len(defined),
        'undefined_runs': len(rows) - len(defined),
        'undefined_fraction': 1 - len(defined) / len(rows),
        'mean_estimate_defined': None, 'bias_defined': None,
        'variance_defined': None, 'sd_defined': None, 'rmse_defined': None,
        'mae_defined': None, 'large_error_fraction_defined': None,
        'ci_coverage_defined': None,
        'mean_ess_scope': float(np.mean([row['ess'] for row in rows])),
        'wis_unreliable': None,
    }
    if len(defined):
        result.update(
            mean_estimate_defined=float(values.mean()), bias_defined=float(errors.mean()),
            variance_defined=float(values.var(ddof=0)), sd_defined=float(values.std(ddof=0)),
            rmse_defined=float(np.sqrt(np.mean(errors ** 2))),
            mae_defined=float(np.abs(errors).mean()),
            large_error_fraction_defined=float(np.mean(np.abs(errors) >= ERROR_THRESHOLD)),
            ci_coverage_defined=float(np.mean([
                row[f'{method}_ci_low'] <= oracle <= row[f'{method}_ci_high']
                for row in defined])),
        )
        compare(result['rmse_defined'] ** 2,
                result['bias_defined'] ** 2 + result['variance_defined'], 'Разложение MSE')
    if method == 'wis':
        result['wis_unreliable'] = (not defined or result['rmse_defined'] >= ERROR_THRESHOLD
                                    or result['undefined_fraction'] >= UNDEFINED_THRESHOLD)
    return result


def bootstrap(errors, indices, confidence):
    alpha = (1 - confidence) / 2
    return (np.quantile(np.sqrt(np.mean(errors[indices] ** 2, axis=1)), [alpha, 1 - alpha]),
            np.quantile(np.mean(errors[indices], axis=1), [alpha, 1 - alpha]))


def verify_saved_metrics(stage1_groups, stage2_groups, configs, oracle, results):
    """Пересчёт агрегатов и bootstrap по сохранённым запускам и исходным seed."""
    saved1 = read_csv(results / 'stage1/metrics.csv')
    require(len(saved1) == 2 and {r['method'] for r in saved1} == {'wis', 'naive'},
            'Неверный набор метрик этапа 1')
    group = next(iter(stage1_groups.values()))
    c1, c2 = configs
    # Этап 1 использует одну bootstrap-выборку для обоих методов, seed задан в stage1.py.
    indices = np.random.default_rng(20261125).integers(
        0, len(group), (c1['summary_bootstrap_repetitions'], len(group)))
    for saved in saved1:
        method = saved['method']
        metric = summarize(group, method, oracle)
        for key, source in [('mean_estimate', 'mean_estimate_defined'), ('bias', 'bias_defined'),
                            ('rmse', 'rmse_defined'), ('mae', 'mae_defined'),
                            ('ci_coverage', 'ci_coverage_defined'),
                            ('undefined_fraction', 'undefined_fraction')]:
            compare(saved[key], metric[source], f'Этап 1 {method} {key}')
        compare(saved['oracle'], oracle, 'Этап 1 oracle')
        compare(saved['sd'], np.std([r[method] for r in group], ddof=1), 'Этап 1 sd')
        errors = np.array([r[method] - oracle for r in group])
        rmse_ci, bias_ci = bootstrap(errors, indices, c1['confidence_level'])
        for name, interval in [('rmse', rmse_ci), ('bias', bias_ci)]:
            compare(saved[f'{name}_ci_low'], interval[0], f'Этап 1 {name} CI low')
            compare(saved[f'{name}_ci_high'], interval[1], f'Этап 1 {name} CI high')
    saved2 = read_csv(results / 'stage2/metrics.csv')
    lookup = {(float(r['epsilon']), int(r['events_per_user'])): r for r in saved2}
    require(len(saved2) == len(lookup) and set(lookup) == set(stage2_groups),
            'Неверный набор метрик этапа 2')
    rng = np.random.default_rng(c2['bootstrap_seed'])
    for key in conditions(c2):
        group, saved = stage2_groups[key], lookup[key]
        metric = summarize(group, 'wis', oracle)
        for field in ('defined_runs', 'bias_defined', 'rmse_defined',
                      'undefined_fraction', 'ci_coverage_defined'):
            compare(saved[field], metric[field], f'Этап 2 {key} {field}')
        compare(saved['oracle'], oracle, f'Этап 2 {key} oracle')
        compare(saved['repetitions'], len(group), f'Этап 2 {key} repetitions')
        compare(saved['mean_wis_defined'], metric['mean_estimate_defined'], f'Этап 2 {key} mean')
        for field in ('ess', 'target_events', 'users_without_target'):
            compare(saved[f'mean_{field}'], np.mean([r[field] for r in group]),
                    f'Этап 2 {key} mean_{field}')
        require(saved['unreliable'] == str(metric['wis_unreliable']),
                f'Этап 2 {key}: неверный флаг ненадёжности')
        errors = np.array([r['wis'] - oracle for r in group if r['wis'] is not None])
        if len(errors):
            indices = rng.integers(0, len(errors), (c2['summary_bootstrap_repetitions'], len(errors)))
            rmse_ci, _ = bootstrap(errors, indices, c2['confidence_level'])
        else:
            rmse_ci = (None, None)
        compare(saved['rmse_defined_ci_low'], rmse_ci[0], f'Этап 2 {key} RMSE CI low')
        compare(saved['rmse_defined_ci_high'], rmse_ci[1], f'Этап 2 {key} RMSE CI high')


def select_examples(rows, stage, root_seed, oracle):
    defined = [r for r in rows if r['wis'] is not None]
    worst = sorted(defined, key=lambda r: (-abs(r['wis'] - oracle), r['repetition']))
    chosen = [('largest_absolute_error', r) for r in worst[:EXAMPLES_PER_CONDITION]]
    missing = [r for r in rows if r['wis'] is None]
    if missing:
        chosen.append(('undefined_example', min(missing, key=lambda r: r['repetition'])))
    return [{
        'stage': stage, 'epsilon': r['epsilon'], 'events_per_user': r['events_per_user'],
        'selection': selection, 'root_seed': root_seed, 'spawn_key': r['spawn_key'],
        'repetition': r['repetition'], 'oracle': oracle, 'wis': r['wis'],
        'wis_error': r['wis'] - oracle if r['wis'] is not None else None,
        'naive': r['naive'], 'ess': r['ess'], 'target_events': r['target_events'],
        'users_without_target': r['users_without_target'],
        'wis_ci_low': r['wis_ci_low'], 'wis_ci_high': r['wis_ci_high'],
    } for selection, r in chosen]


def run(data, results, output):
    require(output.resolve() not in {(results / s).resolve() for s in ('stage1', 'stage2')},
            'Результаты этапов 1–2 нельзя перезаписывать')
    config_paths = [ROOT / f'configs/stage{i}.json' for i in (1, 2)]
    configs = [json.loads(p.read_text(encoding='utf-8')) for p in config_paths]
    c1, c2 = configs
    reward, tasks = prepare_tasks(data)
    oracle = float(reward[:, :5].mean())
    saved_tasks = [json.loads(line) for line in
                   (results / 'stage1/audit_tasks.jsonl').read_text(encoding='utf-8').splitlines()]
    require(saved_tasks == tasks, 'Сохранённые задачи отличаются от восстановленных по данным')
    rows1 = load_runs(results / 'stage1/runs.csv', c1['events_per_user'])
    rows2 = load_runs(results / 'stage2/runs.csv', c2['overlap_events_per_user'])
    groups1 = group_runs(rows1, [(c1['epsilon'], c1['events_per_user'])], c1['repetitions'])
    groups2 = group_runs(rows2, conditions(c2), c2['repetitions'])
    verify_saved_metrics(groups1, groups2, configs, oracle, results)

    metrics, examples = [], []
    for stage, groups, config in [('stage1', groups1, c1), ('stage2', groups2, c2)]:
        for (epsilon, n), group in groups.items():
            propensity = np.full(20, epsilon / 20)
            propensity[15:] += (1 - epsilon) / 5
            behavior_value = float(np.mean(reward @ propensity))
            paired = [r for r in group if r['wis'] is not None]
            scopes = [('wis', 'all_runs', group), ('naive', 'all_runs', group)]
            if 0 < len(paired) < len(group):
                scopes.append(('naive', 'wis_defined_runs', paired))
            for method, scope, subset in scopes:
                metrics.append({
                    'stage': stage, 'epsilon': epsilon, 'events_per_user': n,
                    'method': method, 'run_scope': scope, 'repetitions_total': len(group),
                    'oracle': oracle, 'behavior_value': behavior_value,
                    'naive_exact_bias': behavior_value - oracle,
                    **summarize(subset, method, oracle),
                })
            examples.extend(select_examples(group, stage, config['seed'], oracle))

    def metric(epsilon, n):
        return next(r for r in metrics if r['stage'] == 'stage2' and r['method'] == 'wis'
                    and r['epsilon'] == epsilon and r['events_per_user'] == n)

    small = metric(c2['sample_size_epsilon'], min(c2['sample_size_events_per_user']))
    large = metric(c2['sample_size_epsilon'], max(c2['sample_size_events_per_user']))
    summary = {
        'scope': 'Post-hoc analysis of saved stage 1 and stage 2 runs; no new simulations',
        'oracle': oracle, 'audit_tasks': len(tasks),
        'source_runs': {'stage1': len(rows1), 'stage2': len(rows2)},
        'unreliable_rule': {'rmse_at_least': ERROR_THRESHOLD,
                            'undefined_fraction_at_least': UNDEFINED_THRESHOLD},
        'large_error_rule': {'absolute_error_at_least': ERROR_THRESHOLD,
                             'scope': 'defined runs only; descriptive, added at stage 3'},
        'variance_ddof': 0,
        'sample_size_comparison': {
            'epsilon': c2['sample_size_epsilon'],
            'events_per_user_before': small['events_per_user'],
            'events_per_user_after': large['events_per_user'],
            'rmse_before': small['rmse_defined'], 'rmse_after': large['rmse_defined'],
            'log_size_multiplier': large['events_per_user'] / small['events_per_user'],
            'rmse_reduction_factor': small['rmse_defined'] / large['rmse_defined'],
        },
        'ess_guard': {'implemented': False, 'status': 'proposal requiring independent calibration'},
        'examples': {'largest_errors_per_condition': EXAMPLES_PER_CONDITION,
                     'undefined_examples_per_condition': 1, 'selection': 'post-hoc illustration'},
    }
    sources = [ROOT / 'stage1.py', ROOT / 'stage2.py', ROOT / 'stage3.py', *config_paths,
               data / 'slice_manifest.json', data / 'main_slice.csv', data / 'control_slice.csv',
               results / 'stage1/audit_tasks.jsonl',
               *[results / stage / name for stage in ('stage1', 'stage2')
                 for name in ('runs.csv', 'metrics.csv')]]
    hashes = {p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p):
              hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    checks = {
        'passed': True,
        'checks': ['data_sha256_and_oracle', 'audit_tasks_match_source_data',
                   'configured_conditions_and_repetition_ids', 'undefined_and_ess_invariants',
                   'stage1_saved_metrics_and_bootstrap_intervals',
                   'stage2_saved_metrics_and_bootstrap_intervals', 'mse_bias_variance_identity'],
        'numeric_tolerance': {'relative': 1e-10, 'absolute': 1e-12},
        'source_sha256': hashes,
    }
    # До этого места запись не выполняется: ошибка входных данных не оставит частичный отчёт.
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'metrics.csv', metrics)
    write_csv(output / 'error_cases.csv', examples)
    for name, content in [('summary.json', summary), ('checks.json', checks)]:
        (output / name).write_text(json.dumps(content, ensure_ascii=False, indent=2,
                                             allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/stage3')
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.results, args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
