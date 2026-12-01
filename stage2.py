"""Этап 2: влияние перекрытия политик и размера лога на WIS."""
import argparse
import json
from pathlib import Path

import numpy as np

from stage1 import ROOT, evaluate_log, prepare_tasks, write_csv


def conditions(config):
    values = [(epsilon, config['overlap_events_per_user'])
              for epsilon in config['overlap_epsilons']]
    values += [(config['sample_size_epsilon'], n)
               for n in config['sample_size_events_per_user']]
    return list(dict.fromkeys(values))


def run(config, reward, output):
    oracle = float(reward[:, :5].mean())
    experiment_conditions = conditions(config)
    condition_seeds = np.random.SeedSequence(config['seed']).spawn(len(experiment_conditions))
    rows = []

    for (epsilon, n), condition_seed in zip(experiment_conditions, condition_seeds):
        propensity = np.full(20, epsilon / 20)
        propensity[15:] += (1 - epsilon) / 5
        for repetition, seed in enumerate(condition_seed.spawn(config['repetitions'])):
            rng = np.random.default_rng(seed)
            actions = rng.choice(20, (len(reward), n), p=propensity)
            result, _, _ = evaluate_log(
                reward, propensity, actions, config['confidence_level'])
            rows.append({
                'epsilon': epsilon,
                'events_per_user': n,
                'repetition': repetition,
                'spawn_key': '.'.join(map(str, seed.spawn_key)),
                **result,
            })

    metrics = []
    bootstrap_rng = np.random.default_rng(config['bootstrap_seed'])
    alpha = (1 - config['confidence_level']) / 2
    for epsilon, n in experiment_conditions:
        group = [row for row in rows
                 if row['epsilon'] == epsilon and row['events_per_user'] == n]
        defined = [row for row in group if row['wis'] is not None]
        errors = np.array([row['wis'] - oracle for row in defined])
        undefined_fraction = 1 - len(defined) / len(group)
        rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None
        if len(errors):
            indices = bootstrap_rng.integers(
                0, len(errors), (config['summary_bootstrap_repetitions'], len(errors)))
            rmse_boot = np.sqrt(np.mean(errors[indices] ** 2, axis=1))
            rmse_ci = np.quantile(rmse_boot, [alpha, 1 - alpha])
        else:
            rmse_ci = [None, None]
        metrics.append({
            'epsilon': epsilon,
            'events_per_user': n,
            'repetitions': len(group),
            'defined_runs': len(defined),
            'oracle': oracle,
            'mean_wis_defined': float(np.mean([row['wis'] for row in defined])) if defined else None,
            'bias_defined': float(np.mean(errors)) if len(errors) else None,
            'rmse_defined': rmse,
            'rmse_defined_ci_low': float(rmse_ci[0]) if len(errors) else None,
            'rmse_defined_ci_high': float(rmse_ci[1]) if len(errors) else None,
            'mean_ess': float(np.mean([row['ess'] for row in group])),
            'mean_target_events': float(np.mean([row['target_events'] for row in group])),
            'mean_users_without_target': float(np.mean([row['users_without_target'] for row in group])),
            'undefined_fraction': undefined_fraction,
            'ci_coverage_defined': float(np.mean([
                row['wis_ci_low'] <= oracle <= row['wis_ci_high'] for row in defined
            ])) if defined else None,
            'unreliable': rmse is None or rmse >= 0.10 or undefined_fraction >= 0.05,
        })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'runs.csv', rows)
    write_csv(output / 'metrics.csv', metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/stage2.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/stage2')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    reward, _ = prepare_tasks(args.data)
    metrics = run(config, reward, args.output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
