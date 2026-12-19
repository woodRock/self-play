#!/usr/bin/env python3
"""
Submit an experiment (a grid of scale x arm x seed training runs) to the GPU servers.

Each run is one `task submit` job that trains, evaluates on the whole validation
set and writes results/v2/<experiment>/<dataset>/<scale>/<arm>/sNN.json.
Arms share seeds, so every arm is paired with the baseline run of the same seed
(same initial weights, same training batches).

The script is safe to re-run: a run is skipped if its result file exists locally
or if it was already submitted (recorded in results/v2/<experiment>/submitted.json).

Usage:
    python run_experiment.py mechanism --dry_run
    python run_experiment.py mechanism                       # 10 seeds of every arm
    python run_experiment.py mechanism --seeds 11-30 --arms baseline selfplay shuffled
    python run_experiment.py scaling --retry                 # resubmit runs with no result
    task fetch results/v2 && python analyze.py mechanism
"""

import argparse
import json
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Arms: train.py overrides on top of config/<scale>.py
# ---------------------------------------------------------------------------
SELFPLAY = {'method': 'selfplay'}                          # the paper's method: K=50, lambda=0.5
STRONG = {**SELFPLAY, 'clean_gap': True, 'gap_standardize': True,
          'selfplay_tau': 0.5, 'selfplay_lambda': 1.0}     # same signal, much larger dose

ARMS = {
    'baseline':        {'method': 'baseline'},
    'selfplay':        SELFPLAY,
    # control: the paper's weights, permuted across positions (no information left)
    'shuffled':        {**SELFPLAY, 'shuffle_weights': True},
    # the gap measured with dropout off for both models (pure opponent signal)
    'clean':           {**SELFPLAY, 'clean_gap': True},
    # dose-response: if the signal helps, a larger dose should help more
    'strong':          STRONG,
    'strong_shuffled': {**STRONG, 'shuffle_weights': True},
    # gap averaged per vocabulary id over time, so per-position noise cancels
    'token':           {**STRONG, 'gap_level': 'token'},
    # hard-token weighting from the current loss alone, no opponent
    'focal':           {'method': 'focal', 'selfplay_lambda': 1.0, 'focal_gamma': 1.0},
    # compute-matched baseline: self-play costs about 1.25x per iteration
    'baseline_long':   {'method': 'baseline', 'max_iters': 25000},
}

EXPERIMENTS = {
    # Does the opponent signal do anything, at the scale where the paper reports an effect?
    'mechanism': dict(dataset='babylm_10M', scales=['medium'], seeds='1-10',
                      arms=['baseline', 'selfplay', 'shuffled', 'clean', 'strong',
                            'strong_shuffled', 'token', 'focal']),
    # Does any effect hold as the model grows?  100M words, so less than one pass over the data.
    'scaling':   dict(dataset='babylm_100M', scales=['small', 'medium', 'large', 'xl'], seeds='1-10',
                      arms=['baseline', 'selfplay', 'strong']),
    # Every arm for 300 iterations, to check the code runs.
    'smoke':     dict(dataset='babylm_10M', scales=['medium'], seeds='1',
                      arms=list(ARMS), extra={'max_iters': 300, 'eval_interval': 100, 'log_interval': 50}),
}

MIN_GPU_GB = {'small': 8, 'medium': 8, 'large': 10, 'xl': 16}


def parse_seeds(spec):
    seeds = []
    for part in spec.split(','):
        lo, _, hi = part.partition('-')
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('experiment', choices=list(EXPERIMENTS))
    p.add_argument('--seeds', default=None, help="e.g. '1-10' or '3,7,11-20'")
    p.add_argument('--arms', nargs='+', choices=list(ARMS), default=None)
    p.add_argument('--scales', nargs='+', default=None)
    p.add_argument('--dataset', default=None)
    p.add_argument('--gpu_type', default=None, help='restrict to one GPU model (task submit -t)')
    p.add_argument('--retry', action='store_true', help='resubmit runs that were submitted but have no result')
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args()

    exp = EXPERIMENTS[args.experiment]
    dataset = args.dataset or exp['dataset']
    scales = args.scales or exp['scales']
    arms = args.arms or exp['arms']
    seeds = parse_seeds(args.seeds or exp['seeds'])
    root = f'results/v2/{args.experiment}'
    ledger_path = f'{root}/submitted.json'

    if not args.dry_run:
        subprocess.run(['task', 'fetch', root], capture_output=True)   # pick up finished results
        if subprocess.run(['task', 'sync'], capture_output=True).returncode != 0:
            sys.exit('task sync failed; run it by hand to see why')
    ledger = json.load(open(ledger_path)) if os.path.exists(ledger_path) else {}

    n_new = n_done = n_pending = 0
    for scale in scales:
        for seed in seeds:           # seed-major order: complete pairs finish first
            for arm in arms:
                key = f'{dataset}/{scale}/{arm}/s{seed:02d}'
                result = f'{root}/{key}.json'
                if os.path.exists(result):
                    n_done += 1
                    continue
                if key in ledger and not args.retry:
                    n_pending += 1
                    continue
                overrides = {**ARMS[arm], **exp.get('extra', {}), 'dataset': dataset, 'seed': seed,
                             'out_dir': f'outputs/v2/{args.experiment}/{key}', 'result_json': result}
                cmd = ['python3', 'train.py', f'config/{scale}.py'] + [f'--{k}={v}' for k, v in overrides.items()]
                submit = ['task', 'submit', '-q', '-g', '1', '-m', str(MIN_GPU_GB[scale]),
                          '-n', f'{args.experiment}/{scale}/{arm}/s{seed}']
                if args.gpu_type:
                    submit += ['-t', args.gpu_type]
                n_new += 1
                if args.dry_run:
                    print(' '.join(cmd))
                    continue
                r = subprocess.run(submit + ['--'] + cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    sys.exit(f'task submit failed for {key}:\n{r.stderr}')
                ledger[key] = r.stdout.strip().splitlines()[-1]
                os.makedirs(root, exist_ok=True)
                with open(ledger_path, 'w') as f:
                    json.dump(ledger, f, indent=1)
                print(f'task {ledger[key]}: {key}')

    verb = 'would submit' if args.dry_run else 'submitted'
    print(f'{verb} {n_new} runs; {n_done} already have results; {n_pending} submitted earlier without a result yet')


if __name__ == '__main__':
    main()
