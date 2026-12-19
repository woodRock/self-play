#!/usr/bin/env python3
"""
Paired analysis of an experiment's results.

For every dataset/scale, each arm is compared with a reference arm (default:
baseline) on the seeds both have finished.  Runs are paired by seed because
they share initial weights and training batches.

Per metric it prints the mean paired difference (arm - reference), its 95%
confidence interval, the paired t-test and Wilcoxon signed-rank p-values, and
how many seeds moved in the "better" direction.  Validation loss is the
primary metric; its p-values are Holm-corrected across the arms of a scale.

Usage:
    task fetch results/v2
    python analyze.py mechanism
    python analyze.py mechanism --ref shuffled --arms selfplay
    python analyze.py scaling
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

# metric key in result['eval'], label, scale factor, lower is better
METRICS = [
    ('loss',          'val loss (nats)',     1.0,   True),
    ('rare_loss',     'rare loss (nats)',    1.0,   True),
    ('common_loss',   'common loss (nats)',  1.0,   True),
    ('accuracy',      'accuracy (pp)',       100.0, False),
    ('rare_accuracy', 'rare accuracy (pp)',  100.0, False),
]


def load(experiment):
    """runs[dataset/scale][arm][seed] = result dict (complete runs only)."""
    runs = defaultdict(lambda: defaultdict(dict))
    skipped = []
    for path in sorted(glob.glob(f'results/v2/{experiment}/*/*/*/s*.json')):
        dataset, scale, arm, name = path.split(os.sep)[-4:]
        r = json.load(open(path))
        if r.get('aborted') or 'eval' not in r or r['completed_iters'] != r['config']['max_iters']:
            skipped.append(path)
            continue
        runs[f'{dataset}/{scale}'][arm][int(name[1:-5])] = r
    return runs, skipped


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    p_t = stats.ttest_1samp(d, 0.0).pvalue
    p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return dict(n=n, mean=mean, lo=mean - half, hi=mean + half, p_t=p_t, p_w=p_w, d=d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('experiment')
    p.add_argument('--ref', default='baseline')
    p.add_argument('--arms', nargs='+', default=None)
    args = p.parse_args()

    runs, skipped = load(args.experiment)
    if skipped:
        print(f'WARNING: ignoring {len(skipped)} aborted or incomplete runs:')
        for s in skipped:
            print('  ', s)
    if not runs:
        print(f'no results under results/v2/{args.experiment}; run `task fetch results/v2` first')
        return

    for group in sorted(runs):
        arms = runs[group]
        if args.ref not in arms:
            print(f'\n## {group}: no {args.ref} runs yet')
            continue
        ref = arms[args.ref]
        others = [a for a in (args.arms or sorted(arms)) if a != args.ref and a in arms]
        ref_loss = [r['eval']['loss'] for r in ref.values()]
        print(f'\n## {group}   reference: {args.ref}  '
              f'(n={len(ref)}, val loss {np.mean(ref_loss):.4f} ± {np.std(ref_loss, ddof=1) if len(ref) > 1 else 0:.4f})')

        rows = {}
        for arm in others:
            seeds = sorted(set(arms[arm]) & set(ref))
            if len(seeds) < 3:
                print(f'  {arm}: only {len(seeds)} paired seeds, skipping')
                continue
            rows[arm] = {key: paired([arms[arm][s]['eval'][key] * k for s in seeds],
                                     [ref[s]['eval'][key] * k for s in seeds])
                         for key, _, k, _ in METRICS}
            rows[arm]['cost'] = np.mean([arms[arm][s]['train_seconds'] / ref[s]['train_seconds'] for s in seeds])
        if not rows:
            continue
        holm_p = dict(zip(rows, holm([rows[a]['loss']['p_t'] for a in rows])))

        for key, label, _, lower_better in METRICS:
            print(f'\n  {label}: arm - {args.ref}   ({"negative" if lower_better else "positive"} is better)')
            print(f'    {"arm":<16} {"n":>3} {"mean diff":>10} {"95% CI":>22} {"p (t)":>9} {"p (Wilcoxon)":>13} {"better":>7}'
                  + ('  p (Holm)' if key == 'loss' else ''))
            for arm, m in rows.items():
                s = m[key]
                better = int(((s['d'] < 0) if lower_better else (s['d'] > 0)).sum())
                frac = f'{better}/{s["n"]}'
                line = (f'    {arm:<16} {s["n"]:>3} {s["mean"]:>+10.4f} {"[%+.4f, %+.4f]" % (s["lo"], s["hi"]):>22} '
                        f'{s["p_t"]:>9.2g} {s["p_w"]:>13.2g} {frac:>7}')
                if key == 'loss':
                    line += f'  {holm_p[arm]:.2g}'
                print(line)
        print(f'\n  training time relative to {args.ref} (only meaningful if both ran on the same GPU model):')
        for arm, m in rows.items():
            print(f'    {arm:<16} {m["cost"]:.2f}x')


if __name__ == '__main__':
    main()
