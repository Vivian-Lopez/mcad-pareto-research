"""A small, paired GP versus power-law experiment using existing measurements.

Input: checked local CSV, three process repetitions per fixed configuration/M.
Goal: distinguish typical prediction accuracy from large errors/underprediction.
Process: fit identical lower-M probes; hold out each target completely; repeat
         after omitting each training repetition. No tuning or new benchmarks.
Returns: predictions.csv, summary.csv, comparison.png and concise analysis.md.
Run: python experiments/run_gp_vs_power_law.py
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/mcad-surrogate-mpl')
import numpy as np
from benchmarking.analysis.surrogates import fit_model

MODELS = ('GP', 'Power law')
TARGETS = (10000, 20000, 50000, 100000)
METRICS = {'runtime_s': 'Runtime', 'memory_mb': 'Memory'}
VARIANTS = ('all', 'omit_0', 'omit_1', 'omit_2')
DEFAULT_INPUT = ROOT / 'results/surrogate_reliability/local_observations.csv'
DEFAULT_OUTPUT = ROOT / 'results/gp_vs_power_law'


def load_measurements(path):
    """Return {fixed_configuration: {M: {repetition: measurement}}}.

    Reject missing/duplicate repetitions or mixed memory definitions rather
    than silently changing which observations either model receives.
    """
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open() as source:
        for row in csv.DictReader(source):
            if row['numerical_status'] != 'checked' or row['memory_kind'] != 'sampled_absolute_rss':
                raise ValueError('Use numerically checked, absolute-RSS local observations.')
            paths, repetition = int(row['M']), int(row['repetition'])
            config = json.loads(row['config_json'])
            if config.pop('M') != paths:
                raise ValueError('Path count disagrees with configuration metadata.')
            key = tuple(row[k] for k in ('campaign', 'workload', 'engine', 'ad_mode', 'instance', 'region', 'commit'))
            key += (json.dumps(config, sort_keys=True),)
            if repetition in groups[key][paths]:
                raise ValueError('Duplicate configuration/path-count/repetition.')
            for metric in METRICS:
                row[metric] = float(row[metric])
                if not np.isfinite(row[metric]) or row[metric] <= 0:
                    raise ValueError('Measurements must be finite and positive.')
            groups[key][paths][repetition] = row
    if not groups or any(set(repeats) != {0, 1, 2} for cells in groups.values() for repeats in cells.values()):
        raise ValueError('Need exactly three repetitions, labelled 0, 1 and 2, at every M.')
    return groups


def compare(groups, targets=TARGETS):
    """Return paired prediction rows. Target values never enter model fitting.

    'all' averages three process observations per probe. 'omit_i' averages
    the other two; the held-out target mean always uses all three processes.
    These perturbations assess sensitivity, not independent replications/CIs.
    """
    results = []
    for key, cells in sorted(groups.items()):
        series = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        for target in targets:
            probes = sorted(m for m in cells if m < target)
            if target not in cells or len(probes) < 3:
                raise ValueError(f'Need target M={target} and at least three lower path counts.')
            for metric in METRICS:
                observed = np.mean([r[metric] for r in cells[target].values()])
                for variant in VARIANTS:
                    omitted = None if variant == 'all' else int(variant[-1])
                    values = [np.mean([r[metric] for rep, r in cells[m].items() if rep != omitted])
                              for m in probes]
                    for model in MODELS:
                        predictor = fit_model(model, probes, values)
                        prediction = float(predictor(np.array([target]))[0][0])
                        if not np.isfinite(prediction) or prediction <= 0:
                            raise ValueError(f'{model}: nonphysical prediction for {series}/{target}/{metric}.')
                        signed_error = (prediction - observed) / observed
                        results.append(dict(series=series, workload=key[1], engine=key[2], ad_mode=key[3],
                                            target=target, probes=' '.join(map(str, probes)), metric=metric,
                                            variant=variant, model=model, observed=float(observed), predicted=prediction,
                                            absolute_error=abs(prediction-observed),
                                            relative_error=abs(signed_error), signed_relative_error=signed_error))
    return results


def summarise(rows):
    """Return error quantiles and >10% underprediction counts for each variant."""
    summary = []
    for metric in METRICS:
        for variant in VARIANTS:
            for model in MODELS:
                selected = [r for r in rows if (r['metric'], r['variant'], r['model']) == (metric, variant, model)]
                errors = [r['relative_error'] for r in selected]
                median, p90, worst = np.quantile(errors, [.5, .9, 1])
                summary.append(dict(metric=metric, variant=variant, model=model, cases=len(selected),
                                    median=float(median), p90=float(p90), worst=float(worst),
                                    underprediction_over_10pct=sum(r['signed_relative_error'] < -.1 for r in selected)))
    return summary


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path):
    """One figure: typical and tail errors, with faint repeat-sensitivity curves."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, (metric, label) in zip(axes, METRICS.items()):
        for model, color in zip(MODELS, ('C0', 'C1')):
            for variant in VARIANTS:
                errors = sorted(100*r['relative_error'] for r in rows
                                if (r['metric'], r['model'], r['variant']) == (metric, model, variant))
                ax.step(errors, np.arange(1, len(errors)+1)/len(errors), where='post', color=color,
                        alpha=1 if variant == 'all' else .2, linewidth=2 if variant == 'all' else 1,
                        label=model if variant == 'all' else None)
        ax.set(title=label, xlabel='Absolute relative prediction error (%)', ylabel='Fraction of cases', ylim=(0, 1.02))
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Same probes and held-out targets; faint curves omit one training repetition')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_analysis(rows, summary, input_path, output):
    """Write concise, data-derived findings; no manually copied percentages."""
    lines = ['# GP versus power law', '',
             '**Input:** existing checked local measurements: GBM and flat LV (N=32), NumPy/no-AD and '
             'JAX/no-AD/forward/reverse, three fresh-process observations at each path count.', '',
             '**Goal:** compare median accuracy, large errors and underprediction on identical cases.', '',
             '**Process:** average process measurements at every probe count below each target '
             '(10k/20k/50k/100k); fit both models with their existing fixed settings; predict the held-out '
             'three-process target mean. Repeat after omitting training repetition 0, 1 or 2. '
             'No target fitting, hyperparameter tuning, new measurements or cloud charges.', '',
             'GP is the existing constant-mean RBF with length=max probe M and noise SD=0.1 probe SD. '
             'Power law uses log least squares. These results compare these specifications, not all possible GPs.', '',
             '| Metric | Model | Cases | Median error | p90 error | Worst error | Underpredict >10% |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        if row['variant'] == 'all':
            lines.append(f"| {METRICS[row['metric']]} | {row['model']} | {row['cases']} | "
                         f"{row['median']:.2%} | {row['p90']:.2%} | {row['worst']:.2%} | "
                         f"{row['underprediction_over_10pct']} |")
    for metric, label in METRICS.items():
        primary = {r['model']: r for r in summary if r['metric'] == metric and r['variant'] == 'all'}
        by_case = defaultdict(dict)
        for r in rows:
            if r['metric'] == metric and r['variant'] == 'all':
                by_case[(r['series'], r['target'])][r['model']] = r['relative_error']
        gp_wins = sum(v['GP'] < v['Power law'] for v in by_case.values())
        ties = sum(np.isclose(v['GP'], v['Power law'], rtol=0, atol=1e-12) for v in by_case.values())
        lines += ['', f"**{label}:** {min(primary, key=lambda m: primary[m]['median'])} has the lowest median; "
                  f"{min(primary, key=lambda m: primary[m]['worst'])} has the lowest observed worst error. "
                  f"GP is more accurate on {gp_wins}/{len(by_case)} paired cases ({ties} numerical ties)."]
        gp_median_wins = sum(
            next(r['median'] for r in summary if (r['metric'], r['variant'], r['model']) == (metric, v, 'GP')) <
            next(r['median'] for r in summary if (r['metric'], r['variant'], r['model']) == (metric, v, 'Power law'))
            for v in VARIANTS[1:])
        lines.append(f'GP retains the lower median in {gp_median_wins}/3 training-omission checks.')
        for model in MODELS:
            perturbed = [r for r in summary if r['metric'] == metric and r['model'] == model and r['variant'] != 'all']
            lines.append(f"{model}, omitting one training repetition: median error "
                         f"{min(r['median'] for r in perturbed):.2%}–{max(r['median'] for r in perturbed):.2%}; "
                         f"worst error {min(r['worst'] for r in perturbed):.2%}–{max(r['worst'] for r in perturbed):.2%}.")
    lines += ['', '**Limits:** these are correlated targets from eight configurations on one machine, '
              'using the same data that motivated the question. The omissions are sensitivity checks, '
              'not new independent evidence or confidence intervals. Sampled absolute RSS includes process '
              'overhead and can miss transient peaks. Lower observed worst error does not guarantee safety '
              'or memory-capacity feasibility on new workloads. The 10% threshold is descriptive, not a safety bound.', '',
              '**Returns:** `predictions.csv` has paired absolute/signed/relative errors; `summary.csv` '
              'contains the table and omission results; `comparison.png` shows the error distributions. '
              'Small errors move a curve to the left; the rightmost point is its observed worst case.', '',
              '![Paired errors and sensitivity](comparison.png)', '',
              'Reproduce from the repository root:', '', '```bash',
              '.venv/bin/python experiments/run_gp_vs_power_law.py',
              '.venv/bin/python -m pytest -q tests/test_gp_vs_power_law.py', '```', '',
              f'Input SHA-256: `{hashlib.sha256(input_path.read_bytes()).hexdigest()}`.', '']
    (output/'analysis.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    groups = load_measurements(args.input)
    rows = compare(groups)
    summary = summarise(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/'predictions.csv', rows)
    write_csv(args.out/'summary.csv', summary)
    plot(rows, args.out/'comparison.png')
    write_analysis(rows, summary, args.input, args.out)
    print((args.out/'analysis.md').read_text())


if __name__ == '__main__':
    main()
