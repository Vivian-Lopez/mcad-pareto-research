"""Check pairing and target isolation; measurements below are test fixtures."""
from copy import deepcopy

import numpy as np
import pytest

from experiments.run_gp_vs_power_law import compare, load_measurements, summarise, DEFAULT_INPUT


def small_group():
    key = ('test', 'european', 'cpu', 'none', 'local', 'local', 'test', '{}')
    cells = {m: {rep: {'runtime_s': (2 + m/1000)*(1 + .01*rep),
                      'memory_mb': (100 + m/1000)*(1 + .01*rep)}
                 for rep in range(3)} for m in (1000, 2000, 5000, 10000)}
    return {key: cells}


def test_target_is_held_out_from_every_fit_and_perturbation():
    groups = small_group()
    original = compare(groups, targets=(10000,))
    altered = deepcopy(groups)
    for row in next(iter(altered.values()))[10000].values():
        row['runtime_s'] *= 10
        row['memory_mb'] *= 10
    changed = compare(altered, targets=(10000,))
    assert len(original) == len(changed) == 16
    for a, b in zip(original, changed):
        assert a['predicted'] == b['predicted']
        assert a['observed'] != b['observed']
        assert all(int(m) < a['target'] for m in a['probes'].split())


def test_models_share_cases_and_omission_changes_only_training():
    rows = compare(small_group(), targets=(10000,))
    for metric in ('runtime_s', 'memory_mb'):
        chosen = [r for r in rows if r['metric'] == metric]
        assert len({r['observed'] for r in chosen}) == 1
        assert len({r['probes'] for r in chosen}) == 1
        assert {r['variant'] for r in chosen} == {'all', 'omit_0', 'omit_1', 'omit_2'}
        for variant in ('all', 'omit_0', 'omit_1', 'omit_2'):
            assert {r['model'] for r in chosen if r['variant'] == variant} == {'GP', 'Power law'}
        power = {r['variant']: r['predicted'] for r in chosen if r['model'] == 'Power law'}
        assert power['omit_0'] > power['all'] > power['omit_2']
    summary = summarise(rows)
    assert len(summary) == 16
    assert all(r['median'] <= r['p90'] <= r['worst'] for r in summary)


def test_rejects_missing_repetition(tmp_path):
    import csv
    with DEFAULT_INPUT.open() as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = list(reader)
    path = tmp_path/'incomplete.csv'
    with path.open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows[1:])
    with pytest.raises(ValueError, match='three repetitions'):
        load_measurements(path)


def test_real_input_is_paired_and_reproduces_previous_primary_errors():
    rows = compare(load_measurements(DEFAULT_INPUT))
    assert len(rows) == 512
    primary = [r for r in rows if r['variant'] == 'all' and r['metric'] == 'memory_mb']
    for model, median in [('GP', .0271), ('Power law', .0298)]:
        errors = [r['relative_error'] for r in primary if r['model'] == model]
        assert len(errors) == 32
        assert np.median(errors) == pytest.approx(median, abs=.00005)
