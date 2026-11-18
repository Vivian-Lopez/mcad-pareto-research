"""Scientific invariants: holdout isolation, identifiable fits and dominance."""
from copy import deepcopy
import json
import numpy as np
import pytest

from benchmarking.analysis.surrogates import MIN_POINTS, fit_model, pareto_indices
from experiments.evaluate_surrogate_reliability import evaluate, selection_diagnostics
from experiments.export_surrogate_history import export


@pytest.mark.parametrize('model', list(MIN_POINTS))
def test_requires_enough_distinct_probes(model):
    n=MIN_POINTS[model]-1
    with pytest.raises(ValueError, match='insufficient'):
        fit_model(model,np.arange(1,n+1),np.arange(1,n+1))
    with pytest.raises(ValueError, match='distinct'):
        fit_model(model,[1,1,2,3],[2,2,3,4])


@pytest.mark.parametrize('model', ['Origin','Affine','Power law','Piecewise'])
def test_linear_scaling_extrapolates(model):
    mean,sd=fit_model(model,[1,2,3,4],[2,4,6,8])(np.array([10]))
    assert mean[0] == pytest.approx(20)
    assert sd is None


def test_dominance_keeps_ties_and_tradeoffs():
    assert pareto_indices([[1,2,3],[1,2,3],[2,3,4],[2,1,2]]) == {0,1,3}
    with pytest.raises(ValueError):
        pareto_indices([[1,0,2]])


def observations():
    rows=[]
    for m in [1000,5000,10000,25000,50000,100000]:
        rows.append(dict(series='config-a',campaign='history',workload='european',engine='jax',ad_mode='none',
                         instance='n2-standard-4',memory_kind='post_warmup_rss_delta',numerical_status='historical_supported',
                         fixed_parameters='fixed',M=m,runtime_s=1+m/1000,runtime_sd_s=.1,
                         memory_mb=1+m/100,rate_usd_hour=.1941))
    return rows


def test_target_changes_only_errors_not_fit_or_intervals():
    rows=observations();first,_,_=evaluate(rows)
    altered=deepcopy(rows);altered[-1]['runtime_s']*=99;altered[-1]['memory_mb']*=99
    second,_,_=evaluate(altered)
    a=[r for r in first if r['target']==100000 and r['status']=='ok']
    b=[r for r in second if r['target']==100000 and r['status']=='ok']
    assert len(a)==len(b)>0
    for x,y in zip(a,b):
        assert x['predicted']==y['predicted']
        assert x.get('lower')==y.get('lower')
        assert x.get('upper')==y.get('upper')
        assert x['relative_error']!=y['relative_error']


def test_missing_predictions_do_not_silently_shrink_frontier():
    rows=observations();other=deepcopy(rows)
    for r in other:
        r['series']='config-b';r['memory_mb']=0
    rows+=other
    predictions,_,_=evaluate(rows)
    selections=selection_diagnostics(rows,predictions)
    supported=[r for r in selections if r['target']==100000 and r['objective']=='runtime']
    unsupported=[r for r in selections if r['target']==100000 and r['objective']=='runtime_memory']
    assert any(r['status']=='ok' for r in supported)
    assert all(r['status']!='ok' and 'pareto_recall' not in r for r in unsupported)


def test_export_deduplicates_decisions_keeps_selected_full_grid_read_only(tmp_path):
    import csv
    import hashlib
    import sqlite3
    from benchmarking.storage.database import BenchmarkDB
    path=tmp_path/'history.db'
    BenchmarkDB(path)
    base=dict(experiment_id='sha_cloud_profiler_v4',experiment_type='sha_probe',status='completed',
              created_at='2026-06-09',workload_type='european',engine='cpu',ad_mode='none',
              config_json=json.dumps({'M':1000,'N':1}),M=1000,mean_runtime_ms=10.,std_runtime_ms=.1,
              min_runtime_ms=9.,max_runtime_ms=11.,memory_peak_mb=2.,result_value=10.,
              profiler_phase='sha_round_0',git_commit_hash='13789b8',instance_type='n2-standard-4',
              region='europe-west1',zone='europe-west1-b',cost_per_run=.01*.1941/3600)
    with sqlite3.connect(path) as c:
        for id_,changes in [('probe',{}),('decision',{'sha_eliminated':1,'created_at':'2026-06-09T00:00:01'}),
                            ('full',{'experiment_type':'profiler_selected','profiler_phase':'full','M':100000,'config_json':json.dumps({'M':100000,'N':1})})]:
            row={**base,'id':id_,**changes}
            c.execute(f"INSERT INTO runs ({','.join(row)}) VALUES ({','.join('?' for _ in row)})",list(row.values()))
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    export(path,tmp_path/'out')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    rows=list(csv.DictReader((tmp_path/'out/historical_observations.csv').open()))
    assert {r['source_id'] for r in rows}=={'probe','full'}
    assert json.loads((tmp_path/'out/audit.json').read_text())['duplicate_decision_rows_removed']==1
