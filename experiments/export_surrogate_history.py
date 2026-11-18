"""Read-only audit and compact, provenance-preserving historical export.

The CSV is committed so evaluation does not require the ignored SQLite DB.
No timings from different campaigns, code revisions or fixed parameters merge.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/surrogate_reliability'


def export(db, out):
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute('SELECT * FROM runs ORDER BY created_at, id')]
    inventory = dict(database_rows=len(rows), database_sha256=hashlib.sha256(db.read_bytes()).hexdigest())
    for field in ('experiment_type','workload_type','engine','ad_mode','instance_type','status','git_commit_hash','M'):
        inventory[field] = dict(sorted(Counter(str(r[field]) for r in rows).items()))
    inventory['guarded_csv'] = 'Separate 120-row observation pool; lacks full fixed-parameter/provenance fields; not pooled.'
    scaling_types = ('european_scalability','lv_engine_scalability','lv_ad_m_scaling')
    eligible = [r for r in rows if r['experiment_id'] in ('sha_cloud_profiler_v3','sha_cloud_profiler_v4')
                and r['status'] == 'completed' and r['profiler_phase'] in ('full','sha_round_0','sha_round_1','sha_round_2')]
    eligible += [r for r in rows if r['experiment_type'] in scaling_types and r['status']=='completed']
    seen, exported = set(), []
    for r in eligible:
        # A SHA elimination writes the SAME measured cell again with a new ID
        # and timestamp. Identity excludes decision metadata but includes all
        # measurement summaries, result, fixed parameters and execution context.
        key = tuple(r[k] for k in ('experiment_id','git_commit_hash','instance_type','region','zone',
                                  'engine','ad_mode','config_json','profiler_phase','mean_runtime_ms',
                                  'std_runtime_ms','min_runtime_ms','max_runtime_ms','memory_peak_mb','result_value'))
        if key in seen:
            continue
        seen.add(key)
        runtime = r['mean_runtime_ms']/1000
        # Stored e2/c2d/n2d costs are historical synthetic proxies (or zero),
        # not valid hourly rates. Only recognised, internally consistent n2/t2d.
        rates = {'n2-standard-4':.19410, 't2d-standard-4':.17008}
        rate = rates.get(r['instance_type'])
        if rate and not math.isclose(r['cost_per_run'] or 0, runtime*rate/3600, rel_tol=1e-8):
            rate = None
        exported.append(dict(campaign=r['experiment_id'] if r['experiment_type'] not in scaling_types else 'historical_'+r['experiment_type'], workload=r['workload_type'],
             engine=r['engine'], ad_mode=r['ad_mode'], instance=r['instance_type'] or 'local-x86', region=r['zone'] or 'local',
             commit=r['git_commit_hash'] or 'unknown', config_json=r['config_json'], M=r['M'], repetition=0,
             runtime_s=runtime, runtime_sd_s=r['std_runtime_ms']/1000,
             memory_mb=r['memory_peak_mb'], memory_kind='post_warmup_rss_delta',
             price=r['result_value'], numerical_status=('excluded_rust_lv' if r['engine']=='rust' and r['workload_type']=='european_local_vol' else
                    'unchecked_asian' if r['workload_type']=='asian' else 'historical_supported'),
             rate_usd_hour=rate if rate else '', n_runs='', warmup='', source_id=r['id'], phase=r['profiler_phase'] or 'scaling'))
    inventory.update(selected_rows=len(eligible), unique_observations=len(exported),
                     duplicate_decision_rows_removed=len(eligible)-len(exported),
                     repetition_counts='Not stored per row. Driver defaults are not evidence of actual invocation counts.')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'historical_observations.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(exported[0]), lineterminator="\n"); w.writeheader(); w.writerows(exported)
    (out/'audit.json').write_text(json.dumps(inventory, indent=2)+'\n')
    print(json.dumps({k:inventory[k] for k in ('selected_rows','unique_observations','duplicate_decision_rows_removed')}))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=ROOT/'results/benchmarks.db')
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args(); export(args.db,args.out)
