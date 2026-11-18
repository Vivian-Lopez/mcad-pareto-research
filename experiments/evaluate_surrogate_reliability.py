"""Offline extrapolation and selection diagnostics; never launches benchmarks.

python experiments/evaluate_surrogate_reliability.py
Reads committed CSVs, writes predictions, summaries, selection/cost/noise tables
and figures. No tuning or elimination policy. Settings are fixed in source.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/mcad-surrogate-mpl')
import numpy as np
from benchmarking.analysis.surrogates import MODELS, fit_model, pareto_indices

OUT = ROOT/'results/surrogate_reliability'


def positive(v):
    return v is not None and math.isfinite(v) and v > 0


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def read_data(paths):
    data = []
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f):
                for k in ('M','runtime_s','runtime_sd_s','memory_mb','rate_usd_hour','n_runs','warmup','process_wall_s','measurement_wall_s'):
                    r[k] = float(r[k]) if r.get(k) not in ('',None) else None
                r['M'] = int(r['M'])
                cfg = json.loads(r['config_json'])
                if cfg.get('M') != r['M'] or cfg.get('workload_type', r['workload']) != r['workload']:
                    raise ValueError('measurement and fixed-parameter metadata disagree')
                if not positive(r['runtime_s']):
                    raise ValueError('invalid measured runtime')
                for k in ('M','config_hash'):
                    cfg.pop(k,None)
                r['fixed_parameters'] = json.dumps(cfg,sort_keys=True)
                r['series'] = hashlib.sha256(json.dumps([r[k] for k in ('campaign','workload','engine','ad_mode','instance','region','commit','fixed_parameters')]).encode()).hexdigest()[:16]
                data.append(r)
    return data


def evaluate(data):
    series = defaultdict(lambda: defaultdict(list))
    for r in data:
        if r['numerical_status'] in ('failed','excluded_rust_lv'):
            continue
        series[r['series']][r['M']].append(r)
    predictions, probes, noise = [], [], []
    for sid, cells in sorted(series.items()):
        meta = next(iter(cells.values()))[0]
        local = meta['campaign'].startswith('local')
        targets = ((10000,20000,50000,100000) if local else sorted(cells) if meta.get('phase')=='scaling' else (10000,50000,100000))
        for m, rows in cells.items():
            values = [r['runtime_s'] for r in rows]
            noise.append(dict(series=sid,M=m,repetitions=len(rows),runtime_mean_s=np.mean(values),
                              between_process_cv=np.std(values,ddof=1)/np.mean(values) if len(rows)>1 else '',
                              within_run_cv=np.mean([r['runtime_sd_s']/r['runtime_s'] for r in rows]),
                              memory_positive=sum(positive(r['memory_mb']) for r in rows),memory_observations=len(rows)))
        for target in targets:
            if target not in cells:
                continue
            for protocol in ('available','common'):
                lower = sorted(m for m in cells if m < target)
                if protocol == 'common':
                    lower = [m for m in lower if m in ((1000,2000,5000) if local else (1000,10000,50000))]
                for metric, field in (('runtime','runtime_s'),('memory','memory_mb')):
                    train = [(m,[r[field] for r in cells[m] if positive(r[field])]) for m in lower]
                    train = [(m,v) for m,v in train if v]
                    actuals = [r[field] for r in cells[target] if positive(r[field])]
                    x = np.array([m for m,_ in train]); y = np.array([np.mean(v) for _,v in train])
                    # Costs are unique acquisition costs for this protocol and
                    # series/target; NOT multiplied by the number of models.
                    if metric == 'runtime':
                        used = [r for m in lower for r in cells[m]]
                        proxy_s = sum(r['runtime_s'] for r in used)
                        probes.append(dict(series=sid,campaign=meta['campaign'],target=target,protocol=protocol,
                            probe_counts=' '.join(map(str,lower)),probe_cells=len(used),
                            one_execution_each_s=proxy_s,
                            timed_execution_s=sum(r['runtime_s']*r['n_runs'] for r in used) if local else '',
                            observed_process_wall_s=sum(r['process_wall_s'] for r in used) if local else '',
                            priced_cells=sum(positive(r['rate_usd_hour']) for r in used),
                            one_execution_each_usd=sum(r['runtime_s']*r['rate_usd_hour']/3600 for r in used if positive(r['rate_usd_hour'])),
                            probe_to_target_ratio=proxy_s/np.mean([r['runtime_s'] for r in cells[target]])))
                    for name in MODELS:
                        row = {k:meta[k] for k in ('campaign','workload','engine','ad_mode','instance','memory_kind','numerical_status')}
                        row.update(series=sid,target=target,protocol=protocol,metric=metric,model=name,
                                   n_probes=len(x),max_probe=int(max(x)) if len(x) else '',
                                   extrapolation_factor=target/max(x) if len(x) else '',status='ok')
                        if not actuals:
                            row['status']='missing positive target'; predictions.append(row); continue
                        row['observed'] = float(np.mean(actuals))
                        begin = time.perf_counter()
                        try:
                            predictor=fit_model(name,x,y)
                            mean,sd=predictor(np.array([target]))
                            row['predicted']=float(mean[0])
                            row['fit_ms']=(time.perf_counter()-begin)*1000
                            if not positive(row['predicted']):
                                row['status']='invalid physical prediction'
                            row['abs_error']=abs(row['predicted']-row['observed'])
                            row['relative_error']=row['abs_error']/row['observed']
                            row['signed_relative_error']=(row['predicted']-row['observed'])/row['observed']
                            if sd is not None:
                                row['interval_kind']='GP conditional latent 95%'
                                row['lower']=float(mean[0]-1.96*sd[0]); row['upper']=float(mean[0]+1.96*sd[0])
                            elif local:
                                # Resample process means at each training path
                                # count only; never resample or fit the target.
                                rng=np.random.default_rng(20261118)
                                draws=[]
                                for _ in range(100):
                                    boot_y=[np.mean(rng.choice(v,size=len(v),replace=True)) for _,v in train]
                                    pred,_=fit_model(name,x,boot_y)(np.array([target])); draws.append(pred[0])
                                row['interval_kind']='training process bootstrap percentile 95%'
                                row['lower'],row['upper']=map(float,np.quantile(draws,[.025,.975]))
                            if 'lower' in row:
                                row['covered']=int(row['lower'] <= row['observed'] <= row['upper'])
                                row['relative_interval_width']=(row['upper']-row['lower'])/row['observed']
                        except (ValueError,np.linalg.LinAlgError) as exc:
                            row['status']=str(exc)
                        row['fit_and_interval_ms']=(time.perf_counter()-begin)*1000
                        predictions.append(row)
    return predictions,probes,noise


def summarise(predictions, keys):
    groups=defaultdict(list)
    for r in predictions:
        groups[tuple(r[k] for k in keys)].append(r)
    summaries=[]
    for key,rows in sorted(groups.items()):
        row=dict(zip(keys,key)); valid=[r for r in rows if r['status']=='ok']
        row.update(attempted=len(rows),valid=len(valid),unavailable=sum('predicted' not in r for r in rows),
                   invalid_predictions=sum(r['status']=='invalid physical prediction' for r in rows))
        for field in ('abs_error','relative_error','fit_ms','fit_and_interval_ms'):
            if valid:
                a=[r[field] for r in valid]
                row.update({f'{field}_{k}':float(v) for k,v in zip(('median','p90','worst'),np.quantile(a,[.5,.9,1]))})
        ci=[r for r in valid if 'covered' in r]
        row.update(interval_n=len(ci),coverage=np.mean([r['covered'] for r in ci]) if ci else '',
                   median_relative_interval_width=np.median([r['relative_interval_width'] for r in ci]) if ci else '')
        summaries.append(row)
    return summaries


def selection_diagnostics(data, predictions):
    # Output contracts are fixed: price-only OR a workload's complete AD vector.
    # Asian results remain explicitly exploratory due to missing numerical audit.
    truth=defaultdict(list)
    for r in data:
        if r['numerical_status'] in ('failed','excluded_rust_lv'):
            continue
        task='price_only' if r['ad_mode']=='none' else 'ad_required'
        key=(r['campaign'],r['workload'],r['fixed_parameters'],task,r['M'])
        truth[key].append(r)
    lookup={(r['series'],r['target'],r['protocol'],r['metric'],r['model']):r for r in predictions}
    out=[]
    evaluated_targets={(r['campaign'],r['target']) for r in predictions}
    for (campaign,workload,params,task,target),raw in sorted(truth.items()):
        if (campaign,target) not in evaluated_targets:
            continue
        configs=defaultdict(list)
        for r in raw: configs[r['series']].append(r)
        if len(configs)<2: continue
        # T,S for local/all historical, and T,S,$ on the historically priced subset.
        for objective in ('runtime','runtime_memory','runtime_memory_cost'):
            selected={s:rr for s,rr in configs.items() if objective!='runtime_memory_cost' or positive(rr[0]['rate_usd_hour'])}
            if len(selected)<2: continue
            sids=sorted(selected)
            for protocol in ('available','common'):
                for model in MODELS:
                    row=dict(campaign=campaign,workload=workload,task=task,target=target,objective=objective,
                             protocol=protocol,model=model,pool_size=len(sids),status='ok')
                    obs=[]; pred=[]; variability=[]; eligible=True
                    for sid in sids:
                        rr=selected[sid]
                        rt=lookup.get((sid,target,protocol,'runtime',model))
                        mem=lookup.get((sid,target,protocol,'memory',model))
                        if rt is None or rt['status']!='ok' or (objective!='runtime' and (mem is None or mem['status']!='ok' or not all(positive(r['memory_mb']) for r in rr))):
                            eligible=False;break
                        a=[np.mean([r['runtime_s'] for r in rr])]; b=[rt['predicted']]
                        variability.append(max(r['runtime_sd_s'] for r in rr))
                        if objective!='runtime':
                            a.append(np.mean([r['memory_mb'] for r in rr])); b.append(mem['predicted'])
                        if objective=='runtime_memory_cost':
                            rate=rr[0]['rate_usd_hour']; a.append(a[0]*rate/3600); b.append(b[0]*rate/3600)
                        obs.append(a);pred.append(b)
                    if not eligible:
                        row['status']='incomplete full pool predictions or positive memory';out.append(row);continue
                    a,b=np.array(obs),np.array(pred)
                    fastest=int(np.argmin(a[:,0])); chosen=int(np.argmin(b[:,0]))
                    margin=max(.05*a[fastest,0],2*math.hypot(variability[chosen],variability[fastest]))
                    row.update(fastest_exact=int(chosen==fastest),fastest_within_noise_margin=int(a[chosen,0]-a[fastest,0]<=margin),
                               runtime_regret=a[chosen,0]/a[fastest,0]-1,
                               true_fastest=sids[fastest],predicted_fastest=sids[chosen])
                    pairs=[(i,j) for i in range(len(a)) for j in range(i)
                           if abs(a[i,0]-a[j,0])>max(.05*min(a[i,0],a[j,0]),2*math.hypot(variability[i],variability[j]))]
                    row['separated_pairs']=len(pairs)
                    row['pair_accuracy']=np.mean([np.sign(a[i,0]-a[j,0])==np.sign(b[i,0]-b[j,0]) for i,j in pairs]) if pairs else ''
                    if objective!='runtime':
                        actual=pareto_indices(a); predicted=pareto_indices(b); hit=len(actual&predicted)
                        row.update(pareto_precision=hit/len(predicted),pareto_recall=hit/len(actual),
                                   pareto_f1=2*hit/(len(predicted)+len(actual)),false_eliminations=len(actual-predicted),
                                   true_frontier_size=len(actual),predicted_frontier_size=len(predicted))
                        # 5% objective boxes are sensitivity analysis, not a CI.
                        robust={i for i,v in enumerate(a) if not any(np.all(w*1.05 < v*.95) for j,w in enumerate(a) if i!=j)}
                        row['robust_5pct_frontier_recall']=len(robust&predicted)/len(robust)
                    out.append(row)
    return out


def plot(predictions, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,(campaign,metric) in zip(axs.flat, [('historical','runtime'),('historical','memory'),('local','runtime'),('local','memory')]):
        for name in MODELS:
            values=sorted(r['relative_error']*100 for r in predictions if r['model']==name and r['status']=='ok'
                          and r['metric']==metric and r['protocol']=='available' and (r['campaign'].startswith('local') == (campaign=='local')))
            if values: ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=f'{name} (n={len(values)})')
        ax.set(xscale='symlog',xlabel='Absolute relative error (%)',ylabel='Empirical CDF',title=f'{campaign}: {metric}')
        ax.grid(alpha=.25)
        if ax.lines: ax.legend(fontsize=8)
    fig.savefig(out/'error_distributions.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,metric in zip(axs,('runtime','memory')):
        for name in MODELS:
            rows=[r for r in predictions if r['campaign'].startswith('local') and r['metric']==metric and r['status']=='ok' and r['protocol']=='available' and r['model']==name]
            targets=sorted({r['target'] for r in rows})
            ax.plot(targets,[np.median([r['relative_error'] for r in rows if r['target']==t])*100 for t in targets],'-o',label=name)
        ax.set(xlabel='Held-out target M',ylabel='Median relative error (%)',title=f'Local {metric} by target',xscale='log')
        ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.savefig(out/'errors_by_target.png',dpi=150);plt.close(fig)


def plot_scaling(data, out):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,(campaign,workload,metric,instance,mode) in zip(axs,[
            ('sha_cloud_profiler_v4','european','runtime_s','n2-standard-4','none'),
            ('local_repeated_v1','european_local_vol','runtime_s','local-arm64',None),
            ('local_repeated_v1','european_local_vol','memory_mb','local-arm64',None)]):
        groups=defaultdict(lambda:defaultdict(list))
        for r in data:
            if r['campaign']==campaign and r['workload']==workload and r['instance']==instance and (mode is None or r['ad_mode']==mode):
                groups[r['engine']+'/'+r['ad_mode']][r['M']].append(r[metric])
        for label,counts in sorted(groups.items()):
            x=sorted(counts); y=[np.mean(counts[m]) for m in x]
            ax.plot(x,y,'-o',label=label,markersize=3)
            ax.fill_between(x,[min(counts[m]) for m in x],[max(counts[m]) for m in x],alpha=.15)
        ax.set(xscale='log',xlabel='Path count M',ylabel='Runtime (s)' if metric=='runtime_s' else 'Sampled absolute RSS (MiB)',
               title='Cloud GBM ranking crossover' if campaign.startswith('sha') else 'Local flat LV, N=32')
        if metric=='runtime_s': ax.set_yscale('log')
        ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.savefig(out/'scaling_regimes.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',nargs='+',type=Path,default=[OUT/'historical_observations.csv',OUT/'local_observations.csv'])
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();data=read_data(args.data)
    predictions,probes,noise=evaluate(data)
    selections=selection_diagnostics(data,predictions)
    paired=defaultdict(list)
    for r in predictions:
        paired[(r['series'],r['target'],r['protocol'],r['metric'])].append(r)
    paired_rows=[r for rows in paired.values() if len(rows)==len(MODELS) and all(r['status']=='ok' for r in rows) for r in rows]
    scope_rows=[dict(r,scope='cloud' if r['campaign'].startswith('sha') else 'local' if r['campaign'].startswith('local') else 'historical_scaling') for r in predictions]
    for filename,rows in [('scope_summary.csv',summarise(scope_rows,('scope','protocol','metric','model'))),('paired_summary.csv',summarise(paired_rows,('campaign','protocol','metric','model'))),('predictions.csv',predictions),('summary.csv',summarise(predictions,('campaign','protocol','metric','model'))),
                          ('by_target.csv',summarise(predictions,('campaign','target','protocol','metric','model'))),
                          ('by_configuration.csv',summarise(predictions,('campaign','engine','ad_mode','protocol','metric','model'))),
                          ('selection.csv',selections),('probe_costs.csv',probes),('noise.csv',noise)]:
        write_csv(args.out/filename,rows)
    registry={r['series']:{k:r[k] for k in ('series','campaign','workload','engine','ad_mode','instance','region','commit','fixed_parameters')} for r in data}
    write_csv(args.out/'series.csv',list(registry.values()))
    # Save a compact, inspectable failure sample in Git; full predictions are
    # regenerated locally and intentionally excluded as a multi-MB artifact.
    worst=sorted((r for r in predictions if 'relative_error' in r),key=lambda r:r['relative_error'],reverse=True)[:30]
    write_csv(args.out/'worst_cases.csv',worst)
    plot(predictions,args.out)
    plot_scaling(data,args.out)
    metadata=dict(input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.data},
                  observations=len(data),prediction_attempts=len(predictions),
                  fit_total_s=sum(r.get('fit_ms',0) for r in predictions)/1000,
                  fit_and_interval_total_s=sum(r.get('fit_and_interval_ms',0) for r in predictions)/1000,
                  analysis_wall_s=time.perf_counter()-start,python=sys.version,numpy=np.__version__)
    (args.out/'execution.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))

if __name__=='__main__': main()
