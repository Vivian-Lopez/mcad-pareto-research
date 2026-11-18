"""Free local repeated MC+AD cells; each repetition is a fresh child process.

python experiments/collect_surrogate_local.py
Warm runtimes use BenchmarkRunner; absolute RSS is sampled every 1 ms only
around its timed calls (after warmup), separately from historical RSS deltas.
Memory is sampled process RSS, not an exact allocator or OS high-water peak.
"""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PATHS = (1000, 2000, 5000, 10000, 20000, 50000, 100000)


def cell(spec):
    import numpy as np
    import psutil
    from benchmarking.core.config import EuropeanOptionConfig, EuropeanLocalVolConfig
    from benchmarking.runner.runner import BenchmarkRunner
    from benchmarking.workloads.mc_cpu import CPUMonteCarloEngine, black_scholes_call
    from benchmarking.workloads.mc_jax import JAXMonteCarloEngine
    workload, engine_name, mode, paths, rep = spec
    config = (EuropeanOptionConfig(M=paths) if workload == 'european' else
              EuropeanLocalVolConfig(M=paths, N=32, theta=[math.log(math.expm1(.19)), 0., 0., 0.]))
    engine = CPUMonteCarloEngine() if engine_name == 'cpu' else JAXMonteCarloEngine()
    peak = [0]
    proc = psutil.Process()
    # Wrap the existing timing method so sampling excludes both warmup and the
    # runner's separately timed no-AD baseline for AD cells.
    class MeasuredRunner(BenchmarkRunner):
        def _run_with_timings(self, cfg, warmup, runs, ad):
            for _ in range(warmup):
                self.engine.run(cfg, ad)
            stop = threading.Event()
            def sample():
                while not stop.is_set():
                    peak[0] = max(peak[0], proc.memory_info().rss)
                    stop.wait(.001)
            thread = threading.Thread(target=sample)
            thread.start()
            try:
                return super()._run_with_timings(cfg, 0, runs, ad)
            finally:
                peak[0] = max(peak[0], proc.memory_info().rss)
                stop.set()
                thread.join()
    # Avoid timing an additional baseline: only this workload/output contract.
    runner = MeasuredRunner(engine)
    start = time.perf_counter()
    runtimes, price, greeks, _ = runner._run_with_timings(config, 1, 5, mode)
    measure_wall = time.perf_counter()-start
    memory = peak[0]/2**20
    # Independent numerical checks happen AFTER measurement. CRN finite
    # differences check every requested Greek (not closed-form LV Greeks).
    max_fd_error = 0.
    if greeks:
        targets = [('S0', None, 'delta')]
        targets += ([('sigma', None, 'vega'), ('r', None, 'rho')] if workload == 'european' else
                    [('theta', i, f'd_{k}') for i, k in enumerate(('a0','a1','a2','b1'))] + [('sigma_min', None, 'd_sigma_min')])
        for attr, index, key in targets:
            value = getattr(config, attr) if index is None else config.theta[index]
            h = 1e-5 * max(1., abs(value))
            def shifted(sign):
                if index is None:
                    return replace(config, **{attr: value+sign*h})
                theta = list(config.theta); theta[index] += sign*h
                return replace(config, theta=theta)
            fd = (engine.run(shifted(1), 'none')[0]-engine.run(shifted(-1), 'none')[0])/(2*h)
            max_fd_error = max(max_fd_error, abs(fd-greeks[key])/max(1., abs(fd)))
    # Both local workloads have sigma=.2 and exact log evolution. A deliberately
    # loose five-SE CLT check rejects gross errors without selecting on speed.
    reference = black_scholes_call(EuropeanOptionConfig())
    price_tolerance = 5*15/math.sqrt(paths)
    valid = (math.isfinite(price) and abs(price-reference) < price_tolerance and max_fd_error < .02
             and all(math.isfinite(v) for v in (greeks or {}).values()))
    return dict(campaign='local_repeated_v1', workload=workload, engine=engine_name,
                ad_mode=mode, instance='local-arm64', region='local', commit='working-tree',
                config_json=json.dumps(config.to_dict(), sort_keys=True), M=paths,
                repetition=rep, runtime_s=float(np.mean(runtimes)), runtime_sd_s=float(np.std(runtimes)),
                memory_mb=memory, memory_kind='sampled_absolute_rss', price=price,
                numerical_status='checked' if valid else 'failed', fd_error=max_fd_error,
                rate_usd_hour='', n_runs=5, warmup=1, measurement_wall_s=measure_wall,
                timings_json=json.dumps(runtimes), environment_json=json.dumps(runner.capture_environment(), sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cell', help=argparse.SUPPRESS)
    p.add_argument('--out', type=Path, default=ROOT/'results/surrogate_reliability/local_observations.csv')
    p.add_argument('--repetitions', type=int, default=3)
    args = p.parse_args()
    if args.repetitions < 2:
        p.error('--repetitions must be at least two independent processes')
    if args.cell:
        print(json.dumps(cell(json.loads(args.cell))))
        return
    import csv
    specs = [(w,e,a,m,r) for w in ('european','european_local_vol')
             for e,a in (('cpu','none'),('jax','none'),('jax','forward'),('jax','reverse'))
             for m in PATHS for r in range(args.repetitions)]
    random.Random(20261118).shuffle(specs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Do not silently resume/overwrite a measurement campaign.
    with args.out.open('x', newline='') as f:
        writer = None
        for i,spec in enumerate(specs):
            start = time.perf_counter()
            result = subprocess.run([sys.executable, __file__, '--cell', json.dumps(spec)],
                                    capture_output=True, text=True, check=True, timeout=180,
                                    env={**os.environ, 'JAX_PLATFORMS':'cpu'})
            row = json.loads(result.stdout)
            row['process_wall_s'] = time.perf_counter()-start
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n"); writer.writeheader()
            writer.writerow(row); f.flush()
            print(f'{i+1}/{len(specs)} {spec} valid={row["numerical_status"]}', flush=True)

if __name__ == '__main__':
    main()
