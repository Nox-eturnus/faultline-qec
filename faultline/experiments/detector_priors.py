"""Can the decoder be told about classical flips? Matching graphs with an extra error probability on
every detection event are compared with the plain graph on the same shots: clean failures, one
flipped event bit, and an added event-bit error rate at the level the prior assumes.

    python -m faultline.experiments.detector_priors {run,check}"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np
import pymatching
import stim

from faultline.detector_models import decoder, distances, extended, geometry, predict
from faultline.syndrome import RATES, setup, toggle
from faultline.io import results, digest

ROOT = results('detector_priors')
CONFIG = ROOT/'records'/'config.json'
SEED = 0xB3201226
BLOCK = 4000
KSHOTS = [1000, 340, 132, 64, 36, 24, 20, 16, 16, 16]


def config():
    cells = [[b,d,m,p,KSHOTS[(d-3)//2]*1000] for d,m,p,b in product(
        range(3,22,2), (1,3), (500,1000,2000,3000,5000), 'XZ')]
    return dict(cells=cells, block=BLOCK, seed=SEED, rates=list(RATES),
                versions=[sys.version, np.__version__, stim.__version__, pymatching.__version__])


def contrast(before, after):
    return [int((~before & after).sum()), int((before & ~after).sum())]


def block(i, j, pipe, graphs, zero, layer, n=BLOCK):
    streams = np.random.SeedSequence([SEED, i, j]).spawn(5)
    seed = int(streams[0].generate_state(1, dtype=np.uint64)[0])
    det, obs = pipe.circuit.compile_detector_sampler(seed=seed).sample(
        n, bit_packed=True, separate_observables=True)
    obs = obs[:, 0].astype(bool)
    width = len(layer)
    positions = np.random.default_rng(streams[1]).integers(width, size=n)
    dirty = det.copy()
    toggle(dirty, np.arange(n), positions)
    clean = predict(pipe.decoder, det) ^ obs
    single = predict(pipe.decoder, dirty) ^ obs
    if j == 0:
        for x, y in [(det, clean), (dirty, single)]:
            if not np.array_equal(predict(zero, x) ^ obs, y):
                raise ValueError("zero prior changes the decoder")
    result = dict(seed=seed, clean=int(clean.sum()), single=contrast(clean,single),
                  layers=np.bincount(layer[positions], minlength=int(layer.max()+1)).tolist(),
                  rates=[])
    h = hashlib.sha256()
    for x in (det, obs, positions, clean, single):
        h.update(x.tobytes())
    for graph, rate, stream in zip(graphs, RATES, streams[2:], strict=True):
        base = predict(graph, det) ^ obs
        changed = predict(graph, dirty) ^ obs
        rng = np.random.default_rng(stream)
        k = rng.binomial(n*width, rate/1e6)
        where = rng.choice(n*width, k, replace=False)
        rows, inv = np.unique(where//width, return_inverse=True)
        a, u = base.copy(), clean.copy()
        if len(rows):
            masked = det[rows]
            toggle(masked, inv, where % width)
            a[rows] = predict(graph, masked) ^ obs[rows]
            u[rows] = predict(pipe.decoder, masked) ^ obs[rows]
        for x in (where, base, changed, a, u):
            h.update(x.tobytes())
        def histogram(mask):
            return np.bincount(layer[positions[mask]], minlength=len(result['layers'])).tolist()
        result['rates'].append(dict(ppm=rate, flips=int(k), dirty=len(rows),
            clean=int(base.sum()), cost=contrast(clean,base), single=contrast(base,changed),
            harm=histogram(changed & ~base), repair=histogram(base & ~changed),
            plain_rate=int(u.sum()), aware_rate=int(a.sum()), net=contrast(u,a),
            plain_excess=contrast(clean,u), aware_excess=contrast(base,a)))
    result['sha256'] = h.hexdigest()
    return result


def prepare(cell):
    b,d,m,p,_ = cell
    pipe = setup(b,d,m,p)
    near, edge, layer = geometry(pipe.circuit,b,d)
    zero = extended(pipe, 'S2', 0)
    graphs = [decoder(extended(pipe,'S2',r/1e6)) for r in RATES]
    info = distances(pipe,zero,graphs,edge)
    info.update(near=int(near.sum()), edge=int(edge.sum()), width=len(near))
    return info, pipe, graphs, decoder(zero), layer


def simulate(i, cell, pending):
    info, *args = prepare(cell)
    return info, {j:block(i,j,*args) for j in pending}


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, separators=(',',':')), encoding='utf8')
    tmp.replace(path)


def inspect_cell(i, cell, stamp):
    path = ROOT/'records'/f'{i:03}.json'
    obj = json.loads(path.read_bytes()) if path.exists() else dict(
        index=i, cell=cell, config=stamp, blocks={})
    if (obj['index'],obj['cell'],obj['config']) != (i,cell,stamp):
        raise ValueError("record belongs to another configuration")
    expected = range(cell[-1]//BLOCK)
    if set(obj['blocks']) - set(map(str, expected)):
        raise ValueError("Unexpected blocks")
    return path, obj, [j for j in expected if str(j) not in obj['blocks']]


def load_config():
    (ROOT/'records').mkdir(parents=True, exist_ok=True)
    if not CONFIG.exists():
        save(CONFIG, config())
    plan = json.loads(CONFIG.read_bytes())
    if plan['cells'] != config()['cells']:
        raise ValueError("results folder holds another configuration")
    return plan, digest(CONFIG)


def run(workers):
    plan, stamp = load_config()
    total = sum(c[-1] for c in plan['cells'])
    jobs = {}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Start the largest lattices early to avoid an expensive final queue.
        for i in reversed(range(len(plan['cells']))):
            cell = plan['cells'][i]
            path, obj, pending = inspect_cell(i,cell,stamp)
            done += len(obj['blocks'])*BLOCK
            if pending:
                jobs[pool.submit(simulate,i,cell,pending)] = path,obj
        def status():
            print(f'{done:,} / {total:,} shared shots', flush=True)
        status()
        for job in as_completed(jobs):
            path,obj = jobs[job]
            info, results = job.result()
            obj['model'] = info
            obj['blocks'].update({str(j):v for j,v in results.items()})
            save(path,obj)
            done += len(results)*BLOCK
            status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['run','check'])
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    if args.action == 'run':
        run(args.workers)
    plan, stamp = load_config()
    missing = sum(len(inspect_cell(i,c,stamp)[2]) for i,c in enumerate(plan['cells']))
    if missing:
        raise SystemExit(f'{missing} blocks missing')
    print(len(plan['cells']), 'cells complete')


if __name__ == '__main__':
    main()
