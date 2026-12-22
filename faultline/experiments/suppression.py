"""Paired test of error suppression when raw readings are corrupted at 1e-4 per bit (distances 3, 5, 7)."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymatching
import scipy
import stim

from faultline import syndrome as syn
from faultline.io import results, digest, save, read

ROOT = results("budgets")
N = 50000
SEED = 0xF6211226
JOBS = [(b, d, i) for b in "XZ" for d, blocks in [(3,100),(5,200),(7,500)]
        for i in range(blocks)]


def config():
    return dict(jobs=list(map(list,JOBS)), seed=SEED, n=N,
                versions=[sys.version, np.__version__, stim.__version__, pymatching.__version__, scipy.__version__])


def block(job, parts=1, control=False):
    b, d, i = job
    a, c = np.random.SeedSequence([SEED,ord(b),d,i]).spawn(2)
    seed, mask_seed = [int(s.generate_state(1,dtype=np.uint64)[0]) for s in (a,c)]
    pipe = syn.setup(b,d,1,2000)
    meas = pipe.circuit.compile_sampler(seed=seed).sample(N,bit_packed=True)
    det, obs = syn.convert(pipe,meas)

    def decode(z,t):
        return np.concatenate([syn.decode(pipe,x,y) for x,y in
                               zip(np.array_split(z,parts),np.array_split(t,parts))])

    clean = decode(det,obs)
    w = pipe.n_syn
    rng = np.random.default_rng(mask_seed)
    spots = np.cumsum(rng.geometric(.0001, size=N))-1
    assert spots[-1] >= N*w
    rows, bits = divmod(spots[spots<N*w],w)
    changed = np.unique(rows)
    syn.toggle(meas,rows,bits)
    z, t = syn.convert(pipe,meas[changed])
    assert np.array_equal(obs[changed],t)
    bad = clean.copy()
    bad[changed] = decode(z,t)
    if control:
        assert np.array_equal(decode(*syn.convert(pipe,meas)),bad)
        syn.toggle(meas,rows,bits)
        assert np.array_equal(decode(*syn.convert(pipe,meas)),clean)
        assert np.array_equal(decode(det ^ np.zeros_like(det),obs),clean)
    return dict(job=list(job),seed=seed,mask_seed=mask_seed,flips=len(rows),changed=len(changed),
                clean=syn.counts(clean,clean),injected=syn.counts(bad,clean))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["run","check"])
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    (ROOT/"records").mkdir(parents=True,exist_ok=True)
    path = ROOT/"records"/"config.json"
    cfg = config()
    if not path.exists():
        save(path,cfg,"xb")
    assert json.loads(path.read_bytes())["jobs"]==cfg["jobs"], "results folder holds another configuration"
    print(digest(path),flush=True)
    if args.mode=="run":
        journal = ROOT/"records"/"suppression.jsonl"
        done = [json.loads(line) for line in journal.read_bytes().splitlines()] if journal.exists() else []
        assert [x["job"] for x in done]==cfg["jobs"][:len(done)]
        with ProcessPoolExecutor(args.workers) as pool, journal.open("ab") as f:
            for i, record in enumerate(pool.map(block,JOBS[len(done):]),len(done)+1):
                f.write(json.dumps(record,sort_keys=True).encode()+b"\n")
                f.flush()
                if i%100==0:
                    print(i,flush=True)


if __name__=="__main__":
    main()
