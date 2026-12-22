"""Faults inside decoders, in 10,000-shot blocks with a fixed plan: register planes of union-find,
BP message banks and priors, neural weights and activations, matching interfaces, and persistent
zeroed matching weights at distance 17 along a logical path or at random places."""
import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import scipy
import stim
import pymatching
import importlib
import faultline.decoders.common as original
from faultline.decoders.interfaces import Surface, Bicycle
from faultline.decoders.priors import unpack
from faultline.decoders.common import fates
from faultline.io import results, digest, encode

ROOT = results("decoder_internals")
BLOCKS = ROOT/"records"
CONFIG = BLOCKS/"config.json"
SEED = 0xC4211226
MAIN = tuple(range(1,17))+(33,66,132,198,263,264)
EXTRA = tuple(k for k in range(17,264) if k not in MAIN)
ARMS = {"surface": "faultline.decoders.union_find", "bicycle": "faultline.decoders.belief_propagation",
        "neural": "faultline.decoders.neural"}
N = 10000


def plan():
    jobs=[]
    for b in range(120):
        for d in (17,15):
            jobs.append(("clean",d,5000,b))
    for k in range(1,17):
        jobs.extend(("line",k,5000,b) for b in range(12))
    for k in MAIN:
        jobs.extend(("random",k,5000,b) for b in range(12))
    for k in EXTRA:
        jobs.extend(("screen",k,5000,b) for b in range(3))
    for b in range(20):
        for arm in ("surface","bicycle","neural"):
            for a,p in original.GRID[arm]:
                jobs.append((arm,a,p,b))
    return jobs


def seed(d,b):
    return int(np.random.SeedSequence([SEED,70,d,b]).generate_state(1,dtype=np.uint64)[0])


def permutation(b):
    return np.random.default_rng([SEED,71,b]).permutation(26398)[:264].tolist()


def path(job):
    return BLOCKS/("%s-%03d-%05d-%03d.json"%tuple(job))


def cache(b):
    return ROOT/"cache"/f"reference-{b:02}.npz"


def config():
    g=Surface(17,5000)
    assert g.e==26398 and len(g.line())==17
    controls={}
    for n,p in original.GRID["bicycle"]:
        code=Bicycle(n,p)
        loc=np.arange(n,dtype=np.int32)
        s=code.h.T.copy()
        y,_=code.decode(s)
        z,_=code.decode(s,3,loc)
        assert np.array_equal(y@code.h.T%2,s)
        assert np.array_equal(y^z,np.eye(n,dtype=np.uint8))
        assert np.array_equal(z@code.h.T%2^s,code.h.T)
        assert np.all(code.h.sum(axis=0)==3)
        controls[f"{n}-{p}"]=dict(columns=n,H=sha256(code.h.tobytes()).hexdigest())
    jobs=plan()
    assert len(set(jobs))==len(jobs)==1862
    return dict(root=SEED,versions=[sys.version,platform.machine(),np.__version__,stim.__version__,
                                    pymatching.__version__,scipy.__version__],block=N,
                jobs=[list(x) for x in jobs],main=list(MAIN),controls=controls,
                layouts=[permutation(i) for i in range(12)],line=g.line())


@lru_cache(None)
def graph(d):
    return Surface(d,5000)


def calibration(d,b,batch=N,store=False):
    g=graph(d)
    s,t=g.sample(N,seed(d,b))
    pred=np.concatenate([g.plain.decode_batch(s[j:j+batch])[:,0] for j in range(0,N,batch)])
    data=dict(seed=seed(d,b),n=N,fail=int((pred!=t).sum()),
              sha256=sha256(np.column_stack((t,pred)).tobytes()).hexdigest())
    if d==17 and b<12:
        y=g.matching(edges=True).decode_batch(s,bit_packed_predictions=True)
        assert np.array_equal(unpack(g,y,s),pred)
        data["packed"]=sha256(y.tobytes()).hexdigest()
        if store:
            dest=cache(b)
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(f,s=s,t=t,clean=pred,edges=y)
            dest.with_suffix(".tmp").replace(dest)
    return data


def persistent_weights(arm,k,b):
    g=graph(17)
    ids=(g.line() if arm=="line" else permutation(b))[:k]
    n=1000 if arm=="screen" else N
    ref=json.loads(path(("clean",17,5000,b)).read_text())["data"]
    with np.load(cache(b)) as z:
        s,t,clean,edges=z["s"][:n],z["t"],z["clean"],z["edges"]
    assert sha256(edges.tobytes()).hexdigest()==ref["packed"]
    assert sha256(np.column_stack((t,clean)).tobytes()).hexdigest()==ref["sha256"]
    t=t[:n]
    clean=clean[:n]
    raw=g.matching(ids,edges=True).decode_batch(s,bit_packed_predictions=True)
    answer=unpack(g,raw,s)
    changed=(raw!=edges[:n]).any(axis=1)
    return dict(ids=ids,**fates(changed,np.zeros(n,bool),answer!=clean,clean!=t,answer!=t))


def injection(arm,a,p,b):
    # The shared seed helpers read the module global at call time. Each
    # process handles one job at a time. Restore state before returning.
    prior=original.SEED
    try:
        original.SEED=SEED+100*b
        result=importlib.import_module(ARMS[arm]).simulate(a,p)
        return dict(root=original.SEED,**result)
    finally:
        original.SEED=prior


def run(job,stamp):
    arm,a,p,b=job
    file=path(job)
    need_cache=arm=="clean" and a==17 and b<12 and not cache(b).exists()
    if file.exists() and not need_cache:
        read(job,stamp)
        return
    if arm=="clean":
        data=calibration(a,b,store=True)
    elif arm in ("line","random","screen"):
        data=persistent_weights(arm,a,b)
    else:
        data=injection(arm,a,p,b)
    if file.exists():
        assert data==read(job,stamp)
        return
    result=dict(job=job,config=stamp,data=data,checksum=sha256(encode(data)).hexdigest())
    file.with_suffix(".tmp").write_bytes(encode(result))
    file.with_suffix(".tmp").rename(file)


def read(job,stamp):
    obj=json.loads(path(job).read_text())
    assert obj["config"]==stamp and obj["job"]==list(job)
    assert obj["checksum"]==sha256(encode(obj["data"])).hexdigest()
    return obj["data"]


def main():
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("run","check"))
    parser.add_argument("--workers",type=int,default=14)
    opts=parser.parse_args()
    BLOCKS.mkdir(parents=True,exist_ok=True)
    (ROOT/"cache").mkdir(exist_ok=True)
    cfg=config()
    if not CONFIG.exists():
        with CONFIG.open("x") as f:
            json.dump(cfg,f,indent=2)
    if cfg["jobs"]!=json.loads(CONFIG.read_text())["jobs"]:
        raise ValueError("results folder holds another configuration")
    stamp=digest(CONFIG)
    if opts.mode=="check":
        for job in plan():
            read(job,stamp)
        print("Block checks complete")
        return
    start=time.monotonic()
    with ProcessPoolExecutor(opts.workers) as pool:
        jobs=plan()
        first=[j for j in jobs if j[0]=="clean" and j[1]==17 and j[3]<12]
        other=[j for j in jobs if j not in first]
        rng=np.random.default_rng(SEED)
        rng.shuffle(other)
        done=0
        for group in (first,other):
            futures={pool.submit(run,j,stamp):j for j in group}
            for f in as_completed(futures):
                f.result()
                done+=1
                if done%10==0 or done==len(jobs):
                    print(done,len(jobs),round(time.monotonic()-start,1),futures[f],flush=True)


if __name__=="__main__":
    main()
