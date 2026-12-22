"""Checked transport and checked decoders. Syndrome links carry a one-bit parity (dense words,
sparse lists, run lengths and bursts of up to eight flips), decoders are guarded by an output
consistency check with retry, and each faulty shot is paired with its clean twin so the faults a
check removes and the repairs it gives back are counted separately.

    python -m faultline.experiments.protection {link,decoder} {run,check}"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
from time import monotonic

import numpy as np
import scipy
import stim
import pymatching
from faultline import syndrome as syn
from faultline.decoders.common import GRID
from faultline.io import results, digest, encode
from faultline.protection import parity, vote

ROOT = results("protection")
SEED = 0xD4211226
REPS = (40,20,10,6,4,3,2,2,1,1)


def schedule(arm):
    if arm == "link":
        for basis,(i,reps),r,p in product("XZ",enumerate(REPS),(1,3),(500,1000,2000,3000,5000)):
            yield basis,3+2*i,r,p,reps
    else:
        for name in ("surface","bicycle","neural"):
            for d,p in GRID[name]:
                for b in range(10):
                    yield name,d,b,p,1
        for b in range(2):
            yield "prior",17,b,5000,1


def filename(key):
    return ROOT/"records"/("%s-%02d-%02d-%05d-%02d.json"%tuple(key))


def config_path(arm):
    return ROOT/"records"/f"config_{arm}.json"


def config(arm):
    return dict(arm=arm,root=SEED,jobs=list(map(list,schedule(arm))),block=4000 if arm=="link" else 10000,
                versions=[sys.version,np.__version__,stim.__version__,pymatching.__version__,scipy.__version__])


def count(x):
    return int(np.count_nonzero(x))


def measure(clean,bad,flag,trap=None,width=1):
    fixed = np.where(flag,clean,bad)
    flags = np.column_stack((clean,bad,flag,fixed))
    return dict(n=len(clean),width=width,clean=count(clean),raw=count(bad),retry=count(flag),
                harm=count(bad & ~clean),repair=count(clean & ~bad),fixed=count(fixed),
                left=count(fixed & ~clean),restored=count(clean & ~fixed),
                traps=0 if trap is None else count(trap),
                sha256=sha256(np.packbits(flags).tobytes()).hexdigest())


def link_block(key,b,parts=1):
    basis,d,r,p,reps=key
    pipe=syn.setup(basis,d,r,p)
    n,w=4000,pipe.n_syn
    streams=np.random.SeedSequence([SEED,ord(basis),d,r,p,b]).spawn(12)
    seed=int(streams[0].generate_state(1,dtype=np.uint64)[0])
    meas=pipe.circuit.compile_sampler(seed=seed).sample(n,bit_packed=True)
    det,obs=syn.convert(pipe,meas)
    def decode(z):
        return np.concatenate([syn.decode(pipe,x,y) for x,y in
                               zip(np.array_split(z,parts),np.array_split(obs,parts))])
    clean=decode(det)
    rows={}
    no=np.zeros(n,bool)
    pos=np.arange(n)
    syn.toggle(meas,pos,np.random.default_rng(streams[1]).integers(w,size=n))
    changed,t=syn.convert(pipe,meas)
    assert np.array_equal(t,obs)
    rows["S1"]=measure(clean,decode(changed),no,width=w)
    stress=d<=11 and r==3 and p==2000 and b<5
    for length in range(1,9 if stress else 2):
        mask=np.zeros_like(det)
        start=np.random.default_rng(streams[1+length]).integers(w-length+1,size=n)
        for j in range(length):
            syn.toggle(mask,pos,start+j)
        flag=parity(mask)
        assert np.all(flag==bool(length%2))
        rows["S2" if length==1 else f"burst{length}"]=measure(clean,decode(det^mask),flag,width=w)
    frame=syn.words(det,w)
    sizes=np.diff(frame[2])*w.bit_length()
    for i,name in enumerate(("sparse","rle")):
        ix=np.random.default_rng(streams[10+i]).integers(sizes)
        z,malformed=syn.link(det,w,frame,ix,i==1)
        flag=parity((1<<(ix%8)).astype(np.uint8)[:,None])
        assert flag.all()
        rows[name]=dict(**measure(clean,decode(z),flag,width=w),bits=int(sizes.sum()),
                        malformed=count(malformed))
    wrong=~clean
    assert np.array_equal(vote(clean,clean,wrong),clean)
    rows["S7"]=measure(clean,wrong,no)
    if b==0:
        assert np.array_equal(clean,decode(det))
    return dict(seed=seed,rows=rows)


def compute(key,parts=1):
    if key[0] in ("X","Z"):
        return [link_block(key,b,parts) for b in range(key[-1])]
    from faultline.experiments.protection_decoders import simulate
    return [simulate(key,parts)]


def read(key,stamp):
    data=json.loads(filename(key).read_bytes())
    assert data["key"]==list(key) and data["config"]==stamp
    blocks=data["blocks"]
    assert len(blocks)==key[-1] and data["digest"]==sha256(encode(blocks)).hexdigest()
    return blocks


def run(key,stamp):
    dest=filename(key)
    if dest.exists():
        read(key,stamp)
        return
    blocks=compute(key)
    data=dict(key=key,config=stamp,blocks=blocks,digest=sha256(encode(blocks)).hexdigest())
    dest.with_suffix(".tmp").write_bytes(encode(data))
    dest.with_suffix(".tmp").rename(dest)


def main():
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["link","decoder"])
    parser.add_argument("mode",choices=["run","check"])
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    cfg=config(args.arm)
    jobs=list(schedule(args.arm))
    (ROOT/"records").mkdir(parents=True,exist_ok=True)
    path=config_path(args.arm)
    if not path.exists():
        with path.open("xb") as f:
            f.write(encode(cfg))
    if cfg["jobs"]!=json.loads(path.read_bytes())["jobs"]:
        raise ValueError("results folder holds another configuration")
    stamp=digest(path)
    if args.mode=="check":
        for j in jobs:
            read(j,stamp)
        print(args.arm,len(jobs),"cells verified")
        return
    start=monotonic()
    np.random.default_rng(SEED).shuffle(jobs)
    with ProcessPoolExecutor(args.workers) as pool:
        pending=[pool.submit(run,j,stamp) for j in jobs]
        for i,f in enumerate(as_completed(pending),1):
            f.result()
            if i%10==0 or i==len(jobs):
                print(i,len(jobs),round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
