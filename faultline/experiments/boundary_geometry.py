"""Tests of the boundary-count prediction g = (R+1)/(4R) and its repair-corrected form g(1-2p) on
new simulated settings and on longer Willow records (20 to 100 cycles)."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pymatching
import scipy
import stim
from faultline import syndrome as syn
from faultline.experiments.willow_costs import ARCHIVE, LABELS, check_archive
from faultline.io import results, digest, save

ROOT=results("geometry")
N=10000
REPEAT=32
SEED=0xF7211226
SIM=list(product("XZ",(3,5,7),(2,3),(2000,4000,5000)))
HW=list(product(LABELS,"XZ",range(20,101,10)))
JOBS=[(arm,i,j) for arm,count in (("cal",40),("test",60),("willow",1))
      for i in range(36) for j in range(count)]


def seeds(job):
    arm,i,j=job
    seq=np.random.SeedSequence([SEED,("cal","test","willow").index(arm),i,j])
    return [int(x.generate_state(1,dtype=np.uint64)[0]) for x in seq.spawn(2)]


def filename(job):
    return ROOT/"records"/("%s-%02d-%02d.json"%tuple(job))


def config():
    return dict(seed=SEED,n=N,repeats=REPEAT,simulation=list(map(list,SIM)),hardware=list(map(list,HW)),
                jobs=[[*j,*seeds(j)] for j in JOBS],
                versions=[sys.version,stim.__version__,pymatching.__version__,np.__version__,scipy.__version__])


def bits_hash(*cols):
    return hashlib.sha256(np.packbits(np.column_stack(cols))).hexdigest()


def stats(clean,bad):
    h=bad & ~clean
    r=clean & ~bad
    return dict(harm=int(h.sum()),repair=int(r.sum()),bad=int(bad.sum()),
                harm_records=int(h.any(axis=0).sum()),repair_records=int(r.any(axis=0).sum()),
                sha256=hashlib.sha256(np.packbits(bad)).hexdigest())


def simulated(job):
    arm,i,j=job
    a,b=seeds(job)
    pipe=syn.setup(*SIM[i])
    raw=pipe.circuit.compile_sampler(seed=a).sample(N,bit_packed=True)
    det,obs=syn.convert(pipe,raw)
    clean=syn.decode(pipe,det,obs)
    out=dict(clean=int(clean.sum()),clean_hash=bits_hash(clean))
    if arm=="test":
        pos=np.random.default_rng(b).integers(pipe.n_syn,size=N)
        syn.toggle(det,np.arange(N),pos)
        bad=syn.decode(pipe,det,obs)
        out["S2"]=stats(clean,bad[None,:])
    return out


def willow_inputs(i):
    label,b,t=HW[i]
    w=t*24
    prefix=f"{ARCHIVE.stem}/surface_code_{label}/{b}/r{t:03d}/"
    with ZipFile(ARCHIVE) as z:
        def read(f):
            return z.read(prefix+f)
        def bits(f):
            return np.frombuffer(read(f+".b8"),np.uint8).reshape(N,-1)
        meta=json.loads(read("metadata.json"))
        assert (meta["shots"],meta["rounds"],meta["basis"])==(N,t,b)
        c=stim.Circuit(read("circuit_ideal.stim").decode())
        dem=stim.DetectorErrorModel(read(
             "decoding_results/correlated_matching_decoder_with_si1000_prior/error_model.dem").decode())
        assert (c.num_measurements,c.num_detectors,c.num_sweep_bits,c.num_observables)==(w+25,w,25,1)
        assert [len(op.targets_copy()) for op in c.flattened() if op.name=="M"]==[24]*t+[25]
        return (c,pymatching.Matching.from_detector_error_model(dem),bits("measurements"),
                bits("sweep_bits"),bits("detection_events"),bits("obs_flips_actual"))


def hardware(job):
    _,i,_=job
    c,model,meas,sweep,det,obs=willow_inputs(i)
    conv=c.compile_m2d_converter()
    def convert(x):
        return conv.convert(measurements=x,sweep_bits=sweep,bit_packed=True,separate_observables=True)
    def decode(x):
        return model.decode_batch(x,bit_packed_shots=True)[:,0]!=obs[:,0]
    z,t=convert(meas)
    assert np.array_equal(z,det) and np.array_equal(t,obs)
    clean=decode(det)
    out=dict(clean=int(clean.sum()),clean_hash=bits_hash(clean))
    for site,seed in zip(("S1","S2"),seeds(job)):
        rng=np.random.default_rng(seed)
        bad=[]
        for k in range(REPEAT):
            pos=rng.integers(c.num_detectors,size=N)
            x=(meas if site=="S1" else det).copy()
            syn.toggle(x,np.arange(N),pos)
            if site=="S1":
                x,truth=convert(x)
                assert np.array_equal(truth,obs)
                assert np.isin(np.bitwise_count(x^det).sum(axis=1),[1,2]).all()
            bad.append(decode(x))
        out[site]=stats(clean,np.array(bad))
    return out


def collect(job):
    return hardware(job) if job[0]=="willow" else simulated(job)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["run","check"])
    p.add_argument("--workers",type=int,default=12)
    args=p.parse_args()
    check_archive()
    (ROOT/"records").mkdir(parents=True,exist_ok=True)
    config_path=ROOT/"records"/"config.json"
    cfg=config()
    if not config_path.exists():
        save(config_path,cfg,"xb")
    assert json.loads(config_path.read_bytes())["jobs"]==cfg["jobs"], "results folder holds another configuration"
    stamp=digest(config_path)
    print(stamp,flush=True)
    if args.mode!="run":
        return
    missing=[]
    for j in JOBS:
        if filename(j).exists():
            old=json.loads(filename(j).read_bytes())
            assert old["config"]==stamp and old["job"]==list(j)
        else:
            missing.append(j)
    np.random.default_rng(SEED).shuffle(missing)
    with ProcessPoolExecutor(args.workers) as pool:
        tasks={pool.submit(collect,j):j for j in missing}
        for k,task in enumerate(as_completed(tasks),1):
            job=tasks[task]
            result=task.result()
            path=filename(job)
            tmp=path.with_suffix(".pending")
            save(tmp,dict(job=list(job),config=stamp,seeds=seeds(job),**result))
            tmp.rename(path)
            if k%200==0 or k==len(missing) or job[0]=="willow":
                print(k,len(missing),job,flush=True)


if __name__=="__main__":
    main()
