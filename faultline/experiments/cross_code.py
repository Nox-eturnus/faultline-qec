"""The same classical faults across four code families and five decoders: raw readings, detection
events, link formats, decoder inputs and registers, priors and the decoder output port, so the
ranking of fault sites can be compared between codes.

    python -m faultline.experiments.cross_code {run,check}"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import argparse
import json
import sys
import time
import numpy as np
import scipy
from faultline.codes import memory, stim, pm, chromobius, csr_matrix
from faultline.syndrome import link, words
from faultline.decoders.common import fates
from faultline.io import results, digest
from faultline.decoders.union_find import planes, inspect

ROOT=results("cross_code")
CONFIG=ROOT/"records"/"config.json"
SEED=0xE5211226
N=10000
KINDS=("surface","colour","toric","bicycle")


def grid():
    for kind in KINDS:
        for tier in (0,1):
            d=((72,144) if kind=="bicycle" else (5,7))[tier]
            for p in (5000,20000):
                reps={"surface":76,"colour":80,"toric":70,"bicycle":10}[kind]
                for b in range(reps):
                    yield kind,d,p,b


def streams(key):
    kind,d,p,b=key
    seq=np.random.SeedSequence([SEED,KINDS.index(kind),d,p,b]).spawn(64)
    return int(seq[0].generate_state(1,dtype=np.uint64)[0]),seq


def file(key):
    return ROOT/"records"/("%s-%03d-%05d-%03d.json"%tuple(key))


def config():
    keys=list(grid())
    return dict(seed=SEED,n=N,keys=[list(k) for k in keys],seeds=[streams(k)[0] for k in keys],
                versions=[sys.version,np.__version__,stim.__version__,pm.__version__,scipy.__version__,
                          chromobius.__version__])


def validate():
    assert __debug__
    if config()["keys"]!=json.loads(CONFIG.read_bytes())["keys"]:
        raise ValueError("results folder holds another configuration")
    return digest(CONFIG)


def save(path,obj):
    raw=json.dumps(obj,sort_keys=True,indent=2)+"\n"
    with path.with_suffix(".tmp").open("w",encoding="utf8") as f:
        f.write(raw)
    path.with_suffix(".tmp").replace(path)


def simulate(key,parts=1):
    kind,d,p,b=key
    a=memory(kind,d,p)
    seed,seq=streams(key)
    def pos(i,w):
        return np.random.default_rng(seq[i]).integers(w,size=N,dtype=np.int32)
    raw,s,t=a.sample(N,seed)
    ix=np.arange(N)
    assert not a.project(s)[1].any()
    chunks=np.array_split(ix,parts)
    rows={}
    def flip(x,i,w):
        y=x.copy()
        y[ix,pos(i,w)]^=1
        return y
    changed=raw.copy()
    changed[ix,pos(1,a.m)]^=True
    first,target=a.convert.convert(measurements=changed,separate_observables=True)
    delta=(s^first)
    assert np.array_equal(t,target[:,0]) and (delta.sum(1)==2).all()
    assert np.array_equal(delta[:,:a.m],delta[:,a.m:])
    path=[("S1",first.astype(np.uint8),a.m,0),("S2",flip(s,2,a.width),a.width,0)]
    packed=np.packbits(s,axis=1,bitorder="little")
    frame=words(packed,a.width)
    sizes=np.diff(frame[2])*a.width.bit_length()
    for j,label in enumerate(("sparse","rle"),3):
        altered,bad=link(packed,a.width,frame,pos(j,sizes),j==4)
        path.append((label,np.unpackbits(altered,axis=1,count=a.width,bitorder="little"),
                     sizes,int(bad.sum())))
    path.append(("input",flip(s,5,a.width),a.width,0))
    for decoder in (("matching","UF") if kind=="surface" else (kind,)):
        colour=kind=="colour"
        bp=kind=="bicycle"
        uf=decoder=="UF"
        if bp:
            check=csr_matrix(a.matrix)
        def solve(x,*arg):
            if bp or uf:
                f=a.bp if bp else a.uf
                ans=[f(x[i],*(v[i] if isinstance(v,np.ndarray) else v for v in arg))
                     for i in chunks]
                y,flag=map(np.concatenate,zip(*ans))
                return y,flag
            f=a.colour if colour else a.edge.decode_batch
            return np.concatenate([f(x[i]) for i in chunks]),np.zeros(N,np.uint8)
        def observe(y):
            if bp:
                return (y@a.obs%2).astype(bool),((check@y.T).T%2!=s).any(1)
            if colour:
                return y.astype(bool),np.zeros(N,bool)
            return inspect(a.g,y,s)
        ref,flag=solve(s)
        q,invalid=observe(ref)
        assert not invalid.any() and (bp or not flag.any())
        if not (colour or bp or uf):
            assert np.array_equal(q,a.g.plain.decode_batch(s)[:,0])
        clean=q!=t
        def record(name,y,width,flag=None,off=None,malformed=0):
            z,bad=observe(y)
            if off is None:
                off=np.zeros(N,bool)
            if flag is None:
                flag=np.zeros(N,np.uint8)
            if uf:
                bad|=flag.astype(bool)
            changed=(y!=ref) if colour else (y!=ref).any(1)
            stats=fates(changed,bad,z!=q,clean,z!=t)
            rows[decoder+"/"+name]=dict(**stats,bits=int(np.broadcast_to(width,(N,)).sum()),
                malformed=malformed,impossible=int(off.sum()),traps=int(flag.sum()) if uf else 0,
                osd=int(flag.sum()) if bp else 0,reject_harm=int(((off|(z!=t))&~clean).sum()),
                reject_repair=int((~off&(z==t)&clean).sum()))
        for name,x,w,malformed in path:
            valid,off=a.project(x)
            if name in ("input","S2"):
                assert (off.all() if kind in ("toric","bicycle") else not off.any())
            if name=="S1":
                assert not off.any()
            y,flags=solve(valid)
            record(name,y,w,flags,off,malformed)
        # Common decoder port after conversion into one predicted observable.
        rows[decoder+"/S6"]=dict(**fates(np.ones(N,bool),np.zeros(N,bool),np.ones(N,bool),
                    clean,~clean),bits=N,malformed=0,impossible=0,traps=0,osd=0,
                    reject_harm=int((~clean).sum()),reject_repair=int(clean.sum()))
        if uf:
            for j,(label,field,bit) in enumerate(planes(a.width),10):
                width=a.g.e if field==3 else a.width
                y,tr=solve(s,field,bit,pos(j,width))
                record(label,y,width,tr)
        elif bp:
            for label,field,w in (("v2c",1,6*len(a.g.col)),("c2v",5,6*len(a.g.col)),
                                  ("prior",2,6*a.g.n),("decision",3,a.g.n)):
                y,flags=solve(s,field,pos(10+field,w))
                record(label,y,w,flags)
                assert rows[decoder+"/"+label]["visible"]==(N if field==3 else 0)
        else:
            if not colour:
                record("edge",flip(ref,6,a.g.e),a.g.e)
            if b==0:
                width=a.circuit.detector_error_model().num_errors if colour else a.g.e
                loc=pos(7,width)
                y=np.empty_like(ref)
                for i in np.unique(loc):
                    ids=loc==i
                    model=a.prior(i)
                    y[ids]=a.colour(s[ids],model) if colour else model.decode_batch(s[ids])
                record("prior",y,width)
                assert not rows[decoder+"/prior"]["visible"]
    return dict(key=list(key),seed=seed,input=sha256(raw.tobytes()).hexdigest(),
                circuit=sha256(str(a.circuit).encode()).hexdigest(),rows=rows)


def worker(key):
    return simulate(key)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cmd",choices=("run","check"))
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    assert __debug__
    (ROOT/"records").mkdir(parents=True,exist_ok=True)
    if not CONFIG.exists():
        save(CONFIG,config())
    h=validate()
    print(h,flush=True)
    jobs=[]
    for key in grid():
        if file(key).exists():
            j=json.loads(file(key).read_bytes())
            assert j["key"]==list(key) and j["config"]==h and j["seed"]==streams(key)[0]
        else:
            jobs.append(key)
    if args.cmd=="run":
        jobs.sort(key=lambda k:(k[3],-KINDS.index(k[0])))
        start=time.monotonic()
        with ProcessPoolExecutor(args.workers) as pool:
            tasks={pool.submit(worker,k):k for k in jobs}
            for i,f in enumerate(as_completed(tasks),1):
                key=tasks[f]
                save(file(key),dict(f.result(),config=h))
                if i%50==0 or i==len(tasks):
                    print(i,len(tasks),round(time.monotonic()-start,1),flush=True)
    else:
        assert not jobs
    validate()


if __name__=="__main__":
    main()
