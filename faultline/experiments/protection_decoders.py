"""Decoder arm of the protection experiment: union-find with the consistency check and retry,
matching interfaces, BP+OSD with the syndrome check, matching with corrupted priors, and the
neural decoders, all with paired clean and faulty shots and no state reused between shots."""
import numpy as np
from faultline.decoders.common import Surface, Bicycle, MODELS
from faultline.experiments.protection import SEED, measure
from faultline.decoders.union_find import planes, inspect
from faultline.decoders.priors import unpack
from faultline.decoders.neural import predict, adjacency

N=10000


def simulate(key,parts=1):
    name,d,b,p,_=key
    arm=("surface","bicycle","neural","prior").index(name)
    seq=np.random.SeedSequence([SEED,100+arm,d,p,b]).spawn(32)
    seed=int(seq[0].generate_state(1,dtype=np.uint64)[0])
    def position(j,width):
        return np.random.default_rng(seq[j]).integers(width,size=N,dtype=np.int32)
    chunks=np.array_split(np.arange(N),parts)
    rows={}
    info={}
    if name=="bicycle":
        g=Bicycle(d,p)
        x=(np.random.default_rng(seed).random((N,d))<p/1e6).astype(np.uint8)
        s=x@g.h.T%2
        def solve(field=0,loc=None):
            return np.concatenate([g.decode(s[i],field,None if loc is None else loc[i])[0]
                                   for i in chunks])
        def error(y):
            return (((y^x)@g.test.T)%2).any(axis=1)
        ref=solve()
        assert np.array_equal(ref@g.h.T%2,s)
        clean=error(ref)
        for label,field,width in (("v2c",1,6*len(g.col)),("c2v",5,6*len(g.col)),
                                  ("prior",2,6*d),("decision",3,d)):
            y=solve(field,position(field,width))
            reject=(y@g.h.T%2!=s).any(axis=1)
            assert (reject.all() if field==3 else not reject.any())
            if field==3 and b==0:
                assert np.array_equal(g.decode(s[reject][:100])[0],ref[:100])
            rows[label]=measure(clean,error(y),reject,width=width)
        info=dict(vertices=g.m,edges=d,incidence=int(g.h.sum()))
    else:
        g=Surface(d,p)
        s,t=g.sample(N,seed)
        info=dict(vertices=g.n,edges=g.e,incidence=int(g.h.nnz))
        if name=="surface":
            def uf(field=0,bit=0,loc=None):
                pairs=[g.uf(s[i],field,bit,None if loc is None else loc[i]) for i in chunks]
                return tuple(np.concatenate(z) for z in zip(*pairs))
            ref,tr=uf()
            q,bad=inspect(g,ref,s)
            assert not (bad.any() or tr.any())
            for j,(label,field,bit) in enumerate(planes(g.n),1):
                width=g.e if field==3 else g.n
                y,tr=uf(field,bit,position(j,width))
                z,invalid=inspect(g,y,s)
                reject=invalid|(tr!=0)
                if b==0 and reject.any():
                    ix=np.flatnonzero(reject)[:32]
                    retry,tr2=g.uf(s[ix])
                    assert not tr2.any() and np.array_equal(retry,ref[ix])
                rows[label]=measure(q!=t,z!=t,reject,tr,width)
            mw=g.matching(edges=True)
            def solve(a):
                return np.concatenate([mw.decode_batch(a[i]) for i in chunks])
            ref=solve(s)
            q,bad=inspect(g,ref,s)
            assert not bad.any() and np.array_equal(q,g.plain.decode_batch(s)[:,0])
            for j,(label,a) in enumerate((("input",s),("output",ref))):
                changed=a.copy()
                changed[np.arange(N),position(25+j,a.shape[1])]^=1
                y=changed if j else solve(changed)
                z,invalid=inspect(g,y,s)
                assert invalid.all()
                if b==0:
                    assert np.array_equal(mw.decode_batch(s[:100]),ref[:100])
                rows[label]=measure(q!=t,z!=t,invalid,width=a.shape[1])
        elif name=="prior":
            def solve(ids):
                mw=g.matching(ids,edges=True)
                raw=np.concatenate([mw.decode_batch(s[i],bit_packed_predictions=True) for i in chunks])
                return unpack(g,raw,s)!=t
            clean=solve([])
            assert np.array_equal(clean,g.plain.decode_batch(s)[:,0]!=t)
            info["ids"]=dict(line=g.line()[:16],random=np.random.default_rng(
                [SEED,104]).permutation(g.e)[:16].tolist())
            for label,ids in info["ids"].items():
                rows[label]=measure(clean,solve(ids),np.zeros(N,bool),width=g.e)
        else:
            adj=adjacency(g).astype(np.int32)
            with np.load(MODELS/f"model{d}.npz") as f:
                model=dict(f)
            widths={"weight":8*(25+8*g.n),"activation":64*g.n}
            loc={k:position(i,v) for i,(k,v) in enumerate(widths.items(),1)}
            pred={k:[] for k in ("clean",*widths)}
            for i in np.array_split(np.arange(N),40+parts-1):
                x=s[i]
                features=np.stack((x,x@adj,np.ones_like(x)),axis=2)
                pred["clean"].append(predict(features,model))
                for k in widths:
                    pred[k].append(predict(features,model,**{k:loc[k][i]}))
            for k,w in widths.items():
                rows[k]=measure(np.concatenate(pred["clean"])!=t,np.concatenate(pred[k])!=t,
                                np.zeros(N,bool),width=w)
    return dict(seed=seed,rows=rows,**info)
