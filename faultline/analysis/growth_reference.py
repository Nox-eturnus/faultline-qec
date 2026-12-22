"""Independent check of union-find cluster growth on the distance-5 surface memory: explicit
set-based growth and tree elimination reproduce every flagged growth-register fault."""
import json
import numpy as np
from faultline.decoders.validation import reference
from faultline.decoders.common import fates
from faultline.experiments.cross_code import memory,streams,file,N,ROOT,save,validate
from faultline.decoders.union_find import inspect


def grow(s,edges,at):
    # Explicit components. Give the selected edge an initial half step.
    roots=[{i} for i in range(len(s))]
    anchor={}
    forest=[[] for _ in s]
    length=[0]*len(edges)
    length[at]=1
    while True:
        live={i for i,c in enumerate(roots) if min(c) not in anchor
              and sum(s[j] for j in c)%2}
        if not live:
            break
        for e,(a,b) in enumerate(edges):
            if length[e]>=2:
                continue
            length[e]+=int(a in live)+int(b in live)
            if length[e]<2:
                continue
            if b<0:
                anchor.setdefault(min(roots[a]),e)
            elif roots[a]!=roots[b]:
                forest[a].append((b,e))
                forest[b].append((a,e))
                u,v=sorted((min(roots[a]),min(roots[b])))
                if v in anchor:
                    anchor.setdefault(u,anchor.pop(v))
                joined=roots[a]|roots[b]
                for j in joined:
                    roots[j]=joined
    used=set()
    def walk(a,parent):
        odd=s[a]
        for b,e in forest[a]:
            if b!=parent and walk(b,a):
                odd^=1
                used.add(e)
        return odd
    for i,c in enumerate(roots):
        if min(c)==i:
            if i in anchor:
                e=anchor[i]
                if walk(edges[e][0],-1):
                    used.add(e)
            else:
                assert not walk(i,-1)
    return used


def main():
    h=validate()
    a=memory("surface",5,20000)
    edges=a.g.ends.tolist()
    harm=repair=tested=0
    for b in range(76):
        key=("surface",5,20000,b)
        seed,seq=streams(key)
        _,s,t=a.sample(N,seed)
        # Stream 10 is parity, then 5 parent bits, then growth bit zero.
        loc=np.random.default_rng(seq[16]).integers(a.g.e,size=N,dtype=np.int32)
        ref,tr=a.uf(s)
        y,tr2=a.uf(s,3,0,loc)
        q,invalid=inspect(a.g,ref,s)
        z,bad=inspect(a.g,y,s)
        assert not (tr.any() or tr2.any() or invalid.any() or bad.any())
        r=fates((y!=ref).any(1),bad,z!=q,q!=t,z!=t)
        row=json.loads(file(key).read_bytes())["rows"]["UF/growth0"]
        assert all(v==row[k] for k,v in r.items())
        harm+=r["harm"]
        repair+=r["repair"]
        for i in np.union1d(np.flatnonzero(z!=q),np.arange(16)):
            v=s[i].tolist()
            assert reference(v,edges)==set(np.flatnonzero(ref[i]))
            assert grow(v,edges,int(loc[i]))==set(np.flatnonzero(y[i]))
            tested+=1
    result=dict(config=h,n=76*N,harm=harm,repair=repair,reference_pairs=tested)
    print(result)
    save(ROOT/"growth_reference.json",result)


if __name__=="__main__":
    main()
