"""Union-find register planes (cluster parity, root pointers, growth counters, boundary flag) and
the matching input and output interfaces, each injected one bit at a time."""
from faultline.decoders.common import Surface, seed, stream, fates, count, N
import numpy as np


def inspect(g,y,s):
    row,edge=np.nonzero(y)
    a,b=g.ends[edge].T
    z=np.zeros((len(y),g.n+1),np.uint8)
    np.bitwise_xor.at(z,(row,a),1)
    np.bitwise_xor.at(z,(row,b),1)
    pred=np.bincount(row[g.logical[edge]>0],minlength=len(y))%2==1
    return pred,(z[:,:-1]!=s).any(axis=1)


def planes(n):
    yield "parity",1,0
    for i in range((n-1).bit_length()):
        yield f"root{i}",2,i
    for i in range(2):
        yield f"growth{i}",3,i
    yield "boundary",4,0


def simulate(d,ppm):
    g=Surface(d,ppm)
    s,t=g.sample(N,seed(1,d,ppm))
    def pos(i,width):
        return stream(1,d,ppm,i).integers(width,size=N,dtype=np.int32)
    uf,trap=g.uf(s)
    assert not trap.any()
    mw=g.matching(edges=True)
    match=mw.decode_batch(s)
    p,bad=inspect(g,match,s)
    assert not bad.any() and np.array_equal(p,g.plain.decode_batch(s)[:,0])
    q,bad=inspect(g,uf,s)
    assert not bad.any()
    rows={}
    for j,(name,field,bit) in enumerate(planes(g.n),1):
        width=g.e if field==3 else g.n
        y,tr=g.uf(s,field,bit,pos(j,width))
        a,invalid=inspect(g,y,s)
        rows[name]=dict(**fates(np.any(y!=uf,axis=1),invalid|(tr>0),a!=q,q!=t,a!=t),
                        traps=count(tr),width=width)
    for i,name in enumerate(("input","output")):
        y=match.copy() if i else s.copy()
        y[np.arange(N),pos(100+i,y.shape[1])]^=1
        if not i:
            y=mw.decode_batch(y)
        a,invalid=inspect(g,y,s)
        assert invalid.all()
        rows[name]=dict(**fates(np.any(y!=match,axis=1),invalid,a!=p,p!=t,a!=t),
                        width=g.e if i else g.n)
    return dict(vertices=g.n,edges=g.e,rows=rows,disagree=count(p!=q),
                uf_only_error=count((q!=t)&(p==t)),match_only_error=count((q==t)&(p!=t)))
