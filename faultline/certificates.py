"""Small exact odd-cut dual certificates for matching on the terminal metric, with a free boundary.
A certificate proves a decoder output is a minimum-weight correction without trusting the decoder."""
from itertools import combinations
import numpy as np
import pymatching
from scipy.optimize import linprog
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from faultline.decoders.interfaces import Surface
from faultline.decoders.union_find import inspect
from faultline.io import results, save


def distances(g,w,terminals):
    a,b=g.ends.T.copy()
    b[b<0]=g.n
    graph=csr_matrix((w,(a,b)),shape=(g.n+1,g.n+1))
    # The graph has at most one boundary edge from any detector.
    assert graph.nnz==g.e
    return dijkstra(graph,directed=False,indices=terminals)[:,[*terminals,g.n]]


def generate(dist):
    n=len(dist)
    sets=[x for i in range(1,n+1,2) for x in combinations(range(n),i)]
    pairs=list(combinations(range(n+1),2))
    crossing=[[int((i in x)!=(j in x)) for x in sets] for i,j in pairs]
    lp=linprog(-np.ones(len(sets)),A_ub=crossing,b_ub=[dist[i,j] for i,j in pairs])
    assert lp.success
    # Witness values in half units. The checker never uses floating tolerances.
    return [(list(x),round(2*y)) for x,y in zip(sets,lp.x) if y>1e-7]


def verify(g,w,s,y,proof):
    if inspect(g,y[None,:],s[None,:])[1][0]:
        return False
    t=np.flatnonzero(s)
    dist=distances(g,w,t)
    for cut,weight in proof:
        if (len(set(cut))!=len(cut) or len(cut)%2!=1 or not set(cut)<=set(range(len(t)))
                or not isinstance(weight,int) or weight<0):
            return False
    for i,j in combinations(range(len(t)+1),2):
        if sum(v for cut,v in proof if (i in cut)!=(j in cut))>2*dist[i,j]:
            return False
    return sum(v for _,v in proof)==2*int(w@y)


def examples():
    for d in (3,5):
        g=Surface(d,5000)
        w=np.array([round(x["weight"]*1024) for _,_,x in g.edges],np.int64)
        assert w.min()>0
        mw=pymatching.Matching()
        for i,(a,b,_) in enumerate(g.edges):
            if b is None:
                mw.add_boundary_edge(a,weight=int(w[i]),fault_ids={i})
            else:
                mw.add_edge(a,b,weight=int(w[i]),fault_ids={i})
        for size in (1,3,5,7):
            s=np.zeros(g.n,np.uint8)
            s[:size]=1
            t=np.flatnonzero(s)
            y=mw.decode(s)
            proof=generate(distances(g,w,t))
            assert verify(g,w,s,y,proof)
            assert not verify(g,w,s,y,proof+[([0],1)])
            # Toggle a valid logical path. A tied optimum is allowed.
            alt=y.copy()
            alt[g.line()]^=1
            assert not inspect(g,alt[None,:],s[None,:])[1][0]
            tie=int(w@y)==int(w@alt)
            assert verify(g,w,s,alt,proof)==tie
            yield dict(d=d,terminals=t.tolist(),edges=np.flatnonzero(y).tolist(),
                       optimum=int(w@y),alternative=int(w@alt),tie=tie,dual=proof)


if __name__=="__main__":
    assert __debug__
    rows=list(examples())
    root=results("protection")
    root.mkdir(parents=True,exist_ok=True)
    save(root/"certificates.json",rows)
    print(len(rows),"proofs,",sum(not r["tie"] for r in rows),"suboptimal alternatives")
