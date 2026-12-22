"""Validate the union-find kernel against an independent reference with explicit vertex sets and
recursive tree elimination, and check the BP kernel's structural identities."""
import json
from pathlib import Path
from hashlib import sha256
import networkx as nx
import numpy as np
from faultline.decoders.interfaces import Surface, Bicycle, LIB


def reference(s, edges):
    groups = {i:{i} for i in range(len(s))}
    owner = list(groups)
    terminal = {}
    half = [0]*len(edges)
    tree = [[] for _ in s]
    while True:
        live = set()
        for k,v in groups.items():
            if k not in terminal and sum(s[i] for i in v)%2:
                live.update(v)
        if not live:
            break
        for j,(a,b) in enumerate(edges):
            if half[j] >= 2:
                continue
            half[j] += (a in live)+(b in live)
            if half[j] < 2:
                continue
            if b<0:
                terminal.setdefault(owner[a],j)
            elif owner[a]!=owner[b]:
                tree[a].append((b,j))
                tree[b].append((a,j))
                u,w = sorted([owner[a],owner[b]])
                if w in terminal:
                    terminal.setdefault(u,terminal.pop(w))
                for v in groups[w]:
                    owner[v]=u
                groups[u].update(groups.pop(w))
    take = set()
    def visit(a, parent):
        parity = s[a]
        for b,j in tree[a]:
            if b != parent and visit(b,a):
                take.add(j)
                parity ^= 1
        return parity
    for k in groups:
        if k in terminal:
            j = terminal[k]
            if visit(edges[j][0],-1):
                take.add(j)
        else:
            assert not visit(k,-1)
    return take


def validate():
    checks = []
    seen = set()
    for d in (3,5,7,9,11):
        for ppm in (1000,2000,5000):
            g = Surface(d,ppm)
            edges = [tuple(e) for e in g.ends.tolist()]
            key = sha256(g.ends.tobytes()).hexdigest()
            s,t = g.sample(1024,0xC10000+ppm+d)
            exhaustive = []
            if d==3 and key not in seen:
                graph = nx.Graph((a,b) for a,b in edges if b>=0)
                components = list(nx.connected_components(graph))
                assert sum(map(len,components))==g.n
                for v in components:
                    z = np.zeros((2**len(v),g.n),np.uint8)
                    z[:,sorted(v)] = (np.arange(len(z))[:,None]>>np.arange(len(v)))&1
                    exhaustive.append(len(z))
                    s=np.vstack([s,z])
                assert np.prod(exhaustive)==2**24
            seen.add(key)
            y,tr = g.uf(s)
            assert not tr.any() and np.array_equal((g.h@y.T).T%2,s)
            mismatch = sum(reference(row,edges)!=set(np.flatnonzero(out)) for row,out in zip(s.tolist(),y))
            assert mismatch==0
            assert np.array_equal(y,np.vstack([g.uf(b)[0] for b in np.array_split(s,7)]))
            assert np.array_equal(g.plain.decode_batch(s[:1024])[:,0],
                                  (g.matching(edges=True).decode_batch(s[:1024])@g.logical)%2)
            checks.append(dict(d=d,ppm=ppm,graph=key,components=exhaustive,
                               sampled=1024,mismatch=mismatch))
            print(d,ppm,exhaustive,flush=True)
    bp=[]
    for n in (72,144):
        g = Bicycle(n,50000)
        x = (np.random.default_rng(0xC20000+n).random((2048,n))<.05).astype(np.uint8)
        s = (x@g.h.T)%2
        y,used=g.decode(s)
        assert used.any() and np.array_equal(y@g.h.T%2,s)
        assert np.array_equal(y,g.decode(s,4,masks=np.zeros((len(x),12,len(g.col)),np.uint8))[0])
        assert np.array_equal(y,np.vstack([g.decode(b)[0] for b in np.array_split(s,7)]))
        assert np.array_equal(g.decode(g.h.T.copy())[0],np.eye(n,dtype=np.uint8))
        bp.append(dict(n=n,shots=len(x),osd=int(used.sum())))
    return dict(kernel=sha256(LIB.read_bytes()).hexdigest(),uf=checks,bp=bp)


if __name__=="__main__":
    data=validate()
    print(json.dumps(data,indent=2))
