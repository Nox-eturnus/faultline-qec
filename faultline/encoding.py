"""Lossless linear re-encoding of a detector record from a spanning tree of raw-reading responses."""
import numpy as np

from faultline.signatures import rank_and_completion


class DetectorCodec:
    """Encode and decode rows of binary detector vectors. No noise model is assumed."""

    def __init__(self,columns,n):
        self.n=n
        self.selected,self.extra=rank_and_completion(columns,n)
        self.raw_count=len(self.selected)
        self.columns=[columns[i] for i in self.selected]+[[i] for i in self.extra]
        # All columns are edges of a spanning tree augmented by node n (ground).
        adj=[[] for _ in range(n+1)]
        for j,edge in enumerate(self.columns):
            a,b=(edge if len(edge)==2 else (edge[0],n))
            adj[a].append((b,j))
            adj[b].append((a,j))
        seen={n}
        order=[n]
        self.path=[]
        for u in order:
            for v,j in adj[u]:
                if v in seen:
                    continue
                self.path.append((v,u,j))
                seen.add(v)
                order.append(v)
        assert len(self.path)==n

    def check(self,x):
        if x.ndim!=2 or x.shape[1]!=self.n or x.dtype not in (np.bool_,np.uint8) or (x>1).any():
            raise ValueError("Expected one binary vector of the scheduled width per row")

    def encode(self,detectors):
        self.check(detectors)
        residual=detectors.copy()
        wire=np.empty_like(detectors)
        for child,parent,j in reversed(self.path):
            wire[:,j]=residual[:,child]
            if parent!=self.n:
                residual[:,parent]^=wire[:,j]
        return wire

    def decode(self,wire):
        self.check(wire)
        out=np.zeros_like(wire)
        for j,edge in enumerate(self.columns):
            for k in edge:
                out[:,k]^=wire[:,j]
        return out


def exercise():
    from types import SimpleNamespace
    from faultline.experiments.boundary_geometry import ROOT,HW,SIM,willow_inputs,syn,save
    from faultline.detector_models import raw_supports
    import json
    designs=json.loads((ROOT/"construction.json").read_bytes())["designs"]
    checks=[]
    for i in range(len(HW)+len(designs)):
        if i<len(HW):
            c,_,_,_,packed,_=willow_inputs(i)
            x=np.unpackbits(packed,axis=1,bitorder="little")
            key=f"willow-{i}"
        else:
            key=list(designs)[i-len(HW)]
            b,d,m=key.split("-")
            c=syn.setup(b,int(d),int(m),4000).circuit
            x=np.eye(c.num_detectors,dtype=np.uint8)
        n=c.num_detectors
        cols=raw_supports(SimpleNamespace(circuit=c,n_syn=n))
        codec=DetectorCodec(cols,n)
        if key in designs:
            assert designs[key]==dict(raw_indices=codec.selected,extra_units=codec.extra)
        y=codec.encode(x)
        assert np.array_equal(codec.decode(y),x)
        units=np.eye(n,dtype=np.uint8)
        decoded=codec.decode(units)
        assert np.array_equal(codec.encode(decoded),units)
        allowed={tuple(q) for q in cols}
        hits=[tuple(np.flatnonzero(q)) in allowed for q in decoded]
        assert hits==[True]*codec.raw_count+[False]*len(codec.extra)
        checks.append(dict(key=key,width=n,records=len(x),compatible=sum(hits),outside=n-sum(hits)))
    save(ROOT/"codec.json",checks)
    print(len(checks),"layouts verified")


if __name__=="__main__":
    exercise()
