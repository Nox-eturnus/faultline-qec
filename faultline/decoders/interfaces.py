"""Bit-level decoder interfaces with fixed register layouts, backed by the C++ kernels."""
import ctypes as ct
from pathlib import Path
import numpy as np
import pymatching as pm
import networkx as nx
from scipy.sparse import csr_matrix

from faultline.pipeline import memory
from faultline.decoders import kernels

LIB = kernels.library("decoders")


def kernel(name, *args):
    fn = getattr(ct.CDLL(str(LIB)), name)
    fn.restype = None
    for a in args:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous and a.dtype in (np.uint8, np.int32)
    fn(*(ct.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else int(a) for a in args))


class Surface:
    def __init__(self, d, ppm, basis="Z"):
        self.circuit = memory(basis, d, ppm / 1e6)
        self.plain = pm.Matching.from_detector_error_model(
            self.circuit.detector_error_model(decompose_errors=True))
        self.edges = self.plain.edges()
        self.n, self.e = self.circuit.num_detectors, len(self.edges)
        self.ends = np.array([(i, -1 if j is None else j) for i,j,_ in self.edges], np.int32)
        self.logical = np.array([0 in x["fault_ids"] for _,_,x in self.edges], np.uint8)
        r,c = np.where(self.ends >= 0)
        self.h = csr_matrix((np.ones(len(r),np.uint8), (self.ends[r,c],r)), (self.n,self.e))

    def sample(self, count, seed):
        s,t = self.circuit.compile_detector_sampler(seed=seed).sample(count, separate_observables=True)
        return s.astype(np.uint8), t[:,0].astype(np.uint8)

    def matching(self, stuck=(), edges=False):
        g = pm.Matching()
        for i,(a,b,x) in enumerate(self.edges):
            kw = dict(fault_ids={i} if edges else x["fault_ids"],
                      weight=0.0 if i in stuck else x["weight"])
            if b is None:
                g.add_boundary_edge(a, **kw)
            else:
                g.add_edge(a,b, **kw)
        return g

    def line(self):
        graph = nx.Graph()
        for i,(a,b,_) in enumerate(self.edges):
            graph.add_edge(a, -1-int(self.logical[i]) if b is None else b, edge=i)
        path = nx.shortest_path(graph,-2,-1)
        return [graph[u][v]["edge"] for u,v in zip(path,path[1:])]

    def uf(self, s, field=0, bit=0, loc=None):
        if loc is None:
            loc = np.zeros(len(s), np.int32)
        size = self.e if field == 3 else self.n
        assert 0 <= field <= 4 and 0 <= bit < (2 if field==3 else (self.n-1).bit_length())
        assert s.shape[1] == self.n and s.dtype == np.uint8
        assert loc.dtype == np.int32 and loc.shape == (len(s),) and loc.min()>=0 and loc.max()<size
        y, trap = np.zeros((len(s), self.e), np.uint8), np.zeros(len(s), np.uint8)
        kernel("uf", self.n, self.e, len(s), self.ends, s, field, bit, loc, y, trap)
        return y, trap


def reduce_rows(h):
    a = h.copy()
    pivots = []
    for j in range(a.shape[1]):
        r = len(pivots)
        active = np.flatnonzero(a[r:,j])
        if len(active):
            k = r + active[0]
            a[[r,k]] = a[[k,r]]
            a[np.arange(len(a)) != r] ^= (a[:,j,None]*a[r])[np.arange(len(a)) != r]
            pivots.append(j)
    return a[:len(pivots)], pivots


class Bicycle:
    def __init__(self, n, ppm):
        assert n in (72,144)
        self.n, self.m = n, n//2
        x = np.kron(np.roll(np.eye(n//12),1,axis=1),np.eye(6)).astype(np.uint8)
        y = np.kron(np.eye(n//12), np.roll(np.eye(6),1,axis=1)).astype(np.uint8)
        a,b = x@x@x ^ y ^ y@y, y@y@y ^ x ^ x@x
        self.h = np.hstack((a,b))
        self.hz = np.hstack((b.T,a.T))
        assert not ((self.h @ self.hz.T)&1).any()
        # A basis of ker(Hz) tests membership in row(Hz), including syndrome.
        z,pivots = reduce_rows(self.hz)
        free = np.setdiff1d(np.arange(n),pivots)
        assert len(free) - len(reduce_rows(self.h)[1]) == 12
        self.test = np.eye(n,dtype=np.uint8)[free]
        self.test[:,pivots] = z[:,free].T
        assert not ((self.hz @ self.test.T)&1).any()
        self.col = np.nonzero(self.h)[1].astype(np.int32)
        assert len(self.col) == 6*self.m
        self.llr = int(np.rint(4*np.log(1e6/ppm-1)))
        assert 0 < self.llr < 32

    def decode(self,s,field=0,loc=None,masks=None):
        if loc is None:
            loc = np.zeros(len(s), np.int32)
        if masks is None:
            masks = np.zeros(1,np.uint8)
        assert s.shape[1] == self.m and s.dtype == np.uint8
        assert field in range(6) and loc.shape == (len(s),) and loc.dtype == np.int32
        assert 0 <= loc.min() and loc.max() < {1:6*len(self.col),2:6*self.n,3:self.n,
                                               5:6*len(self.col)}.get(field,1)
        if field==4:
            assert masks.shape==(len(s),12,len(self.col)) and masks.dtype==np.uint8 and masks.max()<64
        y = np.empty((len(s),self.n), np.uint8)
        fallback = np.empty(len(s), np.uint8)
        kernel("minsum",self.n,self.m,len(s),self.llr,self.col,s,field,loc,masks,y,fallback)
        return y, fallback
