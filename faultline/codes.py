"""Matched two-round memories across code families (rotated surface, colour, toric and bivariate
bicycle), each with one sector and one logical observable, and the decoder each family uses."""
from functools import lru_cache
import stim
import numpy as np
import pymatching as pm
from scipy.sparse import csr_matrix

import chromobius
from faultline.decoders import interfaces as internals, kernels
from faultline.decoders.interfaces import reduce_rows, Surface, Bicycle
from faultline.protection import toric


def planar(kind,d):
    colour = kind=="colour"
    source=stim.Circuit.generated("color_code:memory_xyz" if colour else
        "surface_code:rotated_memory_z",distance=d,rounds=3 if colour else 1).flattened()
    n=(3*d*d+1)//4 if colour else d*d
    # Final check supports and the logical string, in the order of the final M.
    faces=[]
    colours=[]
    for op in source:
        if op.name=="M":
            assert len(op.targets_copy())==n
        if op.name not in ("DETECTOR","OBSERVABLE_INCLUDE"):
            continue
        support=[n+t.value for t in op.targets_copy() if -n<=t.value<0]
        if op.name=="OBSERVABLE_INCLUDE":
            logical=support
        elif support and len(op.targets_copy())==len(support)+1:
            faces.append(support)
            colours.append(int(op.gate_args_copy()[1])%3)
    # Earlier detectors also use short record offsets. Only terminal detectors
    # include data. Keep the last (n-1)/2 rows of the memory.
    m=(n-1)//2
    h=np.zeros((m,n),np.uint8)
    for row,ids in zip(h,faces[-m:]):
        row[ids]=1
    l=np.zeros(n,np.uint8)
    l[logical]=1
    assert l.sum()==d and len(reduce_rows(h)[1])==m
    if colour:
        assert not (h@h.T%2).any() and not (h@l%2).any()
        for column in h.T:
            c=np.array(colours[-m:])[column>0]
            assert len(c)==len(set(c))
    return h,l,colours[-m:]


def code(kind,d,p):
    if kind in ("surface","colour"):
        return planar(kind,d)
    if kind=="toric":
        h,hz=toric(d)
        l=np.zeros(2*d*d,np.uint8)
        l[:d]=1
        assert not (hz@l%2).any()
    else:
        g=Bicycle(d,p)
        h,hz=g.h,g.hz
        l=next(v for v in g.test if len(reduce_rows(np.vstack((h,v)))[1])>
               len(reduce_rows(h)[1]))
    assert len(reduce_rows(np.vstack((h,l)))[1])==len(reduce_rows(h)[1])+1
    return h,l,[0]*len(h)


class Memory:
    def __init__(self,kind,d,ppm):
        h,l,col=code(kind,d,ppm)
        m,n=h.shape
        self.kind,self.m,self.ppm=kind,m,ppm
        self.p=ppm/1e6
        self.obs=np.r_[l,l,np.zeros(m,np.uint8)]
        eye=np.eye(m,dtype=np.uint8)
        z=h*0
        self.matrix=np.block([[h,z,eye],[z,h,eye]])
        self.colours=col*2
        self.width=2*m
        # Sample independent data flips and one noisy round of ancilla readout.
        c=stim.Circuit()
        data=list(range(n))
        anc=list(range(n,n+m))
        pairs=[int(a) for i,row in enumerate(h) for j in np.flatnonzero(row)
               for a in (j,n+i)]
        for r in range(2):
            c.append("X_ERROR",data,self.p)
            c.append("CX",pairs)
            if not r:
                c.append("X_ERROR",anc,self.p)
            c.append("MR",anc)
            for i in range(m):
                terms=[stim.target_rec(i-m)]
                if r:
                    terms.append(stim.target_rec(i-2*m))
                c.append("DETECTOR",terms,[i,0,r,col[i]])
        c.append("M",data)
        c.append("OBSERVABLE_INCLUDE",[stim.target_rec(int(i)-n) for i in np.flatnonzero(l)],0)
        self.circuit=c
        self.convert=c.compile_m2d_converter()
        # Complete the dependent syndrome rows from an independent subset.
        basis,piv=reduce_rows(self.matrix.T)
        self.select=piv
        self.extra=np.setdiff1d(np.arange(2*m),piv)
        self.complete=basis[:,self.extra]
        if kind=="bicycle":
            self.g=Bicycle.__new__(Bicycle)
            g=self.g
            g.m,g.n=self.matrix.shape
            g.col=np.nonzero(self.matrix)[1].astype(np.int32)
            assert np.all(self.matrix.sum(1)==7)
            g.llr=round(4*np.log(1/self.p-1))
            assert 0<g.llr<32
        elif kind!="colour":
            plain=pm.Matching.from_detector_error_model(c.detector_error_model())
            self.g=Surface.__new__(Surface)
            g=self.g
            g.plain,g.edges=plain,plain.edges()
            g.n,g.e=2*m,len(g.edges)
            g.ends=np.array([(i,-1 if j is None else j) for i,j,_ in g.edges],np.int32)
            g.logical=np.array([0 in a["fault_ids"] for _,_,a in g.edges],np.uint8)
            row,j=np.where(g.ends>=0)
            g.h=csr_matrix((np.ones(len(row),np.uint8),(g.ends[row,j],row)),(g.n,g.e))
            self.edge=g.matching(edges=True)
        else:
            self.decoder=chromobius.compile_decoder_for_dem(c.detector_error_model())

    def sample(self,n,seed):
        raw=self.circuit.compile_sampler(seed=seed).sample(n)
        s,t=self.convert.convert(measurements=raw,separate_observables=True)
        assert np.array_equal(raw[:,:self.m],s[:,:self.m])
        assert np.array_equal(raw[:,self.m:self.width]^raw[:,:self.m],s[:,self.m:])
        return raw,s.astype(np.uint8),t[:,0]

    def project(self,s):
        if not self.extra.size:
            return s,np.zeros(len(s),bool)
        y=s.copy()
        y[:,self.extra]=s[:,self.select]@self.complete%2
        return y,(y!=s).any(1)

    def bp(self,s,field=0,loc=None):
        internals.LIB=kernels.library("bicycle_bp")
        return self.g.decode(s,field,loc)

    def uf(self,s,*args):
        internals.LIB=kernels.library("decoders")
        return self.g.uf(s,*args)

    def colour(self,s,decoder=None):
        packed=np.packbits(s,axis=1,bitorder="little")
        return (decoder or self.decoder).predict_obs_flips_from_dets_bit_packed(packed)[:,0]

    def prior(self,i):
        if self.kind!="colour":
            return self.g.matching([i],edges=True)
        # A disabled prior uses a nearly uninformative event probability.
        dem=stim.DetectorErrorModel()
        j=0
        for term in self.circuit.detector_error_model().flattened():
            if term.type=="error":
                if j==i:
                    dem.append("error",0.499999,term.targets_copy())
                else:
                    dem.append(term)
                j+=1
            else:
                dem.append(term)
        assert i<j
        return chromobius.compile_decoder_for_dem(dem)


@lru_cache(maxsize=4)
def memory(kind,d,ppm):
    return Memory(kind,d,ppm)
