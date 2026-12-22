"""Six-bit fixed-point min-sum BP with OSD-0 on bivariate bicycle codes: message banks, priors,
final decisions and paired tests of transient message noise."""
from faultline.decoders.common import Bicycle, seed, stream, fates, count, N
import numpy as np


def rate_masks(g,ppm,n,gen):
    words=12*len(g.col)
    size=n*words*6
    k=gen.binomial(size,ppm/1e6)
    bits=gen.choice(size,k,replace=False)
    mask=np.zeros(n*words,np.uint8)
    np.bitwise_xor.at(mask,bits//6,(1<<(bits%6)).astype(np.uint8))
    return mask.reshape(n,12,-1),k


def simulate(n,ppm):
    g=Bicycle(n,ppm)
    x=(stream(2,n,ppm,0).random((N,n))<ppm/1e6).astype(np.uint8)
    s=x@g.h.T%2
    ref,used=g.decode(s)
    assert np.array_equal(ref@g.h.T%2,s)
    def error(a):
        return ((a@g.test.T)%2).any(axis=1)
    clean=error(ref^x)
    rows={}
    for name,field,width in (("v2c",1,6*len(g.col)),("c2v",5,6*len(g.col)),
                             ("prior",2,6*n),("decision",3,n)):
        loc=stream(2,n,ppm,field).integers(width,size=N,dtype=np.int32)
        y,osd=g.decode(s,field,loc)
        invalid=(y@g.h.T%2!=s).any(axis=1)
        assert invalid.all() if field==3 else not invalid.any()
        rows[name]=dict(**fates(np.any(y!=ref,axis=1),invalid,error(y^ref),clean,error(y^x)),
                        osd=count(osd),width=width)
    for rate in (10,100,1000):
        gen=stream(2,n,ppm,rate)
        y=np.empty_like(ref)
        osd=np.empty_like(used)
        flips=0
        for start in range(0,N,500):
            idx=slice(start,start+500)
            masks,k=rate_masks(g,rate,500,gen)
            flips+=k
            y[idx],osd[idx]=g.decode(s[idx],4,masks=masks)
        invalid=(y@g.h.T%2!=s).any(axis=1)
        assert not invalid.any()
        rows[f"rate{rate}"]=dict(**fates(np.any(y!=ref,axis=1),invalid,error(y^ref),clean,error(y^x)),
                                 osd=count(osd),sampled_flips_including_unused=int(flips),
                                 avoided_osd=count((used==1)&(osd==0)),
                                 added_osd=count((used==0)&(osd==1)))
    return dict(rows=rows,clean_osd=count(used))
