"""Train the three small graph decoders on a GPU with CuPy and store int8 models. The published
models ship in faultline/decoders/models; retraining is only needed to reproduce them."""
from pathlib import Path
import json
import numpy as np
from faultline.decoders.common import Surface, MODELS, stream, seed
from faultline.io import digest
from faultline.decoders.neural import adjacency


def train(d,cp):
    g=Surface(d,5000)
    adj=cp.asarray(adjacency(g))
    rng=stream(3,d,0)
    w=cp.asarray(rng.normal(0,.28,(3,8)).astype("f"))
    w[2]=-cp.abs(w[2])
    v=cp.zeros((g.n*8,1),"f")
    bias=cp.zeros(1,"f")
    theta=[w,v,bias]
    m=[cp.zeros_like(a) for a in theta]
    z=[a.copy() for a in m]
    # Unweighted logistic loss, Adam, 512 batches of 512 fresh records.
    for block in range(32):
        s,t=g.sample(8192,seed(3,d,1,block))
        for batch in range(16):
            step=block*16+batch+1
            idx=slice(batch*512,batch*512+512)
            x=cp.asarray(s[idx],dtype="f")
            label=cp.asarray(t[idx,None],dtype="f")
            features=cp.stack((x,x@adj,cp.ones_like(x)),axis=2).reshape(-1,3)
            h=cp.maximum(features@w,0).reshape(512,-1)
            err=(1/(1+cp.exp(-(h@v+bias)))-label)/512
            delta=((err@v.T)*(h>0)).reshape(-1,8)
            for i,grad in enumerate((features.T@delta,h.T@err,err.sum())):
                m[i]=.9*m[i]+.1*grad
                z[i]=.999*z[i]+.001*grad**2
                theta[i]-=.01*(m[i]/(1-.9**step))/(cp.sqrt(z[i]/(1-.999**step))+1e-8)
        if block%8==7:
            cp.cuda.Stream.null.synchronize()
            print(d,step,flush=True)
    params={}
    for name,arr in zip(("w","v","b"),theta):
        a=arr.get()
        assert np.isfinite(a).all()
        scale=np.max(abs(a))/127
        assert scale>0
        params[name]=np.rint(a/scale).astype(np.int8)
        params[name+"_scale"]=scale
    path=MODELS/f"model{d}.npz"
    with path.open("xb") as f:
        np.savez(f,**params)
    return digest(path)


if __name__=="__main__":
    import cupy as cp
    models={}
    for d in (3,5,7):
        file=MODELS/f"model{d}.npz"
        models[d]=digest(file) if file.exists() else train(d,cp)
    print(json.dumps(dict(models=models,gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                          cupy=cp.__version__,shots_per_model=262144),indent=2))
