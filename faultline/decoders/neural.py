"""Quantized graph-convolution decoders (int8 weights) with a scalar logical readout."""
from faultline.decoders.common import MODELS, Surface, stream, seed, count, N, fates
import numpy as np


def adjacency(g):
    adj=np.zeros((g.n,g.n),np.float32)
    a,b=g.ends[g.ends[:,1]>=0].T
    adj[a,b]=adj[b,a]=1
    return adj


def flip(a,positions):
    ix=np.arange(len(a)),positions//8
    a.view(np.uint8)[ix]^=(1<<(positions%8)).astype(np.uint8)


def predict(features,model,weight=None,activation=None):
    batch,n,_=features.shape
    flat=np.concatenate([model[k].ravel() for k in ("w","v","b")])
    weights=np.tile(flat,(batch,1))
    if weight is not None:
        flip(weights,weight)
    w=weights[:,:24].reshape(batch,3,8).astype(np.int32)
    # ReLU with a fixed 1/32 step, int8 storage and int32 MACs.
    raw=(features@w).reshape(batch,-1)
    h=np.rint(raw*(32*float(model["w_scale"]))).clip(0,127).astype(np.int8)
    if activation is not None:
        flip(h,activation)
    logits=(h.astype(np.int32)*weights[:,24:-1]).sum(axis=1)*(float(model["v_scale"])/32)
    return (logits+weights[:,-1]*float(model["b_scale"]))>0


def simulate(d,ppm):
    g=Surface(d,ppm)
    s,t=g.sample(N,seed(4,d))
    adj=adjacency(g).astype(np.int32)
    with np.load(MODELS/f"model{d}.npz") as z:
        model=dict(z)
    width={"weight":8*(25+g.n*8),"activation":8*g.n*8}
    pos={k:stream(4,d,j).integers(v,size=N) for j,(k,v) in enumerate(width.items())}
    predictions={k:[] for k in ["ref",*width]}
    for start in range(0,N,250):
        idx=slice(start,start+250)
        x=s[idx]
        feat=np.stack((x,x@adj,np.ones_like(x)),axis=2)
        predictions["ref"].append(predict(feat,model))
        for k in width:
            predictions[k].append(predict(feat,model,**{k:pos[k][idx]}))
    ref=np.concatenate(predictions["ref"])
    rows={}
    for k in width:
        y=np.concatenate(predictions[k])
        rows[k]=dict(**fates(y!=ref,np.zeros(N,bool),y!=ref,ref!=t,y!=t),width=width[k])
    return dict(rows=rows,matching=count(g.plain.decode_batch(s)[:,0]!=t),constant_zero=count(t),
                predicted_one=count(ref))
