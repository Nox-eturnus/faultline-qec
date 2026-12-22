"""Samplers for the site-cost experiments: single flips, link formats, rate fields, trends,
bursts, stability runs and the basis-duality check."""
import numpy as np
import stim
from faultline.pipeline import Pipeline, Fault, inject
from faultline.syndrome import setup, counts, convert, decode, toggle, words, link, RATES
from faultline.boundaries import prepare, stress, stability, measurements

SWAPS={(5,1,500),(5,3,500),(5,3,5000),(7,1,500),(9,1,500),(13,1,1000)}


def permutation(basis,d,m,p):
    """Indices of native detectors in opposite-basis wire order. Map X left to Z top."""
    other = "Z" if basis=="X" else "X"
    lookup = {tuple(v):i for i,v in setup(basis,d,m,p).circuit.get_detector_coordinates().items()}
    coords = setup(other,d,m,p).circuit.get_detector_coordinates()
    perm = [lookup[(y,2*d-x,t) if basis=="X" else (2*d-y,x,t)]
            for x,y,t in (coords[i] for i in range(len(coords)))]
    assert sorted(perm)==list(range(len(coords)))
    return np.array(perm)


def conditional(n,w,p,rng):
    """Condition the Bernoulli field on at least one flip via first-success time."""
    prob=-np.expm1(w*np.log1p(-p))
    first=np.floor(np.log1p(-rng.random(n)*prob)/np.log1p(-p)).astype(int)
    assert np.all((first>=0)&(first<w))
    # Discard everything through the first success. The suffix is independent.
    count=rng.binomial(n*w,p)
    row,col=divmod(rng.choice(n*w,count,replace=False),w)
    keep=col>first[row]
    return np.r_[np.arange(n),row[keep]],np.r_[first,col[keep]],float(prob)


def dual(circuit):
    result=stim.Circuit()
    transform={"M":"MX","MX":"M","R":"RX","RX":"R","MR":"MRX","MRX":"MR",
               "X_ERROR":"Z_ERROR","Z_ERROR":"X_ERROR"}
    for op in circuit:
        if isinstance(op,stim.CircuitRepeatBlock):
            result.append(stim.CircuitRepeatBlock(op.repeat_count,dual(op.body_copy())))
        elif op.name=="CX":
            t=op.targets_copy()
            result.append("CX",[t[j^1] for j in range(len(t))])
        elif op.name in transform:
            result.append(transform[op.name],op.targets_copy(),op.gate_args_copy())
        elif op.name in {"QUBIT_COORDS","SHIFT_COORDS","TICK","H","DEPOLARIZE1","DEPOLARIZE2",
                         "DETECTOR","OBSERVABLE_INCLUDE"}:
            result.append(op)
        else:
            raise ValueError(op.name)
    return result


def dual_check(pipe,streams):
    other=Pipeline(dual(pipe.circuit),pipe.n_syn)
    # Compare physical mechanisms before decomposition. Equivalent decompositions
    # can split/reorder terms, so compare the final matching weights separately.
    a,b=[p.circuit.detector_error_model() for p in (pipe,other)]
    if not a.approx_equals(b,atol=1e-12):
        raise ValueError("dual circuit has different detector mechanisms")
    edges={(i,j):(r["weight"],r["fault_ids"]) for i,j,r in pipe.decoder.edges()}
    for i,j,r in other.decoder.edges():
        w,ids=edges.pop((i,j))
        if ids!=r["fault_ids"] or abs(w-r["weight"])>1e-12:
            raise ValueError("dual circuit has a different matching graph")
    if edges:
        raise ValueError("dual circuit is missing matching edges")
    raw=measurements(pipe,512,streams[0])
    ref=None
    for p in (pipe,other):
        det,obs=p.convert(raw)
        edited=raw.copy()
        inject(edited[:,:p.n_syn],Fault("S1"),np.random.default_rng(streams[1]))
        d1,o1=p.convert(edited)
        d2=det.copy()
        inject(d2,Fault("S2"),np.random.default_rng(streams[2]))
        packed=np.packbits(det,axis=1,bitorder="little")
        frame=words(packed,p.n_syn)
        choices=np.random.default_rng(streams[3]).integers(np.diff(frame[2])*p.n_syn.bit_length())
        wires=[np.unpackbits(link(packed,p.n_syn,frame,choices,rle)[0],axis=1,
                             count=p.n_syn,bitorder="little") for rle in (False,True)]
        seen=[obs,o1]
        for bits in (det,d1,d2,*wires):
            seen.extend([bits,p.decoder.decode_batch(bits)])
        if ref is not None and not all(np.array_equal(x,y) for x,y in zip(ref,seen)):
            raise ValueError("dual circuit disagrees on coupled records")
        ref=seen
    return {"dual":{"n":512,"mismatches":0}}


def sample_single(pipe,n,ss,full,swap):
    raw=pipe.circuit.compile_sampler(seed=int(ss[0].generate_state(1,dtype=np.uint64)[0])).sample(n,bit_packed=True)
    det,obs=convert(pipe,raw)
    clean=decode(pipe,det,obs)
    out={"clean":counts(clean,clean)}
    w=pipe.n_syn
    rows=np.arange(n)
    toggle(raw,rows,np.random.default_rng(ss[1]).integers(w,size=n))
    out["S1"]=counts(decode(pipe,*convert(pipe,raw)),clean)
    changed=det.copy()
    toggle(changed,rows,np.random.default_rng(ss[2]).integers(w,size=n))
    out["S2"]=counts(decode(pipe,changed,obs),clean)
    if not full:
        return out
    rng=np.random.default_rng(ss[5])
    u,v=rng.integers(w,size=n),rng.integers(w-1,size=n)
    v+=v>=u
    changed=det.copy()
    toggle(changed,rows,u)
    toggle(changed,rows,v)
    out["pair"]=counts(decode(pipe,changed,obs),clean)
    native=words(det,w)
    sizes=np.diff(native[2])*w.bit_length()
    if swap is not None:
        reordered=np.packbits(np.unpackbits(det,axis=1,bitorder="little")[:,swap],axis=1,bitorder="little")
    for j,label in enumerate(("sparse","rle"),3):
        choice=np.random.default_rng(ss[j]).integers(sizes)
        terminal=choice>=sizes-w.bit_length()
        for suffix,wire in [("",det)]+([("_swap",reordered)] if swap is not None else []):
            frame=native if not suffix else words(wire,w)
            changed,bad=link(wire,w,frame,choice,j==4)
            if suffix:
                changed=np.packbits(np.unpackbits(changed,axis=1,bitorder="little")[:,np.argsort(swap)],axis=1,bitorder="little")
            fail=decode(pipe,changed,obs)
            out[label+suffix]=counts(fail,clean,bits=int(sizes.sum()),malformed=int(bad.sum()),
                terminal=int(terminal.sum()),terminal_harm=int((terminal & fail & ~clean).sum()),
                terminal_repair=int((terminal & clean & ~fail).sum()))
    return out


def sample_rates(pipe,n,ss,validate):
    seed=int(ss[0].generate_state(1,dtype=np.uint64)[0])
    det,obs=pipe.circuit.compile_detector_sampler(seed=seed).sample(n,separate_observables=True,bit_packed=True)
    clean=prev=decode(pipe,det,obs)
    out={"clean":counts(clean,clean)}
    if not validate:
        return out
    w=pipe.n_syn
    for j,eps in enumerate(RATES,1):
        rng=np.random.default_rng(ss[j])
        k=rng.binomial(n*w,eps/1e6)
        rows,bits=divmod(rng.choice(n*w,k,replace=False),w)
        active,local,mult=np.unique(rows,return_inverse=True,return_counts=True)
        fail=clean.copy()
        if len(active):
            data=det[active]
            toggle(data,local,bits)
            fail[active]=decode(pipe,data,obs[active])
        extra={}
        for name,idx in (("one",active[mult==1]),("multi",active[mult>1])):
            extra[name+"_n"]=len(idx)
            extra[name+"_k"]=int(fail[idx].sum())
            extra[name+"_clean"]=int(clean[idx].sum())
        out[str(eps)]=counts(fail,clean,flips=int(k),up=int((fail & ~prev).sum()),
                             down=int((prev & ~fail).sum()),**extra)
        prev=fail
    return out


def trend(pipe,n,ss,low,high):
    raw=measurements(pipe,n,ss[0])
    site="S1" if high.startswith("raw") else "S2"
    lo=0 if low=="base" else float(low.split("_")[1])
    hi=float(high.split("_")[1])
    if site=="S1":
        bits=raw[:,:pipe.n_syn]
    else:
        bits,obs=pipe.convert(raw)
    def failed():
        return pipe.decode(*pipe.convert(raw),n) if site=="S1" else pipe.decode(bits,obs,n)
    if lo:
        inject(bits,Fault(site,"rate",lo),np.random.default_rng(ss[1]))
    before=failed()
    r,c,_=conditional(n,pipe.n_syn,(hi-lo)/(1-2*lo),np.random.default_rng(ss[2]))
    bits[r,c]^=True
    return {"low":counts(before,before),"high":counts(failed(),before)}


def simulate(cell,block,seed):
    mode,b,d,m,p,total,n,*history=cell
    ss=np.random.SeedSequence([seed,block]).spawn(24)
    if mode in ("stress","stability"):
        cfg=prepare(mode,b,d,m,p)
        if block*n<200000:
            return (stress if mode=="stress" else stability)(cfg,n,ss)
        pipe=cfg[0]
        raw=measurements(pipe,n,ss[0])
        clean=pipe.decode(*pipe.convert(raw),n)
        inject(raw[:,:pipe.n_syn],Fault("S1","burst",length=2),np.random.default_rng(ss[3]))
        return {"clean":counts(clean,clean),"S1_2":counts(pipe.decode(*pipe.convert(raw),n),clean)}
    pipe=setup(b,d,m,p)
    if mode=="dual":
        return dual_check(pipe,ss)
    if mode=="trend":
        return trend(pipe,n,ss,*history)
    if mode=="single":
        swap=None
        if (d,m,p) in SWAPS and block*n<100000:
            swap=permutation(b,d,m,p)
        return sample_single(pipe,n,ss,block*n<200000,swap)
    if mode not in ("baseline","validation"):
        raise ValueError(mode)
    return sample_rates(pipe,n,ss,mode=="validation")
