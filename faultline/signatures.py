"""Exact signature and rank checks: which single flips of a stored detector record look like a
raw-reading fault, for direct storage and for the best lossless re-encoding."""
from itertools import product,permutations
from types import SimpleNamespace
import csv
import numpy as np
import stim
from faultline.experiments.boundary_geometry import ROOT,HW,SIM,willow_inputs,save,syn
from faultline.detector_models import raw_supports
from faultline.analysis.boundary_geometry import table


def rank_and_completion(cols,n):
    # Incidence of one- and two-target columns with ground (omitted row n).
    parent=list(range(n+1))
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    selected=[]
    for j,c in enumerate(cols):
        assert 1<=len(c)<=2
        u,v=find(c[0]),find(c[1] if len(c)==2 else n)
        if u!=v:
            selected.append(j)
            parent[u]=v
    ground=find(n)
    missing=[i for i in range(n) if find(i)==i and i!=ground]
    assert len(selected)+len(missing)==n
    return selected,missing


def binary_rank(cols):
    pivots={}
    for col in cols:
        v=sum(1<<int(i) for i in col)
        while v:
            k=v.bit_length()-1
            if k not in pivots:
                pivots[k]=v
                break
            v^=pivots[k]
    return len(pivots)


def dictionary(c):
    signatures=set()
    for op in c.detector_error_model(decompose_errors=False).flattened():
        if op.type!="error" or op.args_copy()[0]<=0:
            continue
        d=[]
        logical=0
        for t in op.targets_copy():
            if t.is_relative_detector_id():
                d.append(t.val)
            elif t.is_logical_observable_id():
                logical^=1<<t.val
            else:
                raise ValueError(t)
        signatures.add((tuple(sorted(d)),logical))
    return signatures


def check_map(c,label,b,d,t,physical):
    n=t*(d*d-1)
    assert c.num_detectors==n and c.num_measurements==n+d*d
    cols=raw_supports(SimpleNamespace(circuit=c,n_syn=n))
    chosen,rest=rank_and_completion(cols,n)
    assert len(rest)==(d*d-1)//2
    singleton={col[0] for col in cols if len(col)==1}
    assert len(singleton)==d*d-1 and singleton.isdisjoint(rest)
    if n<=2400:
        assert binary_rank(cols)==len(chosen)
        assert binary_rank([cols[k] for k in chosen]+[[j] for j in rest])==n
        # Evaluate the affine response including the logical label for every raw bit.
        conv=c.compile_m2d_converter()
        a=np.zeros((n+1,n+d*d),dtype=bool)
        a[np.arange(n),np.arange(n)]=True
        diff=conv.convert(measurements=a,append_observables=True)
        diff=diff[:-1]^diff[-1]
        assert not diff[:,n].any()
        assert all(np.flatnonzero(x).tolist()==y for x,y in zip(diff,cols))
    row=dict(layout=label,basis=b,d=d,rounds=t,n=n,raw_rank=len(chosen),minimum_outside=len(rest),
             direct_inside=len(singleton),direct_outside=n-len(singleton),
             minimum_fraction=len(rest)/n,physical_S1="",physical_S2="",detector_only_S2="")
    if physical:
        dem=dictionary(c)
        row.update(physical_S1=sum((tuple(x),0) in dem for x in cols),
                   physical_S2=sum(((x,),0) in dem for x in range(n)),
                   detector_only_S2=len({x[0] for x,l in dem if len(x)==1}))
        assert row["physical_S1"]==n
    return row,dict(raw_indices=chosen,extra_units=rest)


def link_witness():
    # Two legal single-event frames, same length. Toggle bit zero of the first word.
    x=np.zeros((2,3),np.uint8)
    x[:,0]=[1,4]
    frame=syn.words(x,24)
    result={}
    for rle in (False,True):
        y,bad=syn.link(x,24,frame,np.zeros(2,dtype=int),rle)
        delta=np.unpackbits(x^y,axis=1,bitorder="little")
        supports=[np.flatnonzero(q).tolist() for q in delta]
        assert supports==[[0,1],[2,3]]
        result["rle" if rle else "sparse"]=dict(deltas=supports,flag=bad.tolist())
        empty=np.zeros_like(x)
        y,flags=syn.link(empty,24,syn.words(empty,24),np.array([3,4]),rle)
        supports=[np.flatnonzero(q).tolist() for q in np.unpackbits(y,axis=1,bitorder="little")]
        assert supports==[[16],[8]] and flags.all()
        result["rle" if rle else "sparse"].update(terminal=supports)
    return result


def cube():
    # Directed one-bit edges for n=3 with allowed effects e0 and e1.
    best=24
    count=0
    for f in permutations(range(8)):
        cost=sum((f[x]^f[x^j]) not in (1,2) for x in range(8) for j in (1,2,4))
        best=min(best,cost)
        count+=1
    assert best==8 and count==40320
    return dict(permutations=count,best=best,edges=24)


def relations():
    from faultline.protection import coverage
    result=list(coverage())
    assert sum(v["bits"] for v in result)==3756
    assert all(v["detected"]==v["bits"] and "+" in v["undetected"] for v in result)
    return len(result)


def main():
    rows=[]
    designs={}
    for b,d,m in product("XZ",range(3,22,2),(1,3)):
        t=d*m
        c=stim.Circuit.generated("surface_code:rotated_memory_"+b.lower(),distance=d,rounds=t)
        rows.append(check_map(c,"simulated_grid",b,d,t,False)[0])
    for b,d,m,p in SIM:
        if p==4000:
            c=syn.setup(b,d,m,p).circuit
            row,design=check_map(c,"simulated_new",b,d,d*m,True)
            designs[f"{b}-{d}-{m}"]=design
            rows.append(row)
    for i,(label,b,t) in enumerate(HW):
        c=willow_inputs(i)[0]
        rows.append(check_map(c,label,b,5,t,False)[0])
    table("representation_ranks.csv",rows)
    save(ROOT/"construction.json",dict(designs=designs,frames=link_witness(),cube=cube(),
                                       relation_sectors=relations()))
    print(len(rows),rows[40],rows[-1])


if __name__=="__main__":
    main()
