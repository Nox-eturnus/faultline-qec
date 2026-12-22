"""Site-cost analysis: signed excess per flip with simultaneous exact bounds, spread across noise
levels, the additive law for an added event-bit error rate, the best distance on each curve, the
comparison of the two bases, and monotonicity in the classical error rate. Every block is checked
for count identities before it is summed."""
from collections import Counter,defaultdict
import csv
from math import exp,expm1,log,log1p
from itertools import product
from statistics import NormalDist

from scipy.stats import beta
from faultline import wilson
from faultline.sampling import SWAPS
from faultline.experiments.site_cost import ROOT, plan, read
from faultline.io import save

SCI=.025/1600
SAFE=.025/(2*1797)
DISTANCES=range(3,22,2)
NOISE=(500,1000,2000,3000,5000)
LABELS = {
    "single": {"clean","S1","S2","sparse","rle"},
    "rate": {"clean","5","10","20"},
    "stress": {"clean","guess","padding","window","window_S1","window_S2"} |
              {f"{s}_{i}" for s in ("S1","S2") for i in range(2,9)},
    "stability": {"clean","raw","parity"},
}


def fit(clean):
    pts = [((r["d"]+1)/2,log(r["k"]/r["n"]),r["k"]) for r in clean if r["k"]>=100]
    if len(pts)<2:
        return None
    sw = sum(w for x,y,w in pts)
    mx = sum(w*x for x,y,w in pts)/sw
    my = sum(w*y for x,y,w in pts)/sw
    slope = sum(w*(x-mx)*(y-my) for x,y,w in pts)/sum(w*(x-mx)**2 for x,y,w in pts)
    return dict(A=exp(my-slope*mx),Lambda=exp(-slope),distances=len(pts))


def cp(k,n,a=SCI):
    return (float(beta.ppf(a/2,k,n+1-k)) if k else 0.,
            float(beta.isf(a/2,k+1,n-k)) if k<n else 1.)


def paired(r,a=SCI):
    h=cp(r["harm"],r["n"],a)
    f=cp(r["repair"],r["n"],a)
    return (r["harm"]-r["repair"])/r["n"],h[0]-f[1],h[1]-f[0]


def interval(low,high,lo,hi):
    if low>=lo and high<=hi:
        return "supported"
    return "contradicted" if high<lo or low>hi else "unresolved"


def reduction(cells):
    totals={}
    index=0
    for i,c in enumerate(cells):
        mode,b,d,m,p,n,unit,*history=c
        group=defaultdict(Counter)
        for j,block in enumerate(read(i,c)):
            index+=1
            if mode=="dual":
                assert block=={"dual":{"n":512,"mismatches":0}}
                continue
            if mode=="single":
                expected={"clean","S1","S2"}
                if j*unit<200000:
                    expected.update(["pair","sparse","rle"])
                if j*unit<100000 and (d,m,p) in SWAPS:
                    expected.update(["sparse_swap","rle_swap"])
            elif mode=="stress" and j*unit>=200000:
                expected={"clean","S1_2"}
            elif mode in ("stress","stability"):
                expected=LABELS[mode]
            else:
                expected={"trend":{"low","high"},"baseline":{"clean"},"validation":LABELS["rate"]}[mode]
            assert expected==set(block)
            for label,r in block.items():
                assert r["n"]==unit and len(bytes.fromhex(r["sha256"]))==32
                assert all(type(x) is int and x>=0 for k,x in r.items() if k!="sha256")
                ref="low" if mode=="trend" else "window" if label.startswith("window") else "clean"
                base=block[ref]["k"]
                assert r["k"]==base+r["harm"]-r["repair"] and r["repair"]<=base and r["harm"]<=unit-base
                if label in (ref,"padding"):
                    assert r["harm"]==r["repair"]==0
                if mode=="validation" and label!="clean":
                    previous=block[{"5":"clean","10":"5","20":"10"}[label]]["k"]
                    assert r["k"]==previous+r["up"]-r["down"]
                    assert r["up"]<=unit-previous and r["down"]<=previous
                    assert r["k"]-r["one_k"]-r["multi_k"]==base-r["one_clean"]-r["multi_clean"]
                if "terminal" in r:
                    assert r["terminal"]<=unit and r["malformed"]<=unit
                group[label].update({k:v for k,v in r.items() if k!="sha256"})
        for label,r in group.items():
            r["wilson"]=wilson(r["k"],r["n"])
            r["upper_only"]=r["k"]<100
            r["paired_sparse"]=r["harm"]+r["repair"]<100 or r["k"]<100
            totals[mode,b,d,m,p,label,*history]=r
    return totals,index


def monotonicity(data):
    flags=[]
    for key,r in data.items():
        mode,b,d,m,p,label,*history=key
        if mode=="baseline" or label in ("clean","window","padding","guess","low") or label.endswith("_swap"):
            continue
        factor=1.
        if mode=="validation":
            row=dict(n=r["n"],harm=r["up"],repair=r["down"])
        else:
            row=r
        if mode=="trend":
            lo,hi=history
            l=0 if lo=="base" else float(lo.split("_")[1])
            h=float(hi.split("_")[1])
            factor=-expm1(d*(d*d-1)*log1p(-(h-l)/(1-2*l)))
        value,low,high=[v*factor for v in paired(row,SAFE)]
        assert -1<=value<=1
        flags.append(dict(key=key,value=value,lo=low,hi=high,negative=value<0,
                          decision="contradicted" if high<0 else "supported" if low>-.00025 else "unresolved"))
    assert len(flags)==1797
    return flags


def native(data):
    pairs=[]
    for (mode,b,d,m,p,label,*history),x in data.items():
        if mode in ("baseline","trend") or b!="X" or label in ("clean","window","guess") or label.endswith("_swap"):
            continue
        z=data[mode,"Z",d,m,p,label]
        pairs.append(((mode,d,m,p,label),x,z))
    def original(r):
        q=NormalDist().inv_cdf(.9875)
        h=wilson(r["harm"],r["n"],q)
        f=wilson(r["repair"],r["n"],q)
        return h[0]-f[1],h[1]-f[0]
    checks=[]
    for key,x,z in pairs:
        a,b=[paired(r,.05/(4*len(pairs))) for r in (x,z)]
        u,v=original(x),original(z)
        checks.append(dict(key=key,gap=b[0]-a[0],lo=b[1]-a[2],hi=b[2]-a[1],
                           disjoint=max(u[0],v[0])>min(u[1],v[1])))
    return checks


def possible(series):
    return [d for d,(_,lo,hi) in series.items() if lo<=min(y[2] for y in series.values())]


def minima(pred,obs,interior):
    a,b=possible(pred),possible(obs)
    def hit(x,y):
        return abs(x-y)<=2 and (not interior or 3<y<21)
    outcomes=[hit(x,y) for x,y in product(a,b)]
    x,y=[min(series,key=lambda d:(series[d][0],d)) for series in (pred,obs)]
    return dict(pred=x,obs=y,point=hit(x,y),pred_set=a,obs_set=b,
                decision="supported" if all(outcomes) else "unresolved" if any(outcomes) else "contradicted")


def totals(report):
    """Summed counts keyed by mode, basis, distance, rounds/distance, physical ppm and condition."""
    return {tuple(r["key"]):r["counts"] for r in report["diagnostic_counts"]}


def write_csv(name,rows):
    rows=list(rows)
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


COUNTS=("n","k","harm","repair","up","down","flips","bits","malformed","one_n","one_k","one_clean",
        "multi_n","multi_k","multi_clean","terminal","terminal_harm","terminal_repair",
        "upper_only","paired_sparse")


def tables(report):
    def named(key,*names):
        return dict(zip(names,key))
    setting=("basis","distance","round_multiplier","physical_ppm")
    write_csv("paired_counts.csv",(dict(
        **named(r["key"][:5],"experiment",*setting),condition="|".join(map(str,r["key"][5:])),
        **{k:r["counts"].get(k) for k in COUNTS},
        **named(r["counts"]["wilson"],"clean_rate_lo","clean_rate_hi")) for r in report["diagnostic_counts"]))
    write_csv("raw_and_event_bounds.csv",(dict(**named(r["key"],*setting),
        **named(r["raw"],"raw_excess","raw_lo","raw_hi"),
        **named(r["det"],"event_excess","event_lo","event_hi")) for r in report["absolute"]))
    write_csv("additive_law.csv",(dict(**named(r["key"],*setting,"event_bit_ppm"),
        eligible=r["eligible"],classical_term=r["term"],
        **named(r["observed"],"observed","observed_lo","observed_hi"),
        **named(r["predicted"],"predicted","predicted_lo","predicted_hi"),decision=r["decision"],
        **named(r["ratio"],"ratio_lo","ratio_hi")) for r in report["law"]))
    write_csv("noise_spread.csv",(dict(**named(r["key"],*setting[:3]),spread=r["spread"],
        spread_lo=r["lo"],spread_hi=r["hi"],contrast=r["contrast"],change_gap=r["change_gap"],
        repair_term=r["repair_term"],decision=r["decision"]) for r in report["spread"]))
    write_csv("distance_curves.csv",(dict(
        **named(r["key"],"basis","round_multiplier","physical_ppm","event_bit_ppm"),
        predicted_best=r["grid_choice"]["pred"],observed_best=r["grid_choice"]["obs"],
        predicted_set=" ".join(map(str,r["grid_choice"]["pred_set"])),
        observed_set=" ".join(map(str,r["grid_choice"]["obs_set"])),
        grid_choice_decision=r["grid_choice"]["decision"],
        interior_optimum_decision=r["interior_optimum"]["decision"]) for r in report["curves"]))


def analyse(t):
    h1=[]
    spreads=[]
    h2=[]
    h3=[]
    models=[]
    for b,m in product("XZ",(1,3)):
        for d in range(3,22,2):
            group=[]
            for p in (500,1000,2000,3000,5000):
                raw,s2=[t["single",b,d,m,p,l] for l in ("S1","S2")]
                v,l,u=paired(raw)
                k,lo,hi=paired(s2)
                group.append((k,lo,hi,(s2["harm"]+s2["repair"])/s2["n"],s2["repair"]/s2["n"]))
                h1.append(dict(key=(b,d,m,p),raw=[v,l,u],det=[k,lo,hi],
                    raw_decision=("outside" if d<5 else "supported" if u<.01 else "contradicted" if l>=.01 else "unresolved"),
                    event_decision=interval(lo,hi,.2,.6),pivot=d==15 and k<.05))
            values,lower,upper,changes,repairs=zip(*group)
            assert min(values)>0 and min(upper)>0
            low=max(0,max(lower)/min(upper)-1)
            high=max(upper)/min(lower)-1 if min(lower)>0 else None
            spreads.append(dict(key=(b,d,m),spread=max(values)/min(values)-1,lo=low,hi=high,
                contrast=values[0]-1.10*values[-1],change_gap=changes[0]-changes[-1],
                repair_term=2*(repairs[-1]-repairs[0]),
                decision="contradicted" if low>=.1 else "supported" if high is not None and high<.1 else "unresolved"))
        for p in (500,1000,2000,3000,5000):
            ds=range(3,22,2)
            qrows=[dict(d=d,**t["baseline",b,d,m,p,"clean"]) for d in ds]
            model=fit(qrows)
            models.append(dict(key=(b,m,p),fit=model,weights=[x["k"] if x["k"]>=100 else 0 for x in qrows],
              suppression=[(x["k"]/x["n"])/(y["k"]/y["n"]) if min(x["k"],y["k"])>=100 else None
                           for x,y in zip(qrows,qrows[1:])]))
            for eps in (5,10,20):
                predictions={}
                observed={}
                for d,q in zip(ds,qrows):
                    key=b,d,m,p
                    s=t["single",*key,"S2"]
                    k,l,u=paired(s)
                    pair=paired(t["single",*key,"pair"])[0]
                    y=t["validation",*key,str(eps)]
                    qc=t["validation",*key,"clean"]
                    n=y["n"]
                    v=y["k"]/n
                    N=m*d*(d*d-1)
                    e=eps/1e6
                    L=N*e
                    term=k*L
                    qlo,qhi=cp(q["k"],q["n"])
                    if q["upper_only"]:
                        qlo=0.
                    pred=q["k"]/q["n"]+term
                    pl,pu=qlo+L*l,qhi+L*u
                    yl,yu=cp(y["k"],n)
                    if y["upper_only"]:
                        yl=0.
                    predictions[d]=pred,pl,pu
                    observed[d]=v,yl,yu
                    status=interval(yl/pu,yu/pl,.85,1.15) if pl>0 and not y["upper_only"] else "unresolved"
                    quad=pred+N*(N-1)*e*e*(pair-2*k)/2
                    exp_pred=model["A"]*model["Lambda"]**(-(d+1)/2)+term if model else None
                    gap=qc["k"]/n-q["k"]/q["n"]
                    freq=(y["flips"]/n-L)*k
                    one=(y["one_k"]-y["one_clean"]-y["one_n"]*k)/n
                    multi=(y["multi_k"]-y["multi_clean"]-(y["flips"]-y["one_n"])*k)/n
                    assert abs(v-pred-gap-freq-one-multi)<1e-12
                    h2.append(dict(key=(*key,eps),eligible=term<.05,cutoff_uncertain=l*L<.05<=u*L,
                        term=term,observed=observed[d],predicted=predictions[d],point=abs(v-pred)<=.15*pred,
                        decision=status if term<.05 else "outside",ratio=[yl/pu,yu/pl if pl>0 else None],
                        second_order=quad,abs_error=abs(v-pred),second_abs_error=abs(v-quad),
                        exponential=exp_pred,baseline_gap=gap,frequency=freq,single=one,multiple=multi))
                a,h=[minima(predictions,observed,i) for i in (False,True)]
                if any(t["validation",b,d,m,p,str(eps)]["upper_only"] for d in ds):
                    a["decision"]=h["decision"]="unresolved"
                h3.append(dict(key=(b,m,p,eps),grid_choice=a,interior_optimum=h))
    return dict(absolute=h1,spread=spreads,law=h2,curves=h3,models=models)


def main():
    cells=plan()
    data,count=reduction(cells)
    duals=sum(c[0]=="dual" for c in cells)
    report=dict(blocks=count,dual_matched=duals,native=native(data),monotonicity=monotonicity(data),
                **analyse(data),diagnostic_counts=[dict(key=key,counts=r) for key,r in data.items()])
    save(ROOT/"summary.json",report)
    tables(report)
    print(count,"blocks,",len(data),"paired totals")


if __name__=="__main__":
    main()
