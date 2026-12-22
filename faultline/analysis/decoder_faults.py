"""Fates of decoder faults with simultaneous bounds, mixtures over register widths, and the
persistent-weight comparison with a multiplicative law. Writes outcomes, prefixes and layouts."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import log, exp, sqrt, inf, ceil
import csv
import json
import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import rel_entr
from scipy.stats import beta
from faultline.experiments.decoder_faults import ROOT, CONFIG, MAIN, plan, read, digest

FATES=("masked","visible","harmless","silent")
METRICS=FATES+("clean","faulty","harm","repair","wrong")
TAIL=.05/20000
Z=1.959963984540054


def wilson(x,n):
    p=x/n
    spread=Z*sqrt(n*p*(1-p)+Z*Z/4)
    mid=x+Z*Z/2
    return max(0.,(mid-spread)/(n+Z*Z)),min(1.,(mid+spread)/(n+Z*Z))


@lru_cache(None)
def interval(x,n,unequal=False):
    assert 0<=x<=n
    if not n:
        return 0.,1.
    if unequal:
        p=x/n
        def f(q):
            return n*(rel_entr(p,q)+rel_entr(1-p,1-q))+log(TAIL)
        lo=brentq(f,0,p,xtol=1e-15) if x>=100 else 0.
        hi=brentq(f,p,1,xtol=1e-15) if x<n else 1.
        return lo,hi
    return (float(beta.ppf(TAIL,x,n-x+1)) if x>=100 else 0.,
            float(beta.isf(TAIL,x+1,n-x)) if x<n else 1.)


def classify(x,n,structural=False):
    w=wilson(x,n)
    precise=x>=100 and w[0]>=.8*x/n and w[1]<=1.2*x/n
    lo,hi=interval(x,n)
    if structural:
        assert x==0
        kind="proof"
        lo=hi=0.
    elif precise:
        kind="relative"
    else:
        lo=0.
        kind="upper" if hi<=.001 else "fail"
    return dict(count=x,wilson=w,bounds=[lo,hi],kind=kind)


def ratio(x,y):
    return x[0]/y[1],x[1]/y[0] if y[0]>0 else inf


def decide(bounds,bp=False):
    lo,hi=bounds
    if bp:
        return "support" if lo>.9 else "contradict" if hi<=.9 else "unresolved"
    return "support" if hi<=.2 else "contradict" if lo>.2 else "unresolved"


def difference(harm,repair):
    return harm[0]-repair[1],harm[1]-repair[0]


def paired(r,unequal=False):
    return difference(interval(r["harm"],r["n"],unequal),interval(r["repair"],r["n"],unequal))


def total(records):
    keys=("n",)+METRICS
    return {j:sum(r[j] for r in records) for j in keys}


def field(arm,a,p,name,records):
    r=total(records)
    n=r["n"]
    bp=arm=="bicycle"
    rate=name.startswith("rate")
    targeted=arm=="uf" or bp and not rate
    outcomes={j:classify(r[j],n,bp and name=="decision" and j!="visible") for j in FATES}
    row=dict(arm=arm,size=a,ppm=p,field=name,targeted=targeted,counts=r,outcomes=outcomes,
             signed=(r["harm"]-r["repair"])/n,old_pass=all(v["kind"]=="relative" for v in outcomes.values()),
             passed=all(v["kind"]!="fail" for v in outcomes.values()))
    for extra in ("osd","added_osd","avoided_osd","traps","sampled_flips_including_unused"):
        if extra in records[0]:
            row[extra]=sum(x[extra] for x in records)
    if rate:
        lo,hi=paired(r)
        row.update(risk_change=[lo,hi],rate_decision="benefit" if hi<0 else "harm" if lo>0 else "unresolved")
    elif arm!="neural":
        row["width"]=records[0]["width"]
        if bp:
            bounds=outcomes["masked"]["bounds"]
        else:
            changed=n-r["masked"]
            lo,hi=interval(r["silent"],changed)
            bounds=[lo if outcomes["silent"]["kind"]=="relative" else 0.,hi]
            row.update(change=interval(changed,n),wrong_share=interval(r["wrong"],changed),severe=bounds[0]>.5)
        row.update(risk_bounds=bounds,decision=decide(bounds,bp))
    return row


def mixture(rows,vertices):
    bp=rows[0]["arm"]=="bicycle"
    bits=sum(r["width"] for r in rows)
    def avg(fn):
        return [sum(r["width"]*fn(r)[i] for r in rows)/bits for i in range(2)]
    info=dict(arm=rows[0]["arm"],size=rows[0]["size"],ppm=rows[0]["ppm"],bits=bits)
    if bp:
        bounds=avg(lambda r:r["risk_bounds"])
    else:
        silent=avg(lambda r:r["outcomes"]["silent"]["bounds"])
        change=avg(lambda r:r["change"])
        padded=bits+vertices*((-(vertices-1).bit_length())%8)
        info.update(change=change,silent=silent,padded_bits=padded,
                    padded_change=[v*bits/padded for v in change])
        lo,hi=ratio(silent,change)
        bounds=[lo,min(1.,hi)]
    return dict(**info,risk_bounds=bounds,decision=decide(bounds,bp))


def calibrate(blocks):
    refs={}
    for d in (15,17):
        failed=sum(r["fail"] for r in blocks["clean",d,5000])
        n=sum(r["n"] for r in blocks["clean",d,5000])
        refs[str(d)]=dict(fail=failed,n=n,wilson=wilson(failed,n),bounds=interval(failed,n))
    return refs


def prior(arm,k,records,base,lam):
    random=arm!="line"
    r=total(records)
    direct=interval(r["faulty"],r["n"],random)
    diff=paired(r,random)
    risk=max(direct[0],base[0]+diff[0]),min(direct[1],base[1]+diff[1])
    assert risk[0]<=risk[1]
    rr=ratio(risk,base)
    out=dict(arm=arm,k=k,counts=r,direct=direct,paired=diff,risk=risk,ratio=rr,
             sign="increase" if diff[0]>0 else "decrease" if diff[1]<0 else "unresolved",
             wilson={j:wilson(r[j],r["n"]) for j in METRICS})
    if random:
        out["decision"]="support" if rr[1]<2 else "contradict" if rr[0]>=2 else "unresolved"
        out["layouts"]=[]
        for b,x in enumerate(records):
            bound=interval(x["faulty"],x["n"])
            rel=ratio(bound,base)
            out["layouts"].append(dict(layout=b,n=x["n"],events=x["faulty"],risk=bound,ratio=rel,
                                  decision="support" if rel[1]<2 else "contradict" if rel[0]>=2 else "unresolved"))
    else:
        l,h=lam
        out["prediction"]=[.8*l**k,1.2*h**k]
        support=l>1 and rr[0]>=.8*h**k and rr[1]<=1.2*l**k
        reject=rr[1]<.8*l**k or rr[0]>1.2*h**k
        out["decision"]="support" if support else "contradict" if reject else "unresolved"
    return out


def fit(line,base,hinge):
    # Variables are intercept, initial slope, slope increment, slack.
    A,B=[],[]
    for r in line:
        k=r["k"]
        vals=np.array([1.,k,max(0,k-12) if hinge else 0.])
        lo,hi=r["risk"]
        A.append([*vals,-1])
        B.append(log(hi))
        if lo>0:
            A.append([*(-vals),-1])
            B.append(-log(lo))
    bounds=[(log(base[0]) if base[0] else None,log(base[1])),(None,None),
            (None,None) if hinge else (0,0),(0,None)]
    result=linprog([0,0,0,1],A_ub=A,b_ub=B,bounds=bounds,method="highs")
    assert result.success
    c,m,delta,t=result.x
    return dict(intercept=float(c),slope=float(m),late_slope=float(m+delta),gap=float(t),factor=exp(t))


def evaluate():
    groups=defaultdict(list)
    stamp=digest(CONFIG)
    for job in plan():
        groups[job[:3]].append(read(job,stamp))
    refs=calibrate(groups)
    base=refs["17"]["bounds"]
    lam=ratio(refs["15"]["bounds"],base)
    rows=[]
    mixes=[]
    priors=[]
    diagnostics=[]
    for (arm,a,p),records in groups.items():
        if arm=="clean":
            continue
        if arm in ("line","random","screen"):
            priors.append(prior(arm,a,records,base,lam))
            continue
        banks=[]
        for name in sorted(records[0]["rows"]):
            kind=arm
            if arm=="surface":
                kind="matching" if name in ("input","output") else "uf"
            row=field(kind,a,p,name,[x["rows"][name] for x in records])
            rows.append(row)
            if kind=="uf" or name in ("v2c","c2v"):
                banks.append(row)
        if banks:
            mixes.append(mixture(banks,records[0].get("vertices")))
        diag=dict(arm=arm,size=a,ppm=p,n=200000)
        for name in ("clean_osd","matching","constant_zero","predicted_one","uf_only_error","match_only_error","disagree"):
            if name in records[0]:
                diag[name]=sum(r[name] for r in records)
        diagnostics.append(diag)
    targets=[r for r in rows if r["targeted"]]
    summary=Counter(v["kind"] for r in targets for v in r["outcomes"].values())
    assert len(rows)==250 and len(targets)==202 and sum(summary.values())==808
    line=[x for x in priors if x["arm"]=="line"]
    return dict(config=stamp,criterion=dict(required=len(targets),outcomes=dict(summary),
                old_pass=sum(r["old_pass"] for r in targets),new_pass=sum(r["passed"] for r in targets)),
                diagnostics=diagnostics,rows=rows,mixtures=mixes,clean=refs,suppression=lam,
                line=line,random=sorted([r for r in priors if r["arm"]!="line"],key=lambda r:r["k"]),
                shape=dict(single=fit(line,base,False),hinge=fit(line,base,True)))


def render(v,n):
    if v["kind"]=="proof":
        return "0 (proved)"
    if v["kind"]!="relative":
        return f"≤ {ceil(v['bounds'][1]*1e6)/10000:.4f}%"
    lo,hi=v["wilson"]
    return f"{v['count']/n:.4%} [{lo:.4%}, {hi:.4%}]"


def tables(data):
    with (ROOT/"outcomes.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["decoder","size","physical ppm","field","shots",*FATES,"relative_precision_check",
                    "bounded_precision_check","decision","lower","upper"])
        for r in data["rows"]:
            n=r["counts"]["n"]
            w.writerow([r["arm"],r["size"],r["ppm"],r["field"],n,
                *(render(r["outcomes"][j],n) for j in FATES),
                *(("pass" if r[key] else "fail") if r["targeted"] else "outside" for key in ("old_pass","passed")),
                r.get("decision",r.get("rate_decision","")), *r.get("risk_bounds",r.get("risk_change",["",""]))])
    with (ROOT/"persistent_prefixes.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["pattern","k","fraction","layouts","shots","risk lower","risk upper","multiple lower",
                    "multiple upper","change lower","change upper","paired sign","decision","in range"])
        for r in data["line"]+data["random"]:
            w.writerow([r["arm"],r["k"],r["k"]/26398,len(r.get("layouts",[0])),r["counts"]["n"],
                        *r["risk"],*r["ratio"],*r["paired"],r["sign"],r["decision"],r["k"]<=263])
    with (ROOT/"random_layouts.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["layout","k","shots","risk upper","ratio upper","decision","in range"])
        for r in data["random"]:
            for m in r["layouts"]:
                w.writerow([m["layout"],r["k"],m["n"],m["risk"][1],m["ratio"][1],m["decision"],r["k"]<=263])


if __name__=="__main__":
    data=evaluate()
    (ROOT/"summary.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tables(data)
    print(data["criterion"],data["suppression"],data["shape"])
