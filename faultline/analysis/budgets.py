"""Per-bit reliability budgets for every measured site, a hypothetical week of operation, parity
break-even points and illustrative energy models."""
from collections import defaultdict
from itertools import product
from math import log,log10,sqrt

from faultline.analysis.rate_limits import exact, read, table
from faultline.experiments.suppression import ROOT
from faultline.io import results, digest, save

TAIL=.025/10000
TARGETS=(1e-6,1e-12)
ZERO=(0.,0.)


def cap(w,h,budget):
    """Stable positive root of w*h*e + C(w,2)*e^2 = budget."""
    if budget<=0:
        return None
    a=w*h
    return min(1.,2*budget/(a+sqrt(a*a+2*w*(w-1)*budget))) if a or w>1 else 1.


def energy(e,model,param,scale):
    if model=="thermal":
        return scale*1.380649e-23*4.3*log(1/e)
    return scale*1e-15*(.325+param*log10(.001/e))**2


def site(f):
    return {"sparse":"S3","rle":"S3","prior":"S4","weight":"S4","edge":"S6",
            "decision":"S6","output":"S6"}.get(f,f if f in ("S1","S2","S6","S7") else "S5")


def make(src,r,rounds,w,mean,scheme,cl,h,rep):
    f=r["field"]
    return dict(source=src,arm=r.get("arm","two-step"),decoder=r["decoder"],size=r["size"],
                ppm=r["ppm"],rounds=rounds,site=site(f),field=f,scheme=scheme,width=w,
                mean_bits=mean,clean_lo=cl[0],clean_hi=cl[1],harm_lo=h[0],harm_hi=h[1],
                repair_lo=rep[0],repair_hi=rep[1],k_lo=h[0]-rep[1],k_hi=h[1]-rep[0])


def fields():
    banks=defaultdict(list)
    for r in read(results("protection")/"summary.json"):
        f,d,who=r["field"],r["size"],r["decoder"]
        if f.startswith("burst") or r["arm"]=="prior" or f=="live mixture":
            continue
        v=r["counts"]
        cl,h,q,left,rest=[exact(v[k],r["n"],TAIL) for k in ("clean","harm","repair","left","restored")]
        rounds=1 if who=="BP" else d*(r["rounds_multiple"] or 1)
        w=r["width"]
        mean=w
        if site(f)=="S3":
            mean=v["bits"]/r["n"]
            w=(w+1)*w.bit_length()
        raw=make("protection",r,rounds,w,mean,"unchecked",cl,h,q)
        yield raw
        if who=="link" and f in ("S2","sparse","rle"):
            w+=1
            mean+=1
            left=rest=ZERO
        elif f=="S7":
            w=mean=3
            left=rest=ZERO
        elif who=="matching" or f=="decision":
            left=rest=ZERO
        elif who!="UF":
            left,rest=h,q
        checked=make("protection",r,rounds,w,mean,"protected",cl,left,rest)
        yield checked
        if who=="UF" or f in ("v2c","c2v"):
            for item in (raw,checked):
                banks[who,d,r["ppm"],item["scheme"]].append(item)
    for rows in banks.values():
        w=sum(r["width"] for r in rows)
        out=dict(rows[0],field="live mixture",width=w,mean_bits=w)
        for col in ("harm_lo","harm_hi","repair_lo","repair_hi","k_lo","k_hi"):
            out[col]=sum(r["width"]*r[col] for r in rows)/w
        yield out
    data=read(results("cross_code")/"summary.json")
    widths={(r["decoder"],r["size"],r["ppm"]):r["bits"]//r["n"] for r in data if r["field"]=="S2"}
    for r in data:
        cl,h,q=[exact(r[k],r["n"],TAIL) for k in ("clean","harm","repair")]
        mean=r["bits"]/r["n"]
        w=int(mean)
        if site(r["field"])=="S3":
            v=widths[r["decoder"],r["size"],r["ppm"]]
            w=(v+1)*v.bit_length()
        else:
            assert w==mean
        yield make("cross_code",r,2,w,mean,"unchecked",cl,h,q)
    for f in ("S7","S8"):
        r=dict(field=f,decoder="interface",arm="worst case",size="",ppm="")
        yield make("model",r,1,1,1,"unchecked",ZERO,(1.,1.),ZERO)
        if f=="S7":
            yield make("model",r,1,3,3,"protected",ZERO,ZERO,ZERO)


def price(row,target):
    w,h,n=row["width"],row["harm_hi"],row["rounds"]
    b=target*n
    rate=cap(w,h,b)
    assert 0<rate<1 and energy(rate,"CMOS",.05,1)>0 and .325+.05*log10(.001/rate)>0
    total=cap(w,h,b-row["clean_hi"])
    status="feasible" if total else "baseline over" if row["clean_lo"]>b else "unresolved"
    signed=b/(w*row["k_hi"]) if row["k_hi"]>0 and row["site"]!="S3" else None
    return dict(**row,target=target,signed_linear=signed,epsilon=rate,
                epsilon_tenth=cap(w,h,b*.1),absolute_status=status,absolute_epsilon=total)


def identity(r):
    return {k:r[k] for k in ("id","source","arm","decoder","size","ppm","rounds","site","field","scheme")}


def energies(r):
    e=r["epsilon"]
    out=dict(**identity(r),target=r["target"],epsilon_opt=e)
    for model,params in [("thermal",[(0,1),(0,10),(0,100)]),
                         ("CMOS",[(.005,.5),(.02,1.76),(.05,5)])]:
        for level,pair in zip(("lo","ref","hi"),params):
            out[model+"_J_round_"+level]=energy(e,model,*pair)*r["width"]/r["rounds"]
    return out


def savings(priced):
    for a,b in zip(priced,priced[1:]):
        if (a["source"],a["field"],a["scheme"])!=("protection","S2","unchecked"):
            continue
        assert b["scheme"]=="protected" and a["target"]==b["target"]
        for model,slope in [("thermal",0),("CMOS",.005),("CMOS",.02),("CMOS",.05)]:
            cost=lambda r:r["width"]*energy(r["epsilon"],model,slope,1)
            ratio=cost(b)*(1+b["width"]*b["epsilon"])/cost(a)
            for extra in (.05,.25,1.):
                yield dict(basis=a["arm"],d=a["size"],rounds=a["rounds"],ppm=a["ppm"],
                           raw_id=a["id"],protected_id=b["id"],target=a["target"],model=model,
                           slope=slope,overhead=extra,saving=1-ratio*(1+extra),break_even=1/ratio-1)


def fleet(rows):
    for r in rows:
        if r["source"]!="protection":
            continue
        for prevalence,hours in product((.0001,.001,.003),(168,24,1)):
            events=1000*prevalence*(168/hours)
            yield dict(**identity(r),devices=1000,prevalence=prevalence,hours_per_activation=hours,
                       activations=events,new_errors_lo=events*r["harm_lo"],
                       new_errors_hi=events*r["harm_hi"])


def main():
    rows=[dict(id=i,**r) for i,r in enumerate(fields(),1)]
    components=5*sum(r["source"]=="protection" and r["scheme"]=="unchecked" and
                     r["field"]!="live mixture" for r in rows)+3*sum(r["source"]=="cross_code" for r in rows)
    assert components<=10000
    priced=[price(r,t) for t in TARGETS for r in rows]
    table("reliability.csv",priced)
    table("energy_models.csv",map(energies,priced))
    table("parity_break_even.csv",savings(priced))
    table("hypothetical_week.csv",fleet(rows))
    print(len(rows),components)


if __name__=="__main__":
    main()
