"""Residual risk under each protection scheme (unchecked, checked, triple modular redundancy, ECC
memory) with simultaneous exact bounds, width-weighted mixtures over live registers, and the
decision against the 1% residual and 5% logic-cost targets. Writes residuals, logic_cost,
relation_checks and summary."""
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import json
import numpy as np
from scipy.special import betaincinv

from faultline.experiments.protection import ROOT, digest, schedule, read, filename, config_path
from faultline.protection import cost, coverage

FAMILY=15000
TAIL=.025/FAMILY
EVENTS=("clean","raw","harm","repair","retry","fixed","left","restored","traps")


@lru_cache(None)
def bounds(k,n):
    return (0. if k<100 else float(betaincinv(k,n-k+1,TAIL)),
            1. if k==n else float(betaincinv(k+1,n-k,1-TAIL)))


def wilson(k,n):
    z=1.959963984540054
    p=k/n
    center=p+z*z/(2*n)
    radius=z*((p*(1-p)+z*z/(4*n))/n)**.5
    return (0. if k<100 else (center-radius)/(1+z*z/n),
            min(1.,(center+radius)/(1+z*z/n)))


def interval(h,r,n):
    a,b=bounds(h,n)
    c,d=bounds(r,n)
    return [(h-r)/n,a-d,b-c]


def translate(arm,field):
    if arm=="surface":
        return "matching" if field in ("input","output") else "UF"
    return dict(bicycle="BP",prior="matching",neural="neural",X="link",Z="link")[arm]


def group():
    archive=[]
    totals=defaultdict(Counter)
    costs={}
    widths={}
    for arm in ("decoder","link"):
        stamp=digest(config_path(arm))
        for key in schedule(arm):
            name,d,b,p,_=key
            for i,block in enumerate(read(key,stamp)):
                for field,r in block["rows"].items():
                    who=translate(name,field)
                    k=(name,d,b if arm=="link" else 1,p,who,field)
                    totals[k].update({f:v for f,v in r.items() if f not in ("sha256","width")})
                    assert widths.setdefault(k,r["width"])==r["width"]
                    archive.append(dict(cell=filename(key).name,block=i,seed=block["seed"],field=field,**r))
                    if who in ("UF","matching","BP"):
                        model=cost(who,block["vertices"],block["edges"],block["incidence"],
                                   12 if who=="BP" else 1)
                        ck=(who,d,p)
                        assert costs.setdefault(ck,model)==model
    return totals,widths,costs,archive


def decision(raw,fixed,frac,identity):
    if raw[1]<=0:
        return dict(decision="unresolved baseline",ratio_lo=None,ratio_hi=None,below_tenfold=False)
    if identity:
        lo=hi=1.
    else:
        lo=fixed[1]/(raw[2] if fixed[1]>=0 else raw[1])
        hi=fixed[2]/(raw[1] if fixed[2]>=0 else raw[2])
    verdict=("residual miss" if lo>.01 else "cost miss" if frac>=.05
             else "support" if hi<=.01 else "unresolved residual")
    return dict(decision=verdict,ratio_lo=lo,ratio_hi=hi,below_tenfold=lo>.1)


def schemes(k,r):
    arm,d,m,p,who,field=k
    n=r["n"]
    raw=interval(r["harm"],r["repair"],n)
    fixed=interval(r["left"],r["restored"],n)
    zero=[0.,0.,0.]
    identity=False
    if who=="link":
        catches=field in ("S2","sparse","rle") or (field.startswith("burst") and int(field[-1])%2==1)
        assert r["retry"]==n*int(catches)
        protected=zero if catches or field=="S7" else raw
        tmr=ecc=raw
    else:
        tmr=zero
        ecc=raw if field in ("output","decision") or arm=="prior" else zero
        if who=="matching" and arm!="prior" or field=="decision":
            assert r["retry"]==n and r["left"]==r["restored"]==0
            protected=zero
        elif who in ("BP","neural") or arm=="prior":
            assert r["retry"]==0 and fixed==raw
            protected=raw
            identity=who=="BP"
        else:
            protected=fixed
    return dict(unchecked=raw,protected=protected,tmr=tmr,ecc=ecc),identity


def describe(k,r,width,model):
    name,d,m,p,who,field=k
    stats,identity=schemes(k,r)
    n=r["n"]
    row=dict(arm=name,size=d,rounds_multiple=m if who=="link" else None,ppm=p,
             decoder=who,field=field,n=n,width=width,**stats)
    if model and name!="prior":
        row.update(fraction=model["fraction"],**decision(stats["unchecked"],stats["protected"],
                                                       model["fraction"],identity))
    row["counts"]=dict(r)
    row["wilson"]={f:wilson(r[f],n) for f in EVENTS}
    row["retry_interval"]=bounds(r["retry"],n)
    return row


def mixtures(rows):
    banks=defaultdict(list)
    for r in rows:
        if r["decoder"]=="UF" or r["field"] in ("v2c","c2v"):
            banks[r["decoder"],r["size"],r["ppm"]].append(r)
    for (who,d,p),bank in banks.items():
        a=bank[0]
        item={k:a[k] for k in ("arm","size","rounds_multiple","ppm","decoder","n","fraction")}
        w=np.array([r["width"] for r in bank])
        item.update(width=int(w.sum()),field="live mixture")
        for key in ("unchecked","protected","tmr","ecc","retry_interval"):
            item[key]=np.average([r[key] for r in bank],axis=0,weights=w).tolist()
        item.update(decision(item["unchecked"],item["protected"],item["fraction"],who=="BP"))
        yield item


def write_csv(name,rows):
    rows=list(rows)
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reader(rows):
    for r in rows:
        out={k:r.get(k) for k in ("arm","size","rounds_multiple","ppm","decoder","field","n",
                                  "fraction","decision","below_tenfold","ratio_lo","ratio_hi")}
        for field in ("unchecked","protected","tmr","ecc","retry_interval"):
            out[field+"_lo"],out[field+"_hi"]=r[field][-2:]
        yield out


def main():
    totals,widths,costs,archive=group()
    assert len(totals)*5<=FAMILY
    rows=[describe(k,r,widths[k],costs.get((k[4],k[1],k[3]))) for k,r in sorted(totals.items())]
    rows+=list(mixtures(rows))
    write_csv("residuals.csv",reader(rows))
    write_csv("logic_cost.csv",(dict(size=d,ppm=p,**model) for (who,d,p),model in sorted(costs.items())))
    write_csv("relation_checks.csv",coverage())
    (ROOT/"summary.json").write_text(json.dumps(rows,indent=1,allow_nan=False))
    print(len(archive),len(rows),sum(x["n"] for x in archive))
    print(Counter((r["decoder"],r.get("decision")) for r in rows))


if __name__=="__main__":
    assert __debug__
    main()
