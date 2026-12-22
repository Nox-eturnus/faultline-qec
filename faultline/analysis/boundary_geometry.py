"""Simultaneous intervals and decisions for the boundary-count predictions."""
from collections import Counter
import csv
import json
from math import log
from statistics import mean

from scipy.special import betaincinv,rel_entr
from scipy.optimize import brentq
from faultline.experiments.boundary_geometry import ROOT,SIM,HW,N,REPEAT,JOBS,filename,seeds,digest,save

SIM_TAIL=.025/(2*36*7)
HW_TAIL=.025/(2*36*5)


def table(name,records):
    records=list(records)
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,list(records[0]))
        w.writeheader()
        w.writerows(records)


def exact(k,n):
    if not n:
        return [0.,1.]
    return [0. if k<100 else float(betaincinv(k,n-k+1,SIM_TAIL)),
            1. if k==n else float(betaincinv(k+1,n-k,1-SIM_TAIL))]


def kl(k,n,records):
    x=k/n
    def f(p):
        return rel_entr(x,p)+rel_entr(1-x,1-p)+log(HW_TAIL)/n
    return [0. if min(k,records)<100 else brentq(f,0,x,xtol=1e-16),
            1. if k==n else brentq(f,x,1,xtol=1e-16)]


def difference(x,y):
    return [x[0]-y[1],x[1]-y[0]]


def absolute(x,y):
    a,b=difference(x,y)
    return [max(a,-b,0.),max(abs(a),abs(b))]


def improvement(old,new):
    return "support" if new[1]<old[0] else "contradiction" if new[0]>old[1] else "open"


def relative(pred,meas):
    a,b=meas
    if a<=0:
        return "open"
    if pred[0]>=.8*b and pred[1]<=1.2*a:
        return "support"
    return "contradiction" if pred[0]>1.2*b or pred[1]<.8*a else "open"


def expand(row,name,v):
    row[name+"_lo"],row[name+"_hi"]=v


def predict(row,p,k,change):
    t=row["rounds"]
    g=(t+1)/(4*t)
    old=[g,g]
    new=[g*(1-2*p[j]) for j in (1,0)]
    a,b=absolute(old,k),absolute(new,k)
    row.update(geometry=g,improved=improvement(a,b),old20=relative(old,k),new20=relative(new,k))
    for name,v in (("baseline",p),("refined",new),("s2",k),("old_error",a),("new_error",b),
                   ("change",change),("geometry_gap",difference(change,old))):
        expand(row,name,v)
    return row


def journal():
    stamp=digest(ROOT/"records"/"config.json")
    values={}
    assert set((ROOT/"records").glob("*-*-*.json"))=={filename(j) for j in JOBS}
    for j in JOBS:
        r=json.loads(filename(j).read_bytes())
        assert r["config"]==stamp and r["job"]==list(j) and r["seeds"]==seeds(j)
        values[j]=r
    return values


def simulation(data,i):
    b,d,m,p=SIM[i]
    a=sum(data["cal",i,j]["clean"] for j in range(40))
    test=[data["test",i,j] for j in range(60)]
    c=sum(r["clean"] for r in test)
    h,u=[sum(r["S2"][tag] for r in test) for tag in ("harm","repair")]
    n=60*N
    v=dict(cal=exact(a,40*N),eval=exact(c,n),harm=exact(h,n),repair=exact(u,n),
           change=exact(h+u,n),on_error=exact(u,c),on_success=exact(h,n-c))
    k=difference(v["harm"],v["repair"])
    gap=difference(v["on_error"],v["on_success"])
    row=dict(id=i,basis=b,d=d,rounds=d*m,ppm=p)
    predict(row,v["cal"],k,v["change"])
    expand(row,"conditional_gap",gap)
    row["dependence"]="resolved" if gap[0]>0 or gap[1]<0 else "open"
    g=row["geometry"]
    measures=dict(cal=a,eval=c,harm=h,repair=u,change=h+u,on_error=u,on_success=h)
    return row,dict(counts=measures,bounds=v,k=(h-u)/n,pred=g*(1-2*a/(40*N)),
                    eval_residual=(h-u)/n-g*(1-2*c/n))


def willow(data,i):
    label,b,t=HW[i]
    r=data["willow",i,0]
    assert r["clean"]>=100
    p=r["clean"]/N
    n=REPEAT*N
    v={}
    estimates={}
    for site in ("S1","S2"):
        a=r[site]
        for tag in ("harm","repair"):
            v[site+tag]=kl(a[tag],n,a[tag+"_records"])
        estimates[site]=(a["harm"]-a["repair"])/n
    a=r["S2"]
    v["change"]=kl(a["harm"]+a["repair"],n,a["harm_records"]+a["repair_records"])
    raw,k=[difference(v[s+"harm"],v[s+"repair"]) for s in ("S1","S2")]
    contrast=difference(k,raw)
    row=dict(id=i,calibration=label,basis=b,rounds=t)
    predict(row,[p,p],k,v["change"])
    expand(row,"s1",raw)
    expand(row,"contrast",contrast)
    row["order"]="S2>S1" if contrast[0]>0 else "S1>S2" if contrast[1]<0 else "open"
    for s in ("S1","S2"):
        if r[s]["harm_records"]+r[s]["repair_records"]>=100:
            row[s+"_estimate"]=estimates[s]
        else:
            row[s+"_estimate"]=None
    return row,dict(bounds=v,k=estimates["S2"],pred=row["refined_lo"])


def summarize(rows,details):
    avgs=[[mean(r[f"{tag}_error_{side}"] for r in rows) for side in ("lo","hi")]
          for tag in ("old","new")]
    return dict(original=avgs[0],refined=avgs[1],primary=improvement(*avgs),
                internal_mae=[mean(abs(s["k"]-r["geometry"]) for r,s in zip(rows,details)),
                              mean(abs(s["k"]-s["pred"]) for s in details)],
                **{key:Counter(r[key] for r in rows) for key in
                   ("improved","old20","new20","order","dependence") if key in rows[0]})


def main():
    data=journal()
    summary={}
    internal={}
    for name,fn in (("simulation",simulation),("willow",willow)):
        rows,details=zip(*(fn(data,i) for i in range(36)))
        table(name+".csv",rows)
        internal[name]=details
        summary[name]=summarize(rows,details)
    save(ROOT/"components.json",internal)
    save(ROOT/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    main()
