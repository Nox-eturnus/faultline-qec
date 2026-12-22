"""Paired risks per code, decoder and site, the weak rank orders they allow under simultaneous
bounds, and Spearman envelopes between decoders. Writes summary, outcomes, rankings and
rank_correlations."""
from functools import lru_cache
from itertools import combinations,product
from collections import defaultdict,Counter
import json
import csv
import numpy as np
from scipy.stats import beta,rankdata
from faultline.experiments.cross_code import ROOT,grid,file,validate,save,N

TAIL=.05/4000
VARIANTS={"primary":["S1","S2","S3","S5","S6"],"interfaces":["S1","S2","S3","S6"],
          "formats":["S1","S2","sparse","rle","S6"],"reject":["S1","S2","S3","S5","S6"]}
DECODERS=("matching","UF","colour","bicycle","toric")


def bounds(k,n):
    lo=0. if k<100 else float(beta.ppf(TAIL,k,n-k+1))
    hi=1. if k==n else float(beta.isf(TAIL,k+1,n-k))
    return lo,hi


def wilson(k,n):
    z=1.959963984540054
    a=k+z*z/2
    b=z*np.sqrt(k*(1-k/n)+z*z/4)
    return [0. if k<100 else float((a-b)/(n+z*z)),min(1.,float((a+b)/(n+z*z)))]


def risk(r,prefix):
    h,u,n=r[prefix+"harm"],r[prefix+"repair"],r["n"]
    a,b=bounds(h,n)
    c,d=bounds(u,n)
    return [(h-u)/n,a-d,b-c]


@lru_cache(None)
def orders(n):
    choices=np.array([a for a in product(range(n),repeat=n)
                      if max(a)>0 and set(a)==set(range(max(a)+1))])
    ranks=rankdata(choices,axis=1)
    x=ranks-ranks.mean(1,keepdims=True)
    return choices,x/np.linalg.norm(x,axis=1,keepdims=True)


def possibilities(values,tie):
    # In increasing rank order each group must fit a common value and
    # exceed every subsequent group's lower limit strictly.
    choices,_=orders(len(values))
    ok=np.ones(len(choices),bool)
    for i,j in combinations(range(len(values)),2):
        for a,b in [(i,j),(j,i)]:
            if values[a][2]<values[b][1]:
                ok&=choices[:,a]>choices[:,b]
            elif values[a][2]==values[b][1]:
                ok&=choices[:,a]>=choices[:,b]
    if tie:
        ok&=choices[:,1]==choices[:,3]
    assert ok.any()
    return np.where(ok)[0]


def mix(fields,names,weight):
    return np.average([fields[k] for k in names],axis=0,weights=weight).tolist()


def sites(decoder,data,prefix):
    values={k:v[prefix] for k,v in data.items()}
    values["S3"]=mix(values,["sparse","rle"],[1,1])
    if decoder=="UF":
        names=[k for k in data if k.startswith(("parity","growth","root","boundary"))]
        values["S5"]=mix(values,names,[data[k]["bits"] for k in names])
    elif decoder=="bicycle":
        values["S5"]=mix(values,["v2c","c2v"],[1,1])
    else:
        values["S5"]=values["S2"]
    return values


def write(name,rows):
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyse():
    h=validate()
    totals=defaultdict(Counter)
    for key in grid():
        kind,d,p,b=key
        r=json.loads(file(key).read_bytes())
        assert r["config"]==h and r["key"]==list(key)
        for tag,row in r["rows"].items():
            who,field=tag.split("/")
            totals[who,d,p,field].update({k:v for k,v in row.items() if k!="sha256"})
    assert len(totals)*4<=2000
    settings=defaultdict(dict)
    fields=[]
    fate=[]
    for (who,d,p,name),r in totals.items():
        stats=dict(decoder=who,size=d,ppm=p,field=name,**r)
        stats["normal"]=risk(r,"")
        stats["reject"]=risk(r,"reject_")
        stats["wilson"]={}
        for k,u in r.items():
            if k in ("bits","n"):
                continue
            lo,hi=wilson(u,r["n"])
            stats["wilson"][k]=[lo,hi]
            fate.append(dict(decoder=who,size=d,ppm=p,field=name,event=k,n=r["n"],
                       estimate="" if u<100 else u/r["n"],lower="" if u<100 else lo,upper=hi))
        fields.append(stats)
        settings[d in (7,144),p,who][name]=stats
    save(ROOT/"summary.json",fields)
    write("outcomes.csv",fate)
    ranks=[]
    pairs=[]
    for tier,p in product((False,True),(5000,20000)):
        for variant,names in VARIANTS.items():
            vec={}
            for who in DECODERS:
                data=settings[tier,p,who]
                vals=sites(who,data,"reject" if variant=="reject" else "normal")
                v=np.array([vals[name] for name in names])
                tie="S5" in names and who in ("matching","toric","colour")
                ids=possibilities(v,tie)
                choices,unit=orders(len(v))
                point=rankdata(-v[:,0])
                constant=v[:,1].max()<=v[:,2].min()
                vec[who]=(point,unit[ids],constant)
                plausible=rankdata(choices[ids],axis=1)
                for i,name in enumerate(names):
                    ranks.append(dict(tier=int(tier),ppm=p,variant=variant,decoder=who,
                        size=data["S1"]["size"],site=name,estimate=v[i,0],lower=v[i,1],
                        upper=v[i,2],rank=point[i],best=plausible[:,i].min(),
                        worst=plausible[:,i].max(),orders=len(ids)))
            for a,b in combinations(DECODERS,2):
                x,u,cu=vec[a]
                y,v,cv=vec[b]
                rho=np.clip(u@v.T,-1,1)
                lo,hi=round(float(rho.min()),12),round(float(rho.max()),12)
                decision="unresolved" if cu or cv else (
                    "support" if lo>=.8 else "contradiction" if hi<.8 else "unresolved")
                pairs.append(dict(tier=int(tier),ppm=p,variant=variant,a=a,b=b,
                    vote=int(variant=="primary" and "toric" not in (a,b)),
                    rho=round(float(np.corrcoef(x,y)[0,1]),12),lower=lo,upper=hi,decision=decision))
    write("rankings.csv",ranks)
    write("rank_correlations.csv",pairs)
    print(Counter(row["decision"] for row in pairs if row["vote"]))


if __name__=="__main__":
    analyse()
