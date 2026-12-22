"""Suppression retained under raw-reading noise, tolerable detection-event flip rates for every
setting, the distance-21 limits and the qubit cost of the chosen distances."""
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import log10, sqrt
from pathlib import Path

from scipy.special import betaincinv
from faultline.experiments.suppression import ROOT, JOBS
from faultline.io import results, digest, save


def read(path):
    return json.loads(Path(path).read_bytes())


def table(name, rows):
    rows = list(rows)
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@lru_cache(None)
def exact(k,n,tail):
    return (0. if k<100 else float(betaincinv(k,n-k+1,tail)),
            1. if k==n else float(betaincinv(k+1,n-k,1-tail)))


def relative(clean,h,r):
    a,b = h[0]-r[1],h[1]-r[0]
    assert clean[0]>0
    ratios = [1+x/y for x in (a,b) for y in clean]
    return min(ratios),max(ratios)


def suppression(x,y,steps):
    return [(x[0]/y[1])**(1/steps),(x[1]/y[0])**(1/steps)]


def evaluate():
    a = read(results("site_cost")/"summary.json")
    data = [json.loads(line) for line in (ROOT/"records"/"suppression.jsonl").read_bytes().splitlines()]
    assert [v["job"] for v in data]==list(map(list,JOBS))
    totals = defaultdict(Counter)
    for v in data:
        p = v["injected"]
        totals[tuple(v["job"][:2])].update(n=p["n"],clean=v["clean"]["k"],injected=p["k"],
            harm=p["harm"],repair=p["repair"],flips=v["flips"],changed=v["changed"])
    audit, rates, retained = [], {}, []
    for (b,d),v in totals.items():
        n = v["n"]
        bounds = {f:exact(v[f],n,.025/48) for f in ("clean","injected","harm","repair")}
        rel = relative(bounds["clean"],bounds["harm"],bounds["repair"])
        audit.append(dict(basis=b,d=d,counts=v,bounds=bounds,relative=rel,
                          signed=[bounds["harm"][0]-bounds["repair"][1],
                                  bounds["harm"][1]-bounds["repair"][0]]))
        rates[b,d] = (bounds["clean"],bounds["injected"],rel)
    save(ROOT/"suppression_counts.json",audit)
    for b in "XZ":
        for left,right in [(3,7),(3,5),(5,7)]:
            row = dict(basis=b,start=left,end=right)
            for label,x,y in zip(("clean","injected","retained"),rates[b,left],rates[b,right]):
                lo,hi = suppression(x,y,(right-left)//2)
                row[label+"_lo"],row[label+"_hi"] = lo,hi
            row.update(loss_min=1-hi,loss_max=1-lo,
                       suppression="support" if lo>.9 else "contradiction" if hi<=.9 else "open")
            retained.append(row)
    table("raw_noise_suppression.csv",retained)
    s2 = []
    for v in a["absolute"]:
        b,d,m,p = v["key"]
        _,kl,ku = v["det"]
        lo,hi = [1e-12/((d*d-1)*k) for k in (ku,kl)]
        s2.append(dict(basis=b,d=d,m=m,ppm=p,k_lo=kl,k_hi=ku,
                       eps_lo=lo,eps_hi=hi,tenth_lo=lo/10,tenth_hi=hi/10,
                       gap_lo=log10(.0001/hi),gap_hi=log10(.0001/lo),
                       near="inside" if lo>=1e-16 and hi<=1e-14 else
                            "outside" if lo>1e-14 or hi<1e-16 else "open"))
    table("event_bit_rate_limits.csv",s2)
    result = []
    for x in s2:
        if (x["d"],x["ppm"],x["m"])!=(21,2000,1):
            continue
        y = next(v for v in retained if v["basis"]==x["basis"] and v["end"]-v["start"]==4)
        verdict = ("support" if x["near"]=="inside" and x["gap_lo"]>=6 and y["suppression"]=="support"
                   else "contradiction" if x["near"]=="outside" or x["gap_hi"]<6 or
                   y["suppression"]=="contradiction" else "open")
        result.append(dict(**x,**{k:v for k,v in y.items() if k!="basis"},decision=verdict))
    table("distance21_limits.csv",result)
    print(result)
    return a


def qubits(d):
    return 2*d*d-1


def costs(a):
    sets = {tuple(v["key"]):v["interior_optimum"]["obs_set"] for v in a["curves"]}
    for v in a["curves"]:
        b,m,p,e = v["key"]
        old = sets[b,m,p,5]
        new = v["interior_optimum"]["obs_set"]
        changes = [qubits(y)-qubits(x) for x in old for y in new] if e!=5 else [0]
        pred = v["grid_choice"]["pred_set"]
        errors = [qubits(y)-qubits(x) for x in new for y in pred]
        yield dict(basis=b,m=m,ppm=p,S2_ppm=e,admissible_d=" ".join(map(str,new)),
                   qubits_min=qubits(min(new)),qubits_max=qubits(max(new)),
                   delta_vs_5ppm_min=min(changes),delta_vs_5ppm_max=max(changes),
                   predicted_minus_observed_min=min(errors),predicted_minus_observed_max=max(errors),
                   grid_choice_decision=v["grid_choice"]["decision"],
                   interior_optimum_decision=v["interior_optimum"]["decision"])


if __name__=="__main__":
    table("qubit_overhead.csv",costs(evaluate()))
