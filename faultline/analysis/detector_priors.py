"""What an event-bit prior buys and costs: paired gain per flip, a test for a threefold gain, the
clean-shot cost, the net effect at the assumed error rate and how the residual cost grows with
distance. Writes summary and decisions."""
from collections import Counter
import csv
import json
import math
from functools import lru_cache

import faultline.experiments.detector_priors as run
import numpy as np
from scipy.stats import beta
from faultline.pipeline import wilson

TAIL = .05 / (2*4000)


@lru_cache(None)
def component(k, n):
    if not 0 <= k <= n:
        raise ValueError("Invalid count")
    return dict(k=k, n=n, upper_only=k<100, wilson=wilson(k,n),
                lo=0 if k<100 else beta.ppf(TAIL,k,n-k+1),
                hi=1 if k==n else beta.isf(TAIL,k+1,n-k))


def difference(pair, n):
    a,b = (component(k,n) for k in pair)
    return dict(harm=a,repair=b,value=(a['k']-b['k'])/n,
                lo=a['lo']-b['hi'],hi=a['hi']-b['lo'])


def decision(lo,hi):
    if lo>=0:
        return 'supported'
    return 'contradicted' if hi<0 else 'unresolved'


def gain(u,a,factor):
    lo,hi = u['lo']-factor*a['hi'],u['hi']-factor*a['lo']
    return dict(lo=lo,hi=hi,value=u['value']-factor*a['value'],
                decision=decision(lo,hi) if u['lo']>0 else 'unresolved')


def scaling(first,last):
    def slope(x,y):
        return math.log(y/x)/math.log(21/9)
    if min(first['lo'],last['lo'])<=0:
        return dict(decision='unresolved')
    lo = slope(first['hi'],last['lo'])
    hi = slope(first['lo'],last['hi'])
    return dict(lo=lo,hi=hi,value=slope(first['value'],last['value']),
                decision='linear' if hi<1.5 else 'quadratic' if lo>1.5 else 'unresolved')


def analyze(obj):
    b,d,m,p,n = obj['cell']
    blocks = list(obj['blocks'].values())
    def total(items,field):
        return np.sum([x[field] for x in items],axis=0).tolist()
    plain = difference(total(blocks,'single'),n)
    layers = total(blocks,'layers')
    for index,rate in enumerate(run.RATES):
        rows = [x['rates'][index] for x in blocks]
        pairs = {k:difference(total(rows,k),n) for k in ['cost','single','net']}
        aware = pairs['single']
        floor = {key:(d*d-1)*aware[key] for key in ['value','lo','hi']}
        diagnostics = {key:total(rows,key) for key in
            ['flips','dirty','plain_excess','aware_excess','harm','repair']}
        # Use Wilson limits only for descriptive marginal risks.
        for field,items,key in [('plain_clean',blocks,'clean'),('aware_clean',rows,'clean'),
                                ('plain_rate',rows,'plain_rate'),('aware_rate',rows,'aware_rate')]:
            k = total(items,key)
            diagnostics[field] = dict(k=k, n=n, wilson=wilson(k,n), upper_only=k<100)
        net = pairs['net']
        yield dict(key=[b,d,m,p,rate], plain=plain, **pairs, gain=gain(plain,aware,1),
                   threefold=gain(plain,aware,3), floor=floor, layers=layers,
                   diagnostics=diagnostics, net_effect='better' if net['hi']<0 else
                   'worse' if net['lo']>0 else 'unresolved')


def main():
    plan, stamp = run.load_config()
    rows, floors = [], {}
    for i,c in enumerate(plan['cells']):
        path,obj,pending = run.inspect_cell(i,c,stamp)
        if pending:
            raise ValueError(f"Incomplete cell {i}")
        for r in analyze(obj):
            b,d,m,p,e = r['key']
            rows.append(r)
            floors.setdefault((b,m,p,e),{})[d] = r['floor']
    slopes = [dict(key=key,**scaling(xs[9],xs[21])) for key,xs in floors.items()]
    summary = {key:Counter(x[key]['decision'] for x in rows) for key in ('gain','threefold')}
    summary['net'] = Counter(x['net_effect'] for x in rows)
    summary['scaling'] = Counter(x['decision'] for x in slopes)
    summary['negative'] = {key:sum(x[key]['value']<0 for x in rows) for key in ('plain','single')}
    summary['all_rates_worse'] = sum(all(x['net_effect']=='worse' for x in rows[i:i+3])
                                     for i in range(0,len(rows),3))
    print(json.dumps(summary,indent=2))
    run.save(run.ROOT/'summary.json',dict(config=stamp, rows=rows, slopes=slopes, summary=summary))
    growth = {tuple(x['key']):x['decision'] for x in slopes}
    with (run.ROOT/'decisions.csv').open('w',newline='',encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['basis','distance','round_multiplier','physical_ppm','prior_ppm',
                    'gain','threefold','clean_cost','net_risk','slope_d9_to_21'])
        for r in rows:
            b,d,m,p,e = r['key']
            cost = r['cost']
            effect = 'higher' if cost['lo']>0 else 'lower' if cost['hi']<0 else 'unresolved'
            w.writerow([b,d,m,p,e,r['gain']['decision'],r['threefold']['decision'],effect,
                        r['net_effect'],growth[b,m,p,e]])


if __name__ == '__main__':
    main()
