"""Deterministic consequence of the encoding: the cost of the spanning-tree encoding differs from a
raw-reading flip by at most 1/(2R). Uses existing intervals and per-position Willow counts only."""
from types import SimpleNamespace
from zipfile import ZipFile
import csv
import json
import hashlib
import stim
import numpy as np

from faultline.experiments.boundary_geometry import ROOT,HW,ARCHIVE,digest,save
from faultline.io import results
from faultline.detector_models import raw_supports
from faultline.encoding import DetectorCodec
from faultline.analysis.boundary_geometry import table


def load(name):
    return json.loads((ROOT/name).read_bytes())


def circuit(z,label,b,t):
    path=f"{ARCHIVE.stem}/surface_code_{label}/{b}/r{t:03d}/circuit_ideal.stim"
    return stim.Circuit(z.read(path).decode())


def layout(c):
    n=c.num_detectors
    cols=raw_supports(SimpleNamespace(circuit=c,n_syn=n))
    codec=DetectorCodec(cols,n)
    chosen,extra=codec.selected,codec.extra
    assert len(set(chosen))==len(chosen)==n-12 and len(extra)==12
    assert not set(tuple(x) for x in cols).intersection({(i,) for i in extra})
    assert codec.columns==[cols[i] for i in chosen]+[[i] for i in extra]
    # No reference-label response to any eligible raw bit.
    mat=np.eye(n+25,dtype=bool)[:n]
    a=c.compile_m2d_converter().convert(measurements=np.vstack((mat,mat[0]&False)),append_observables=True)
    assert not (a[:-1,-1]^a[-1,-1]).any()
    return chosen,extra


def main():
    old=json.loads((results("willow")/"site_cost_counts.json").read_bytes())
    with (ROOT/"willow.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    census=[]
    bounds=[]
    with ZipFile(ARCHIVE) as z:
        for raw,unit in zip(old[::2],old[1::2]):
            label,b=raw["calibration"],raw["basis"]
            assert unit["basis"]==b and unit["calibration"]==label
            chosen,extra=layout(circuit(z,label,b,10))
            def signed(rec,ids):
                return sum(rec["per_position"][j][0]-rec["per_position"][j][1] for j in ids)
            total=signed(raw,chosen)+signed(unit,extra)
            assert abs(total-signed(raw,range(240)))<=120000
            # Secondary check using the discarded columns instead.
            removed=sorted(set(range(240))-set(chosen))
            assert total==raw["harm"]-raw["repair"]-signed(raw,removed)+signed(unit,extra)
            census.append(dict(calibration=label,basis=b,raw=raw["signed"],direct=unit["signed"],
                               constructed=total/2400000,removed=removed,extra=extra))
        for (label,b,t),r in zip(HW,rows,strict=True):
            chosen,extra=layout(circuit(z,label,b,t))
            assert (r["calibration"],r["basis"],int(r["rounds"]))==(label,b,t)
            penalty=len(extra)/(24*t)
            hi=float(r["s1_hi"])+penalty
            gain=float(r["s2_lo"])-hi
            assert abs(float(r["contrast_lo"])-.5/t-gain)<1e-14
            assert gain>0
            bounds.append(dict(id=r["id"],calibration=label,basis=b,rounds=t,raw_columns=len(chosen),
                             extra_columns=len(extra),allowed_difference=penalty,
                             constructed_lo=float(r["s1_lo"])-penalty,constructed_hi=hi,
                             direct_lo=r["s2_lo"],direct_minus_constructed_lo=gain))
    table("constructed_encoding_bound.csv",bounds)
    summary=dict(census=census,min_gain=min(r["direct_minus_constructed_lo"] for r in bounds),
        max_100=max(r["constructed_hi"] for r in bounds if r["rounds"]==100),
        sha256=digest(ROOT/"constructed_encoding_bound.csv"))
    save(ROOT/"constructed_encoding_bound.json",summary)
    print(summary)


if __name__=="__main__":
    main()
