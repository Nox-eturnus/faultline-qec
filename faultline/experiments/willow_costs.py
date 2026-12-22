"""Raw-reading and detection-event flips applied offline to Google's public Willow surface-code
records (ten-cycle runs). The archive is read in place; nothing is extracted."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import stim
import pymatching

from faultline.io import results, digest, save, read, willow_archive

ARCHIVE = willow_archive()
ROOT = results("willow")
LABELS = ("traditional_calibration","reinforcement_learning")
CASES = [(x,b) for x in LABELS for b in "XZ"]


def check_archive():
    """The public archive (Zenodo record 17566522) must match the version analysed."""
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest()=="31de3a1130689afddc384e59fec4d1bd"


def table(name, rows):
    import csv
    rows = list(rows)
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs(case):
    label,b = case
    prefix = f"{ARCHIVE.stem}/surface_code_{label}/{b}/r010/"
    with ZipFile(ARCHIVE) as z:
        def raw(name):
            return z.read(prefix+name)
        def bits(name):
            return np.frombuffer(raw(name+".b8"),np.uint8).reshape(10000,-1)
        meta = json.loads(raw("metadata.json"))
        assert (meta["rounds"],meta["shots"],meta["basis"])==(10,10000,b)
        c = stim.Circuit(raw("circuit_ideal.stim").decode())
        dem = stim.DetectorErrorModel(raw(
            "decoding_results/correlated_matching_decoder_with_si1000_prior/error_model.dem").decode())
        assert (c.num_measurements,c.num_detectors,c.num_sweep_bits,c.num_observables)==(265,240,25,1)
        assert [len(op.targets_copy()) for op in c.flattened() if op.name=="M"]==[24]*10+[25]
        return (c.compile_m2d_converter(),pymatching.Matching.from_detector_error_model(dem),
                bits("measurements"),bits("sweep_bits"),bits("detection_events"),bits("obs_flips_actual"))


def score(job):
    case,start = job
    conv,model,meas,sweep,det,obs = inputs(case)
    def convert(m):
        return conv.convert(measurements=m,sweep_bits=sweep,bit_packed=True,separate_observables=True)
    def fail(x):
        return model.decode_batch(x,bit_packed_shots=True)[:,0]!=obs[:,0]
    z,t = convert(meas)
    assert np.array_equal(z,det) and np.array_equal(t,obs)
    clean = fail(det)
    out = []
    for j in range(start,start+40):
        a = meas.copy()
        a[:,j//8] ^= 1<<(j%8)
        x,truth = convert(a)
        assert np.array_equal(truth,obs)
        delta = x^det
        assert np.all(delta==delta[0]) and np.bitwise_count(delta[0]).sum() in (1,2)
        y = det.copy()
        y[:,j//8] ^= 1<<(j%8)
        out.append([fail(x),fail(y)])
    return clean,np.array(out)


def main():
    check_archive()
    ROOT.mkdir(parents=True,exist_ok=True)
    rows,counts = [],[]
    with ProcessPoolExecutor(8) as pool:
        for case in CASES:
            chunks = list(pool.map(score,[(case,i) for i in range(0,240,40)]))
            clean = chunks[0][0]
            assert all(np.array_equal(clean,q) for q,_ in chunks)
            outcomes = np.concatenate([m for _,m in chunks])
            for site,f in zip(("S1","S2"),outcomes.transpose(1,0,2)):
                h,r = f & ~clean,~f & clean
                discordant = int((h|r).any(axis=0).sum())
                assert discordant>=100 and clean.sum()>=100
                rows.append(dict(calibration=case[0],basis=case[1],site=site,shots=len(clean),
                                 positions=len(f),clean_risk=clean.mean(),signed=(h.sum()-float(r.sum()))/f.size))
                counts.append(dict(**rows[-1],harm=int(h.sum()),repair=int(r.sum()),changed_shots=discordant,
                              sha256=hashlib.sha256(np.packbits(f)).hexdigest(),
                              per_position=np.stack((h.sum(axis=1),r.sum(axis=1)),axis=1).tolist()))
            print(rows[-2:],flush=True)
    table("site_cost.csv",rows)
    save(ROOT/"site_cost_counts.json",counts)


if __name__=="__main__":
    main()
