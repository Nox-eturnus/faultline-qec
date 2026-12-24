"""Rate at which raw check readings may flip at random before a memory fails one tenth more often.

Every reading of every check flips independently at a given rate. The same records are decoded with and
without the flips, by the standard decoder, which is not told about them. The experiment covers the
settings with d rounds whose failure rate was measured directly in site_cost, and each setting
has as many shots as give a few hundred to a few thousand clean failures (see size).
Four rates are run everywhere, and higher ones only where these add less than one tenth.

    python -m faultline.experiments.raw_rate {run,check} [--workers N]
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from faultline.io import encode, results
from faultline.syndrome import convert, decode, setup, toggle

ROOT = results("raw_rate")
RATES = (.0005, .001, .002, .004, .008, .016, .032)
FIRST = 4                                               # rates run in every setting
SEED = 0x5241574C
PARTS = 24                                              # independent parts of a setting


def settings():
    """Settings with d rounds and a measured failure rate, with the expected failures per shot."""
    with open(results("readout_line") / "memory_rates.csv", encoding="utf-8-sig") as f:
        return [(r["basis"], int(r["distance"]), int(r["physical_ppm"]), float(r["rate_per_round"]) * int(r["rounds"]))
                for r in csv.DictReader(f) if r["measured"] == "True" and r["distance"] == r["rounds"]]


def size(d, risk):
    """Blocks per part and shots per block. Small codes decode fast and get more clean failures."""
    target = 4000 if d <= 5 else 1000 if d <= 9 else 400
    shots = target / (1 if risk > 1e-4 else 2) / risk / PARTS
    n = int(min(20_000, max(shots, 2_000)))
    return max(1, round(shots / n)), n


def part(b, d, ppm, risk, j, use=range(FIRST)):
    pipe = setup(b, d, 1, ppm)
    blocks, n = size(d, risk)
    out = dict(n=0, clean=0, harm=[0] * len(use), repair=[0] * len(use))
    for k in range(blocks):
        ss = np.random.SeedSequence([SEED, "XZ".index(b), d, ppm, j, k]).spawn(1 + len(RATES))
        meas = pipe.circuit.compile_sampler(seed=int(ss[0].generate_state(1, dtype=np.uint64)[0])).sample(n, bit_packed=True)
        det, obs = convert(pipe, meas)
        clean = decode(pipe, det, obs)
        out["n"] += n
        out["clean"] += int(clean.sum())
        for i, u in enumerate(use):
            rate, rng = RATES[u], np.random.default_rng(ss[1 + u])
            # Uniform subset given the population is exactly an iid Bernoulli field.
            spot = rng.choice(n * pipe.n_syn, rng.binomial(n * pipe.n_syn, rate), replace=False)
            rows, bits = divmod(spot, pipe.n_syn)
            hit, local = np.unique(rows, return_inverse=True)
            changed = meas[hit]
            toggle(changed, local, bits)
            failed = decode(pipe, *convert(pipe, changed))
            out["harm"][i] += int((failed & ~clean[hit]).sum())
            out["repair"][i] += int((clean[hit] & ~failed).sum())
    return out


def path(b, d, ppm):
    return ROOT / "records" / f"{b}-{d:02}-{ppm:04}.json"


def merge(s, r, use):
    return dict(key=s[:3], rates=[RATES[u] for u in use], n=sum(x["n"] for x in r), clean=sum(x["clean"] for x in r),
                harm=np.sum([x["harm"] for x in r], axis=0).tolist(), repair=np.sum([x["repair"] for x in r], axis=0).tolist())


def write(s, record):
    tmp = path(*s[:3]).with_suffix(".tmp")
    tmp.write_bytes(encode(record))
    tmp.replace(path(*s[:3]))
    print(*s[:3], record["rates"][-1], record["clean"], record["harm"], record["repair"], flush=True)


def short(record):
    """True if the highest rate run so far adds less than one tenth."""
    return record["harm"][-1] - record["repair"][-1] < record["clean"] / 10 and len(record["rates"]) < len(RATES)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("run", "check"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    (ROOT / "records").mkdir(parents=True, exist_ok=True)
    todo = [s for s in settings() if not path(*s[:3]).exists()]
    if a.arm == "check":
        print(len(settings()) - len(todo), "of", len(settings()), "settings")
        return
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(part, *s, j): s for s in todo for j in range(PARTS)}
        done = {}
        for f in as_completed(jobs):
            s = jobs[f]
            done.setdefault(s, []).append(f.result())
            if len(done[s]) == PARTS:
                write(s, merge(s, done.pop(s), range(FIRST)))
        for s in settings():
            record = json.loads(path(*s[:3]).read_bytes())
            while short(record):
                use = [len(record["rates"])]
                more = merge(s, list(pool.map(part, *zip(*[(*s, j, use) for j in range(PARTS)]))), use)
                assert (more["n"], more["clean"]) == (record["n"], record["clean"])
                for k in ("rates", "harm", "repair"):
                    record[k] += more[k]
                write(s, record)


if __name__ == "__main__":
    main()
