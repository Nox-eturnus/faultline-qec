"""Cost of a flip on the edge and middle lines, the memory's own failure rate, and the flip rates at
which the classical bits add one tenth to it.

surface.csv        counts on every line in the 100 simulated settings, with bounds on lines 1 and (d + 1)/2
willow.csv         the same two lines on Willow records of 10 to 100 cycles
memory_rates.csv   clean failure rate per round in the 200 settings, measured or extrapolated in the distance
rate_limits.csv    largest flip rates per bit for the allowed share, and what a link at 1e-12 adds
"""
import csv
import gzip
import json
from collections import defaultdict
from math import sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaincinv, rel_entr

from faultline.experiments.readout_line import CELLS, ROOT, SITES, surface_path
from faultline.io import read, results

SHARE = .1                                              # allowed part of the memory's own failures
LINK = 1e-12                                            # reference bit error ratio of high-speed links
FIRST = 5                                               # smallest distance used in the fits
TAIL = .05 / (2 * 100 * len(SITES) * 2 * 2)             # settings, sites, two lines, harm and repair
HW_TAIL = .05 / (2 * 40 * 2 * 2)                        # sets, two lines, harm and repair


def table(name, rows):
    rows = list(rows)
    with (ROOT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def load(path):
    with open(results("site_cost") / path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def exact(k, n, tail=TAIL):
    return (0. if k == 0 else float(betaincinv(k, n - k + 1, tail)),
            1. if k == n else float(betaincinv(k + 1, n - k, 1 - tail)))


def kl(k, n):
    """Bound on the mean of independent outcomes that need not share one probability."""
    x = k / n
    def f(p):
        return rel_entr(x, p) + rel_entr(1 - x, 1 - p) + np.log(HW_TAIL) / n
    return 0. if k == 0 else brentq(f, 1e-300, x), 1. if k == n else brentq(f, x, 1 - 1e-16)


def signed(harm, repair, n, bound):
    a, b = bound(harm, n), bound(repair, n)
    return dict(excess=(harm - repair) / n, lo=a[0] - b[1], hi=a[1] - b[0])


def surface():
    for i in CELLS:
        r = json.loads(gzip.decompress(surface_path(i).read_bytes()))
        b, d, m, ppm = r["key"]
        for s in SITES:
            for j, (h, u) in enumerate(zip(r["sites"][s]["harm"], r["sites"][s]["repair"]), 1):
                name = {1: "edge", (d + 1) // 2: "middle"}.get(j, "")
                row = dict(basis=b, distance=d, rounds=d * m, physical_ppm=ppm, site=s, line=j, name=name,
                           n=r["n"], clean=r["clean"], harm=h, repair=u)
                yield row | (signed(h, u, r["n"], exact) if name else dict(excess=(h - u) / r["n"], lo="", hi=""))


def willow():
    """Longer sets from the replay, and the ten-cycle sets from the stored counts of every position."""
    sets = [read(p) for p in sorted((ROOT / "records").glob("willow-*.json"))]
    assert len(sets) == 36
    from faultline.experiments import willow_costs as short
    from faultline.experiments.readout_line import gaps
    import stim
    from zipfile import ZipFile
    for r in read(results("willow") / "site_cost_counts.json"):
        if r["site"] != "S2":
            continue
        with ZipFile(short.ARCHIVE) as z:
            c = stim.Circuit(z.read(f"{short.ARCHIVE.stem}/surface_code_{r['calibration']}/{r['basis']}/r010/"
                                    "circuit_ideal.stim").decode())
        d, column = gaps(c)
        clean = round(r["clean_risk"] * r["shots"])
        harm, repair = np.zeros(d, int), np.zeros(d, int)
        for (h, u), g in zip(r["per_position"], column):
            for j in range(1, d + 1):                   # beyond its column a flip reverses the outcome of all records
                turned = 1 <= g < j
                harm[j - 1] += r["shots"] - clean - h if turned else h
                repair[j - 1] += clean - u if turned else u
        sets.append(dict(calibration=r["calibration"], basis=r["basis"], rounds=10, n=r["shots"] * len(column),
                         clean=clean, harm=harm.tolist(), repair=repair.tolist()))
    for r in sorted(sets, key=lambda r: (r["calibration"], r["basis"], r["rounds"])):
        row = dict(calibration=r["calibration"], basis=r["basis"], rounds=r["rounds"], n=r["n"], clean=r["clean"])
        for name, j in (("edge", 0), ("middle", 2)):
            h, u = r["harm"][j], r["repair"][j]
            v = signed(h, u, r["n"], kl) if r["rounds"] > 10 else dict(excess=(h - u) / r["n"], lo="", hi="")
            row |= {name + "_harm": h, name + "_repair": u} | {f"{name}_{k}": x for k, x in v.items()}
        yield row


def memory():
    """Pool all clean runs. Where fewer than 100 failures were seen, extrapolate log-linearly in d.

    One slope per noise level and one intercept per basis and duration are fitted by maximum likelihood
    to the Poisson counts at distances from FIRST upward, zeros included."""
    pool = defaultdict(lambda: [0, 0])
    for r in load("paired_counts.csv"):
        if r["condition"] == "clean" and r["experiment"] in ("single", "baseline", "validation"):
            t = pool[int(r["physical_ppm"]), r["basis"], int(r["round_multiplier"]), int(r["distance"])]
            t[0] += int(r["k"])
            t[1] += int(r["n"])
    groups = [(b, m) for b in "XZ" for m in (1, 3)]
    fits = {}
    for ppm in sorted({k[0] for k in pool}):
        keys = [k for k in sorted(pool) if k[0] == ppm and k[3] >= FIRST]
        x = np.array([[*(float(k[1:3] == g) for g in groups), k[3] - FIRST] for k in keys])
        seen = np.array([pool[k][0] for k in keys], float)
        size = np.array([pool[k][1] * k[3] * k[2] for k in keys], float)
        t = np.r_[np.full(4, np.log((seen[size > 0][0] + 1) / size[0])), -1.]
        def cost(t):
            return (size * np.exp(x @ t) - seen * (x @ t)).sum()
        for _ in range(200):
            mean = size * np.exp(x @ t)
            step = np.linalg.solve(x.T @ (mean[:, None] * x), x.T @ (mean - seen))
            scale = 1.
            while not cost(t - scale * step) <= cost(t) and scale > 1e-9:
                scale /= 2
            t = t - scale * step
            if abs(step).max() < 1e-11:
                break
        fits[ppm] = dict(zip(groups, t[:4])), t[4]
    for (ppm, b, m, d), (k, n) in sorted(pool.items()):
        start, slope = fits[ppm]
        fit = float(np.exp(start[b, m] + slope * (d - FIRST)))
        measured = k >= 100
        yield dict(basis=b, distance=d, rounds=d * m, physical_ppm=ppm, n=n, k=k,
                   measured=measured, rate_per_round=k / n / (d * m) if measured else fit, fitted_per_round=fit,
                   factor_per_step=float(np.exp(-2 * slope)))


def limits(own, lines):
    middle = {(r["basis"], r["distance"], r["rounds"], r["physical_ppm"]): r for r in lines
              if r["site"] == "S2" and r["name"] == "middle"}
    known = {(r["basis"], int(r["distance"]), int(r["distance"]) * int(r["round_multiplier"]), int(r["physical_ppm"])): r
             for r in load("raw_and_event_bounds.csv")}
    for r in own:
        key = tuple(r[k] for k in ("basis", "distance", "rounds", "physical_ppm"))
        d, bits, p = r["distance"], r["distance"] ** 2 - 1, r["rate_per_round"]
        e, mid = known[key], middle.get(key)
        w = bits * r["rounds"] + 1                      # one parity bit per record, any double flip counted as a failure
        row = dict(basis=key[0], distance=d, rounds=key[2], physical_ppm=key[3], measured=r["measured"], rate_per_round=p,
                   raw=SHARE * p / (bits * float(e["raw_hi"])), edge=SHARE * p / (bits * float(e["event_hi"])),
                   middle=SHARE * p / (bits * mid["hi"]) if mid else "",
                   parity=sqrt(2 * SHARE * p * r["rounds"] / (w * (w - 1))),
                   link_edge=LINK * bits * float(e["event_excess"]) / p,
                   link_middle=LINK * bits * mid["excess"] / p if mid else "")
        yield row


def main():
    lines = table("surface.csv", surface())
    own = table("memory_rates.csv", memory())
    table("rate_limits.csv", limits(own, lines))
    if (results("willow") / "site_cost_counts.json").exists():
        from faultline.io import willow_archive
        if willow_archive().exists():
            table("willow.csv", willow())


if __name__ == "__main__":
    main()
