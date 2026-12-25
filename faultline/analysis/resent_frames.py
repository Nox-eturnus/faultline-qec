"""Links at equal flip rates when frames that cannot be valid are sent again.

links.csv               failures added per unit flip rate (bits sent times the cost of a flip) by plain events and by the
                        address list, in 200 settings on the edge line and 100 on the middle line. In the run-length
                        format every single flip gives an invalid frame, so its cost is zero.
codes.csv               cost of a flip on the address list in the other codes, decoded as received and sent again
rank_correlations.csv   the comparisons of cross_code between decoder families, repeated with invalid frames sent again
                        and without the runs in which the union-find decoder stops
"""
import json
from collections import defaultdict
from itertools import combinations, product

import numpy as np

from faultline.analysis import cross_code as cc
from faultline.analysis import stopped_runs
from faultline.analysis.fault_budget import exact, load, records, table
from faultline.io import results

TAIL = .05 / (300 * 2 * 2 * 2)                          # settings and lines, two links, harm and repair, two sides


def signed(harm, repair, n):
    a, b = exact(harm, n, TAIL), exact(repair, n, TAIL)
    return np.array([(harm - repair) / n, a[0] - b[1], a[1] - b[0]])


def events():
    out = {}
    for r in load("site_cost", "paired_counts.csv"):
        if r["experiment"] == "single" and r["condition"] == "S2":
            out["edge", r["basis"], int(r["distance"]), int(r["round_multiplier"]), int(r["physical_ppm"])] = [int(r[k]) for k in ("harm", "repair", "n")]
    for r in load("readout_line", "surface.csv"):
        if r["site"] == "S2" and r["name"] == "middle":
            out["middle", r["basis"], int(r["distance"]), 1, int(r["physical_ppm"])] = [int(r[k]) for k in ("harm", "repair", "n")]
    return out


def links():
    plain = events()
    for r in records("resent_frames", "surface-*.json"):
        b, d, m, ppm = r["key"]
        for line in ("edge", "middle"):
            if line + "_harm" in r:
                size = r["bits"] / r["n"]
                own, x = signed(r[line + "_harm"], r[line + "_repair"], r["n"]), (d * d - 1) * d * m * signed(*plain[line, b, d, m, ppm])
                y = size * own
                yield dict(line=line, basis=b, distance=d, rounds=d * m, physical_ppm=ppm, n=r["n"], harm=r[line + "_harm"], repair=r[line + "_repair"],
                           invalid=r["invalid"], bits_sent=size, **dict(zip(("address_cost", "address_cost_lo", "address_cost_hi"), own)),
                           **dict(zip(("events", "events_lo", "events_hi"), x)), **dict(zip(("address", "address_lo", "address_hi"), y)),
                           fewer="address list" if y[2] < x[1] else "events" if x[2] < y[1] else "open")


def codes():
    for r in records("resent_frames", "codes-*.json"):
        for name, c in r["decoders"].items():
            row = dict(code=r["code"], decoder=name, size=r["size"], physical_ppm=r["physical_ppm"], **c)
            for tag, prefix in (("decoded", ""), ("sent_again", "kept_")):
                row |= dict(zip((tag, tag + "_lo", tag + "_hi"), cc.risk(c, prefix)))
            yield row


def correlations(again):
    """Rank correlations of the primary sites, as in cross_code, with the replaced costs."""
    kept = {(r["decoder"], r["size"], r["physical_ppm"]): [r["sent_again"], r["sent_again_lo"], r["sent_again_hi"]] for r in again}
    run = {(r["distance"], r["physical_ppm"], r["register"]): [r["finished"], r["finished_lo"], r["finished_hi"]]
           for r in stopped_runs.planes() if r["arm"] == "codes"}
    settings = defaultdict(dict)
    for r in json.loads((results("cross_code") / "summary.json").read_bytes()):
        who, d, p, name = r["decoder"], r["size"], r["ppm"], r["field"]
        value = r["normal"]
        if name == "rle":
            assert r["malformed"] == r["n"]
            value = [0., 0., 0.]
        elif name == "sparse":
            value = kept[who, d, p]
        elif who == "UF" and (d, p, name) in run:
            value = run[d, p, name]
        settings[d in (7, 144), p, who][name] = r | dict(normal=value)
    names = cc.VARIANTS["primary"]
    for tier, p in product((False, True), (5000, 20000)):
        ranks, orders = {}, []
        for who in cc.DECODERS:
            values = cc.sites(who, settings[tier, p, who], "normal")
            v = np.array([values[k] for k in names])
            found = cc.possibilities(v, who in ("matching", "toric", "colour"))
            ranks[who] = cc.orders(len(v))[1][found], v[:, 1].max() <= v[:, 2].min()
            orders.append(dict(kind="order", tier=int(tier), ppm=p, a=who, b="", lower="", upper="",
                               decision=" > ".join(names[i] for i in np.argsort(-v[:, 0], kind="stable")), orders=len(found)))
        yield from orders
        for a, b in combinations(cc.DECODERS, 2):
            if "toric" in (a, b):
                continue
            (x, flat), (y, level) = ranks[a], ranks[b]
            rho = np.clip(x @ y.T, -1, 1)
            lo, hi = round(float(rho.min()), 12), round(float(rho.max()), 12)
            yield dict(kind="pair", tier=int(tier), ppm=p, a=a, b=b, lower=lo, upper=hi, orders="",
                       decision="unresolved" if flat or level else "support" if lo >= .8 else "contradiction" if hi < .8 else "unresolved")


def main():
    root = results("resent_frames")
    table(root / "links.csv", links())
    again = list(codes())
    table(root / "codes.csv", again)
    table(root / "rank_correlations.csv", correlations(again))


if __name__ == "__main__":
    main()
