"""Flip rates that add one tenth to the failures of a memory, for the sites not covered by readout_line.

final_readings/surface.csv      cost of a detection-event flip when the decoder uses the final data readings, 200 settings
final_readings/willow.csv       the same on Willow records of 20 to 100 cycles
data_readings/surface.csv       cost of a flip of a final data reading, before or after the last events are formed, 200 settings
data_readings/willow.csv        the same on Willow records of 20 to 100 cycles
correlated_matching/willow.csv  cost of the flips on Willow records with the second pass of correlated matching
raw_rate/tolerance.csv          measured rate of random raw-reading flips that adds one tenth, 54 settings
union_find_memory/registers.csv clean failure rate of the union-find decoder and the allowed rates for its registers
"""
import csv
from math import sqrt

from scipy.special import betaincinv, rel_entr
from scipy.optimize import brentq
import numpy as np

from faultline.io import read, results

SHARE = .1                                              # allowed part of the memory's own failures
TAIL = .05 / (200 * 2 * 2)                              # settings, harm and repair
HW_TAIL = .05 / (36 * 2 * 2)                            # sets, harm and repair


def table(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(*path):
    with open(results(path[0]).joinpath(*path[1:]), encoding="utf-8-sig") as f:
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


def signed(r, bound):
    a, b = bound(r["harm"], r["n"]), bound(r["repair"], r["n"])
    return dict(excess=(r["harm"] - r["repair"]) / r["n"], lo=a[0] - b[1], hi=a[1] - b[0])


def records(name, pattern):
    return [read(p) for p in sorted((results(name) / "records").glob(pattern))]


def surface():
    own = {(r["basis"], int(r["distance"]), int(r["rounds"]), int(r["physical_ppm"])): float(r["rate_per_round"])
           for r in load("readout_line", "memory_rates.csv")}
    for r in records("final_readings", "surface-*.json"):
        b, d, m, ppm = r["key"]
        cost = signed(r, exact)
        yield dict(basis=b, distance=d, rounds=d * m, physical_ppm=ppm, **{k: r[k] for k in ("n", "clean", "harm", "repair")},
                   **cost, allowed=SHARE * own[b, d, d * m, ppm] / ((d * d - 1) * cost["hi"]))


def willow():
    for r in records("final_readings", "willow-*.json"):
        yield dict(**{k: r[k] for k in ("calibration", "basis", "rounds", "n", "clean", "harm", "repair")}, **signed(r, kl))


WAYS = ("before", "standard", "final")


def flips(r, bound, ways):
    """Counts and signed excess of each kind of flip in one record."""
    row = {}
    for way in ways:
        c = dict(harm=r[way][0], repair=r[way][1], n=r["n"])
        row |= {f"{way}_{k}": v for k, v in dict(harm=c["harm"], repair=c["repair"], **signed(c, bound)).items()}
    return row


def data_surface():
    """Allowed rates count d * d readings per memory. The bounds of each way hold jointly over all settings."""
    own = {(r["basis"], int(r["distance"]), int(r["rounds"]), int(r["physical_ppm"])): float(r["rate_per_round"])
           for r in load("readout_line", "memory_rates.csv")}
    for r in records("data_readings", "surface-*.json"):
        b, d, m, ppm = r["key"]
        row = flips(r, exact, WAYS)
        room = SHARE * own[b, d, d * m, ppm] * d * m / d ** 2
        yield dict(basis=b, distance=d, rounds=d * m, physical_ppm=ppm, n=r["n"], clean=r["clean"], **row,
                   **{f"{way}_allowed": room / row[f"{way}_hi"] for way in WAYS})


def data_willow():
    for r in records("data_readings", "willow-*.json"):
        yield dict(**{k: r[k] for k in ("calibration", "basis", "rounds", "n", "clean")}, **flips(r, kl, WAYS))


def correlated():
    for r in records("correlated_matching", "willow-*.json"):
        yield dict(**{k: r[k] for k in ("calibration", "basis", "rounds", "n", "clean", "archive")},
                   **flips(r, kl, ("S1", "S2", "middle", "final")))


def crossing(rates, share):
    """Rate at which the added share reaches SHARE, log-log between two rates and linear from zero below the first."""
    i = next(i for i, s in enumerate(share) if s >= SHARE)
    if i == 0 or share[i - 1] <= 0:
        return rates[i] * SHARE / share[i]
    x, y = np.log(rates[i - 1:i + 1]), np.log(share[i - 1:i + 1])
    return float(np.exp(x[0] + (np.log(SHARE) - y[0]) * (x[1] - x[0]) / (y[1] - y[0])))


def tolerance():
    """One row per setting. Columns of rates that were not needed in a setting are empty."""
    rows = list(records("raw_rate", "*.json"))
    every = max((r["rates"] for r in rows), key=len)
    for r in rows:
        b, d, ppm = r["key"]
        share = [(h - u) / r["clean"] for h, u in zip(r["harm"], r["repair"])]
        error = [sqrt(h + u + s * s * r["clean"]) / r["clean"] for h, u, s in zip(r["harm"], r["repair"], share)]
        row = dict(basis=b, distance=d, physical_ppm=ppm, n=r["n"], clean=r["clean"], rate_per_round=r["clean"] / r["n"] / d)
        for name, x in (("harm", r["harm"]), ("repair", r["repair"]), ("share", share), ("error", error)):
            row |= {f"{name}_{e:g}": x[i] if i < len(x) else "" for i, e in enumerate(every)}
        middle = crossing(r["rates"], share)
        # Relative standard error, from the errors of the two rates around the crossing.
        moved = [crossing(r["rates"], [*share[:i], share[i] + error[i], *share[i + 1:]]) / middle - 1 for i in range(len(share))]
        yield row | dict(tolerated=middle, relative_error=sqrt(sum(m * m for m in moved)))


def registers():
    """Allowed rate per register bit and decoding. All registers are weighted by their number of bits."""
    cost = {(int(r["size"]), int(r["ppm"]), r["field"], r["scheme"]): r for r in load("budgets", "reliability.csv")
            if r["decoder"] == "UF" and r["source"] == "protection" and r["field"] in ("live mixture", "parity")}
    for r in records("union_find_memory", "*.json"):
        d, ppm, risk = r["distance"], r["physical_ppm"], r["failed"] / r["n"]
        row = dict(distance=d, physical_ppm=ppm, n=r["n"], failed=r["failed"], failures_per_run=risk)
        for field, name in (("live mixture", "all"), ("parity", "parity")):
            for scheme, step in (("unchecked", "unchecked"), ("protected", "checked")):
                k = cost[d, ppm, field, scheme]
                row |= {f"{name}_bits": int(k["width"]), f"{name}_{step}_lo": float(k["k_lo"]), f"{name}_{step}_hi": float(k["k_hi"]),
                        f"{name}_{step}_allowed": SHARE * risk / (int(k["width"]) * float(k["k_hi"])) if r["failed"] >= 100 else ""}
        yield row


def main():
    table(results("final_readings") / "surface.csv", surface())
    table(results("final_readings") / "willow.csv", willow())
    table(results("data_readings") / "surface.csv", data_surface())
    table(results("data_readings") / "willow.csv", data_willow())
    table(results("correlated_matching") / "willow.csv", correlated())
    table(results("raw_rate") / "tolerance.csv", tolerance())
    table(results("union_find_memory") / "registers.csv", registers())


if __name__ == "__main__":
    main()
