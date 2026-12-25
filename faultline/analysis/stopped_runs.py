"""Cost of a flipped union-find register bit without the runs that stop, and the flip rates this allows.

registers.csv   counts and bounds for every register plane, with the flip before the first or at a random growth step
mixtures.csv    a random register bit and a parity bit per setting: all runs, stopped runs, finished runs, and the
                parts of the finished ones that a check of the answer catches and leaves. The share columns are
                left / (left + caught). The allowed columns hold the flip rate per bit and decoding that adds one
                tenth to the failures of union_find_memory: unchecked, when stopped runs are caught, and checked
"""
from faultline.analysis.fault_budget import SHARE, exact, load, records, table
from faultline.io import results

TAIL = .05 / 10000                                      # at most 10,000 one-sided bounds in this family
KINDS = {"all": lambda r: (r["harm"], r["repair"]), "stopped": lambda r: (r["stopped_harm"], r["stopped_repair"]),
         "finished": lambda r: (r["harm"] - r["stopped_harm"], r["repair"] - r["stopped_repair"]),
         "left": lambda r: (r["left"], r["restored"]),
         "caught": lambda r: (r["harm"] - r["stopped_harm"] - r["left"], r["repair"] - r["stopped_repair"] - r["restored"])}


def cost(row, n, kind):
    h, u = KINDS[kind](row)
    a, b = exact(h, n, TAIL), exact(u, n, TAIL)
    return (h - u) / n, a[0] - b[1], a[1] - b[0]


def share(left, caught):
    """Part of the cost of finished runs that is left, from (estimate, lower, upper) of both parts."""
    pairs = (left[0], caught[0]), (left[1], caught[2]), (left[2], caught[1])
    return [x / (x + y) if x + y > 0 else 1. for x, y in pairs]


def planes():
    for arm in ("checked", "codes"):
        for r in records("stopped_runs", arm + "-*.json"):
            for name, row in r["rows"].items():
                for moment in ("start", "random"):
                    if moment in row:
                        out = dict(arm=arm, distance=r["distance"], physical_ppm=r["physical_ppm"], moment=moment, register=name,
                                   width=row["width"], n=r["n"], clean=r["clean"], **{"count_" + k: v for k, v in row[moment].items()})
                        for kind in KINDS:
                            out |= dict(zip((kind, kind + "_lo", kind + "_hi"), cost(row[moment], r["n"], kind)))
                        yield out


def mixtures(rows):
    memory = {(int(r["distance"]), int(r["physical_ppm"])): int(r["failed"]) / int(r["n"]) for r in load("union_find_memory", "registers.csv")
              if int(r["failed"]) >= 100}
    groups = {}
    for r in rows:
        groups.setdefault((r["arm"], r["distance"], r["physical_ppm"], r["moment"]), []).append(r)
    for (arm, d, p, moment), part in groups.items():
        bits, parity = sum(r["width"] for r in part), next(r for r in part if r["register"] == "parity")
        out = dict(arm=arm, distance=d, physical_ppm=p, moment=moment, bits=bits, n_per_register=parity["n"])
        for kind in KINDS:
            out |= {kind + end: sum(r["width"] * r[kind + end] for r in part) / bits for end in ("", "_lo", "_hi")}
        out |= {f"parity_{kind}{end}": parity[kind + end] for kind in ("finished", "left", "caught") for end in ("", "_lo", "_hi")}
        for tag in ("", "parity_"):
            out |= dict(zip((f"{tag}share", f"{tag}share_lo", f"{tag}share_hi"),
                            share(*([out[tag + kind + end] for end in ("", "_lo", "_hi")] for kind in ("left", "caught")))))
        out |= dict(parity_bits=parity["width"], parity_part_of_left=parity["width"] * parity["left"] / bits / out["left"])
        for name, kind in (("allowed", "all"), ("allowed_range_test", "finished"), ("allowed_checked", "left")):
            out[name] = SHARE * memory[d, p] / bits / out[kind + "_hi"] if arm == "checked" and (d, p) in memory else ""
        yield out


def main():
    rows = list(planes())
    assert 2 * 2 * len(KINDS) * len(rows) <= .05 / TAIL, len(rows)
    table(results("stopped_runs") / "registers.csv", rows)
    table(results("stopped_runs") / "mixtures.csv", mixtures(rows))


if __name__ == "__main__":
    main()
