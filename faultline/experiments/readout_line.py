"""Cost of a flipped classical bit when the logical value is read along any of the d parallel lines.

The logical value of a rotated surface code can be read along any line of d data qubits that joins the
two boundaries of the other type. Two neighbouring lines differ by the product of the checks between
them, so once the correction explains the received events, the answers of two lines change differently
only by the parity of the flipped events of the checks between them. One decoding therefore gives the
outcome for every line. Line 1 is the edge line used by Stim, and line (d + 1)/2 is the middle one.

The surface-code arm replays the first blocks of the 100 single-flip cells with d rounds of the site_cost
experiment from the same seeds and must reproduce their counts and checksums on line 1. The Willow arm does the
same for the 36 record sets of the geometry experiment.

    python -m faultline.experiments.readout_line {surface,willow,check} [--workers N] [--shots N]
"""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np

from faultline.experiments import site_cost
from faultline.io import encode, results
from faultline.syndrome import convert, decode, link, setup, toggle, words

ROOT = results("readout_line")
CELLS = [i for i, c in enumerate(site_cost.plan()) if c[0] == "single" and c[3] == 1]   # d rounds
SITES = ("S2", "sparse", "rle")


def shots(cell):
    """Shots per setting. The distance-21 settings at 0.2% noise carry the rate limits."""
    _, _, d, _, ppm = cell[:5]
    return 40_000 if d <= 11 or (d, ppm) == (21, 2000) else 10_000


def line_of(circuit):
    """Axis along which the lines are stacked and the position of the default line (1 or d)."""
    where = circuit.get_final_qubit_coordinates()
    last = [op for op in circuit.flattened() if op.name in ("M", "MX")][-1].targets_copy()
    data = [tuple(where[t.value][:2]) for t in last]
    chosen = [op for op in circuit.flattened() if op.name == "OBSERVABLE_INCLUDE"][0].targets_copy()
    return data, [data[t.value] for t in chosen if -len(data) <= t.value < 0]


def gaps(circuit):
    """Column of every detector: c for a check between lines c and c + 1, 0 for the other check type."""
    data, line = line_of(circuit)
    if len({x + y for x, y in line}) == 1 or len({x - y for x, y in line}) == 1:   # diamond layout
        turn = lambda q: (q[0] + q[1], q[0] - q[1])  # noqa: E731
    else:
        turn = lambda q: (q[0], q[1])  # noqa: E731
    data, line = [turn(q) for q in data], [turn(q) for q in line]
    axis = 0 if len({q[0] for q in line}) == 1 else 1
    lines = sorted({q[axis] for q in data})
    d = len(lines)
    assert len(line) == d and d % 2 and line[0][axis] in (lines[0], lines[-1])
    if line[0][axis] == lines[-1]:                       # count from the default line
        lines = lines[::-1]
    middle = [(a + b) / 2 for a, b in zip(lines, lines[1:])]
    size, seen, final, spots = len(data), 0, set(), []
    where = circuit.get_detector_coordinates()
    total = circuit.num_measurements
    for op in circuit.flattened():
        if op.name in ("M", "MX", "MR", "MRX"):
            seen += len(op.targets_copy())
        elif op.name == "DETECTOR":
            spot = turn(where[len(spots)][:2])
            spots.append(spot)
            if any(t.is_measurement_record_target and seen + t.value >= total - size for t in op.targets_copy()):
                final.add(spot)                          # only checks of the stored type meet the data readings
    assert len(final) == (d * d - 1) // 2
    out = np.array([middle.index(s[axis]) + 1 if s in final else 0 for s in spots])
    assert all(((d + 1) // 2) == len({s for s in final if s[axis] == m}) for m in middle)
    return d, out


def every_line(d, column, rows, cols, failed, clean):
    """Harm and repair on lines 1 to d from the failures on line 1 and the flipped events."""
    mask = np.zeros(len(failed), np.int64)
    np.bitwise_xor.at(mask, rows, np.left_shift(1, column[cols]))
    harm, repair, fail = [], [], failed.copy()
    for j in range(1, d + 1):
        if j > 1:
            fail = fail ^ ((mask >> (j - 1)) & 1).astype(bool)
        harm.append(int((fail & ~clean).sum()))
        repair.append(int((clean & ~fail).sum()))
    return dict(harm=harm, repair=repair)


@lru_cache(maxsize=2)
def surface_model(b, d, m, ppm):
    pipe = setup(b, d, m, ppm)
    return pipe, gaps(pipe.circuit)[1]


def surface_block(i, block):
    """Block of a single-flip cell, with the random streams of faultline.sampling."""
    _, b, d, m, ppm, _, n = site_cost.plan()[i][:7]
    pipe, column = surface_model(b, d, m, ppm)
    ss = np.random.SeedSequence([site_cost.SEED + i, block]).spawn(24)
    seed = int(ss[0].generate_state(1, dtype=np.uint64)[0])
    det, obs = convert(pipe, pipe.circuit.compile_sampler(seed=seed).sample(n, bit_packed=True))
    clean = decode(pipe, det, obs)
    w, rows, out = pipe.n_syn, np.arange(n), {}
    frame = words(det, w)
    sizes = np.diff(frame[2]) * w.bit_length()
    for k, site in enumerate(SITES, 2):
        if site == "S2":
            changed = det.copy()
            toggle(changed, rows, np.random.default_rng(ss[2]).integers(w, size=n))
        else:
            changed, _ = link(det, w, frame, np.random.default_rng(ss[k]).integers(sizes), site == "rle")
        failed = decode(pipe, changed, obs)
        r, c = np.nonzero(np.unpackbits(changed ^ det, axis=1, count=w, bitorder="little"))
        out[site] = dict(**every_line(d, column, r, c, failed, clean),
                         sha256=hashlib.sha256(np.packbits(failed)).hexdigest())
    return dict(n=n, clean=int(clean.sum()), sites=out)


def surface_path(i):
    return ROOT / "records" / f"surface-{i:03}.json.gz"


def surface(i, blocks):
    """One setting, checked block by block against the site_cost records."""
    with gzip.open(site_cost.filename(i), "rt", encoding="utf8") as f:
        known = [json.loads(next(f)) for _ in range(blocks)]
    data = [surface_block(i, j) for j in range(blocks)]
    for new, old in zip(data, known):
        assert new["clean"] == old["clean"]["k"]
        for s in SITES:
            a, b = new["sites"][s], old[s]
            assert (a["harm"][0], a["repair"][0], a["sha256"]) == (b["harm"], b["repair"], b["sha256"]), (i, s)
    total = {s: {k: np.sum([x["sites"][s][k] for x in data], axis=0).tolist() for k in ("harm", "repair")} for s in SITES}
    path = surface_path(i)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(encode(dict(cell=i, key=site_cost.plan()[i][1:5], blocks=blocks,
                                              n=sum(x["n"] for x in data), clean=sum(x["clean"] for x in data),
                                              sites=total)), mtime=0))
    tmp.replace(path)
    return i


def willow(i):
    """One set of 20 to 100 cycles: every detection-event flip of the geometry experiment on all lines."""
    from faultline.experiments import boundary_geometry as geo
    job = ("willow", i, 0)
    c, model, _, _, det, obs = geo.willow_inputs(i)
    d, column = gaps(c)
    def fails(x):
        return model.decode_batch(x, bit_packed_shots=True)[:, 0] != obs[:, 0]
    clean, rows = fails(det), np.arange(geo.N)
    rng = np.random.default_rng(geo.seeds(job)[1])
    first, total = [], dict(harm=np.zeros(d, int), repair=np.zeros(d, int))
    for _ in range(geo.REPEAT):
        spot = rng.integers(c.num_detectors, size=geo.N)
        x = det.copy()
        toggle(x, rows, spot)
        bad = fails(x)
        first.append(bad)
        for k, v in every_line(d, column, rows, spot, bad, clean).items():
            total[k] += v
    old = json.loads(geo.filename(job).read_bytes())
    assert old["S2"]["sha256"] == hashlib.sha256(np.packbits(np.array(first))).hexdigest()
    assert (old["clean"], old["S2"]["harm"], old["S2"]["repair"]) == (clean.sum(), total["harm"][0], total["repair"][0])
    label, b, t = geo.HW[i]
    (ROOT / "records" / f"willow-{i:02}.json").write_bytes(encode(dict(
        set=i, calibration=label, basis=b, rounds=t, n=geo.REPEAT * geo.N, clean=int(clean.sum()),
        harm=total["harm"].tolist(), repair=total["repair"].tolist())))
    return i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("surface", "willow", "check"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cells", type=int, nargs="+", help="site_cost plan entries to run")
    p.add_argument("--shots", type=int, help="shots per setting instead of the published number")
    a = p.parse_args()
    (ROOT / "records").mkdir(parents=True, exist_ok=True)
    plan = site_cost.plan()
    if a.arm == "check":
        print(sum(surface_path(i).exists() for i in CELLS), "of", len(CELLS), "surface settings,",
              len(list((ROOT / "records").glob("willow-*.json"))), "of 36 Willow sets")
        return
    with ProcessPoolExecutor(a.workers) as pool:
        if a.arm == "willow":
            jobs = [pool.submit(willow, i) for i in range(36) if not (ROOT / "records" / f"willow-{i:02}.json").exists()]
        else:
            jobs = [pool.submit(surface, i, (a.shots or shots(plan[i])) // plan[i][6])
                    for i in (a.cells or CELLS) if not surface_path(i).exists()]
        for f in as_completed(jobs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
