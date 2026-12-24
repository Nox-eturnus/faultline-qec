"""Cost of a flipped detection event when the decoder also holds the final data readings.

A check of the stored type is measured in every round and its value also follows from the final readings
of its data qubits. All its events therefore add up, modulo two, to the parity of these readings, and a
flipped event breaks this relation for one check. The decoder used here gets one extra node per check of
the stored type, joined to all events of the check, which is set when the relation is broken. The rest of
its graph is that of the standard decoder, so records without a flip are decoded as before.

The restored events agree with the final readings on every check, so the outcome is the same on all lines
along which the logical value can be read.

The surface-code arm replays the flips of the site_cost experiment, 10,000 to 200,000 shots per
setting. The Willow arm replays the 36 record sets of the geometry experiment.

    python -m faultline.experiments.final_readings {surface,willow,check} [--workers N] [--cells I ...]
"""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pymatching

from faultline.experiments import site_cost
from faultline.io import encode, results
from faultline.syndrome import convert, decode, setup, toggle

ROOT = results("final_readings")
CELLS = [i for i, c in enumerate(site_cost.plan()) if c[0] == "single"]
LINK = 100.                                             # weight of an edge to an extra node, the same for all


def shots(cell):
    """Shots per setting. The distance-21 settings at 0.2% noise carry the rate limits."""
    _, _, d, m, ppm = cell[:5]
    large = (d, ppm) == (21, 2000)
    if d * m <= 11 or (large and m == 1):
        return 200_000
    return 40_000 if d * m <= 33 or large else 10_000


def checks(circuit):
    """Events and final data readings of every check of the stored type."""
    size = len([op for op in circuit.flattened() if op.name in ("M", "MX")][-1].targets_copy())
    first, seen, final, spots = circuit.num_measurements - size, 0, {}, []
    where = circuit.get_detector_coordinates()
    data = {}
    for op in circuit.flattened():
        seen += op.num_measurements
        if op.name == "DETECTOR":
            spot = tuple(where[len(spots)][:2])
            spots.append(spot)
            read = [seen + t.value for t in op.targets_copy() if t.is_measurement_record_target and seen + t.value >= first]
            if read:                                    # only checks of the stored type meet the data readings
                data[spot] = read
    events = {spot: [] for spot in data}
    for k, spot in enumerate(spots):
        if spot in events:
            events[spot].append(k)
    return [events[s] for s in data], [data[s] for s in data]


def parity(packed, groups):
    """Exclusive-OR of each group of bits in packed rows."""
    out = np.zeros((len(packed), len(groups)), np.uint8)
    for j, bits in enumerate(groups):
        for b in bits:
            out[:, j] ^= (packed[:, b >> 3] >> (b & 7)) & 1
    return out


def extended(matching, events, detectors):
    """The matching graph with one node per check, joined to all its events."""
    for j, col in enumerate(events):
        for k in col:
            matching.add_edge(k, detectors + j, weight=LINK)
    return matching


def broken(det, readings, events, reference=0):
    """Checks whose received events disagree with the final data readings."""
    return parity(det, events) ^ readings ^ reference


def join(det, width, extra):
    """Append the extra nodes to packed events."""
    bits = np.unpackbits(det, axis=1, count=width, bitorder="little")
    return np.packbits(np.concatenate([bits, extra], 1), axis=1, bitorder="little")


@lru_cache(maxsize=1)
def model(b, d, m, ppm):
    pipe = setup(b, d, m, ppm)
    events, data = checks(pipe.circuit)
    assert len(events) == (d * d - 1) // 2 and {len(e) for e in events} == {d * m + 1}
    graph = pymatching.Matching.from_detector_error_model(pipe.circuit.detector_error_model(decompose_errors=True))
    return pipe, events, data, extended(graph, events, pipe.circuit.num_detectors)


def surface_block(i, block):
    """Block of a single-flip cell with the random streams of faultline.sampling."""
    _, b, d, m, ppm, _, n = site_cost.plan()[i][:7]
    pipe, events, data, graph = model(b, d, m, ppm)
    ss = np.random.SeedSequence([site_cost.SEED + i, block]).spawn(24)
    meas = pipe.circuit.compile_sampler(seed=int(ss[0].generate_state(1, dtype=np.uint64)[0])).sample(n, bit_packed=True)
    det, obs = convert(pipe, meas)
    clean = decode(pipe, det, obs)
    toggle(det, np.arange(n), np.random.default_rng(ss[2]).integers(pipe.n_syn, size=n))
    extra = broken(det, parity(meas, data), events)
    failed = graph.decode_batch(join(det, pipe.n_syn, extra), bit_packed_shots=True)[:, 0] != obs[:, 0]
    return dict(n=n, clean=int(clean.sum()), marked=int(extra.sum()), harm=int((failed & ~clean).sum()),
                repair=int((clean & ~failed).sum()))


def surface_path(i):
    return ROOT / "records" / f"surface-{i:03}.json"


def write(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(record))
    tmp.replace(path)


def surface(i, blocks):
    """One setting, with its clean failures checked block by block against the site_cost records."""
    with gzip.open(site_cost.filename(i), "rt", encoding="utf8") as f:
        known = [json.loads(next(f))["clean"]["k"] for _ in range(blocks)]
    data = [surface_block(i, j) for j in range(blocks)]
    assert [x["clean"] for x in data] == known
    write(surface_path(i), dict(cell=i, key=site_cost.plan()[i][1:5], blocks=blocks,
                                **{k: sum(x[k] for x in data) for k in ("n", "clean", "marked", "harm", "repair")}))
    return i


def willow(i):
    """One set of 20 to 100 cycles with every detection-event flip of the geometry experiment."""
    from faultline.experiments import boundary_geometry as geo
    c, graph, meas, sweep, det, obs = geo.willow_inputs(i)
    events, data = checks(c)
    assert len(events) == 12
    zero, _ = c.compile_m2d_converter().convert(measurements=np.zeros_like(meas), sweep_bits=sweep, bit_packed=True,
                                                separate_observables=True)
    readings, reference = parity(meas, data), parity(zero, events)
    assert not broken(det, readings, events, reference).any()       # holds on every record of the archive
    clean = graph.decode_batch(det, bit_packed_shots=True)[:, 0] != obs[:, 0]
    graph = extended(graph, events, c.num_detectors)
    rng = np.random.default_rng(geo.seeds(("willow", i, 0))[1])
    harm = repair = 0
    for _ in range(geo.REPEAT):
        x = det.copy()
        toggle(x, np.arange(geo.N), rng.integers(c.num_detectors, size=geo.N))
        x = join(x, c.num_detectors, broken(x, readings, events, reference))
        failed = graph.decode_batch(x, bit_packed_shots=True)[:, 0] != obs[:, 0]
        harm += int((failed & ~clean).sum())
        repair += int((clean & ~failed).sum())
    old = json.loads(geo.filename(("willow", i, 0)).read_bytes())
    assert old["clean"] == clean.sum()
    label, b, t = geo.HW[i]
    write(ROOT / "records" / f"willow-{i:02}.json", dict(set=i, calibration=label, basis=b, rounds=t, n=geo.REPEAT * geo.N,
                                                        clean=int(clean.sum()), harm=harm, repair=repair))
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
            todo = sorted(a.cells or CELLS, key=lambda i: plan[i][2] * plan[i][3] * plan[i][4])
            jobs = [pool.submit(surface, i, (a.shots or shots(plan[i])) // plan[i][6])
                    for i in todo if not surface_path(i).exists()]
        for f in as_completed(jobs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
