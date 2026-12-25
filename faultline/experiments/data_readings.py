"""Cost of a flipped final data reading.

The other experiments flip readings of checks. Here one of the final readings of the d * d data qubits is
flipped, either before or after the last detection events are formed.

before    the events and the logical value are both formed from the flipped readings. The events then agree with
          the final readings, so the standard decoder and the one of final_readings give the same answer.
standard  the events are formed from the correct readings and the logical value from the flipped ones. The
          standard decoder sees no change, so the answer is wrong whenever the flipped qubit lies on the line.
final     as standard, but decoded with the final data readings (see faultline.experiments.final_readings).

The outcomes of before and final are the same on all lines along which the logical value can be read.

    python -m faultline.experiments.data_readings {surface,willow,check} [--workers N] [--cells I ...]
"""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from faultline.experiments import site_cost
from faultline.experiments.final_readings import (CELLS, broken, checks, extended, join, model, parity, shots,
                                                  write)
from faultline.io import results
from faultline.syndrome import convert, decode, toggle

ROOT = results("data_readings")
WAYS = ("before", "standard", "final")


def paired(clean, failed):
    """Harm and repair of every way."""
    return {k: [int((f & ~clean).sum()), int((clean & ~f).sum())] for k, f in failed.items()}


def surface_block(i, block):
    """Block of a single-flip cell on the shots of faultline.sampling, with a random stream of its own for the flips."""
    _, b, d, m, ppm, _, n = site_cost.plan()[i][:7]
    pipe, events, data, graph = model(b, d, m, ppm)
    ss = np.random.SeedSequence([site_cost.SEED + i, block]).spawn(24)
    meas = pipe.circuit.compile_sampler(seed=int(ss[0].generate_state(1, dtype=np.uint64)[0])).sample(n, bit_packed=True)
    det, obs = convert(pipe, meas)
    clean = decode(pipe, det, obs)
    toggle(meas, np.arange(n), pipe.n_syn + np.random.default_rng(ss[23]).integers(d * d, size=n))
    received, value = convert(pipe, meas)
    extra = broken(det, parity(meas, data), events)
    answer = graph.decode_batch(join(det, pipe.n_syn, extra), bit_packed_shots=True)[:, 0]
    return dict(n=n, clean=int(clean.sum()), **paired(clean, dict(
        before=decode(pipe, received, value), standard=clean ^ (obs != value)[:, 0], final=answer != value[:, 0])))


def surface(i, blocks):
    """One setting, with its clean failures checked block by block against the site_cost records."""
    with gzip.open(site_cost.filename(i), "rt", encoding="utf8") as f:
        known = [json.loads(next(f))["clean"]["k"] for _ in range(blocks)]
    data = [surface_block(i, j) for j in range(blocks)]
    assert [x["clean"] for x in data] == known
    write(ROOT / "records" / f"surface-{i:03}.json",
          dict(cell=i, key=site_cost.plan()[i][1:5], blocks=blocks, n=sum(x["n"] for x in data), clean=sum(known),
               **{k: np.sum([x[k] for x in data], 0).tolist() for k in WAYS}))
    return i


def willow(i):
    """One set of 20 to 100 cycles with as many flips as the geometry experiment."""
    from faultline.experiments import boundary_geometry as geo
    c, graph, meas, sweep, det, obs = geo.willow_inputs(i)
    events, data = checks(c)
    convert = c.compile_m2d_converter().convert
    zero, _ = convert(measurements=np.zeros_like(meas), sweep_bits=sweep, bit_packed=True, separate_observables=True)
    reference = parity(zero, events)
    clean = graph.decode_batch(det, bit_packed_shots=True)[:, 0] != obs[:, 0]
    joined = extended(geo.willow_inputs(i)[1], events, c.num_detectors)
    rng, rows = np.random.default_rng([geo.SEED, i, 1]), np.arange(geo.N)
    total = {k: np.zeros(2, int) for k in WAYS}
    for _ in range(geo.REPEAT):
        x = meas.copy()
        toggle(x, rows, c.num_detectors + rng.integers(25, size=geo.N))
        received, value = convert(measurements=x, sweep_bits=sweep, bit_packed=True, separate_observables=True)
        extra = broken(det, parity(x, data), events, reference)
        out = paired(clean, dict(
            before=graph.decode_batch(received, bit_packed_shots=True)[:, 0] != value[:, 0],
            standard=clean ^ (obs != value)[:, 0],
            final=joined.decode_batch(join(det, c.num_detectors, extra), bit_packed_shots=True)[:, 0] != value[:, 0]))
        for k in WAYS:
            total[k] += out[k]
    label, b, t = geo.HW[i]
    write(ROOT / "records" / f"willow-{i:02}.json", dict(set=i, calibration=label, basis=b, rounds=t, n=geo.REPEAT * geo.N,
                                                        clean=int(clean.sum()), **{k: v.tolist() for k, v in total.items()}))
    return i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("surface", "willow", "check"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cells", type=int, nargs="+", help="site_cost plan entries to run")
    a = p.parse_args()
    records = ROOT / "records"
    records.mkdir(parents=True, exist_ok=True)
    plan = site_cost.plan()
    if a.arm == "check":
        print(sum((records / f"surface-{i:03}.json").exists() for i in CELLS), "of", len(CELLS), "surface settings,",
              len(list(records.glob("willow-*.json"))), "of 36 Willow sets")
        return
    with ProcessPoolExecutor(a.workers) as pool:
        if a.arm == "willow":
            jobs = [pool.submit(willow, i) for i in range(36) if not (records / f"willow-{i:02}.json").exists()]
        else:
            todo = sorted(a.cells or CELLS, key=lambda i: -plan[i][2] ** 3 * plan[i][3] * plan[i][4] * shots(plan[i]))
            jobs = [pool.submit(surface, i, shots(plan[i]) // plan[i][6])
                    for i in todo if not (records / f"surface-{i:03}.json").exists()]
        for f in as_completed(jobs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
