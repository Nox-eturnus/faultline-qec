"""Willow flips decoded with correlated matching.

In the archive of the Willow records, the supplied prior is used with a second pass, in which the errors found among
checks of one type change the weights for the other. The other experiments use the prior without this pass. Here every
flip of the geometry experiment is decoded with the pass as implemented in PyMatching. The clean failure rates then lie
within half a percentage point of those in the archive, which used a variant of it.

S1      raw reading, logical value read along the edge line. The other lines give the same outcome.
S2      detection event, edge line.
middle  the same flips of detection events, middle line.
final   the same flips of detection events, decoded with the final data readings (see faultline.experiments.final_readings).

    python -m faultline.experiments.correlated_matching {willow,check} [--workers N]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from zipfile import ZipFile

import numpy as np
import pymatching
import stim

from faultline.experiments import boundary_geometry as geo
from faultline.experiments.final_readings import broken, checks, extended, join, parity, write
from faultline.experiments.readout_line import gaps
from faultline.io import results
from faultline.syndrome import toggle

ROOT = results("correlated_matching")
FOLDER = "decoding_results/correlated_matching_decoder_with_si1000_prior/"
SITES = ("S1", "S2", "middle", "final")


def archive(i):
    """The supplied prior and the clean failures of the decoder in the archive."""
    label, b, t = geo.HW[i]
    prefix = f"{geo.ARCHIVE.stem}/surface_code_{label}/{b}/r{t:03d}/"
    with ZipFile(geo.ARCHIVE) as z:
        dem = stim.DetectorErrorModel(z.read(prefix + FOLDER + "error_model.dem").decode())
        predicted, actual = (np.frombuffer(z.read(prefix + f + ".b8"), np.uint8)
                             for f in (FOLDER + "obs_flips_predicted", "obs_flips_actual"))
    return dem, int((predicted != actual).sum())


def matching(dem):
    return pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)


def answers(graph, det):
    return graph.decode_batch(det, bit_packed_shots=True, enable_correlations=True)[:, 0]


def willow(i, repeat=geo.REPEAT):
    c, _, meas, sweep, det, obs = geo.willow_inputs(i)
    dem, supplied = archive(i)
    convert, n = c.compile_m2d_converter().convert, c.num_detectors
    events, data = checks(c)
    zero, _ = convert(measurements=np.zeros_like(meas), sweep_bits=sweep, bit_packed=True, separate_observables=True)
    readings, reference = parity(meas, data), parity(zero, events)
    graph, joined = matching(dem), extended(matching(dem), events, n)
    truth, rows = obs[:, 0], np.arange(geo.N)
    clean = answers(graph, det) != truth
    assert np.array_equal(clean, answers(joined, join(det, n, broken(det, readings, events, reference))) != truth)
    column, total = np.asarray(gaps(c)[1]), {k: np.zeros(2, int) for k in SITES}
    raw, event = (np.random.default_rng(s) for s in geo.seeds(("willow", i, 0)))
    for _ in range(repeat):
        x = meas.copy()
        toggle(x, rows, raw.integers(n, size=geo.N))
        x, value = convert(measurements=x, sweep_bits=sweep, bit_packed=True, separate_observables=True)
        assert np.array_equal(value, obs)
        failed = dict(S1=answers(graph, x) != truth)
        spot = event.integers(n, size=geo.N)
        x = det.copy()
        toggle(x, rows, spot)
        failed["S2"] = answers(graph, x) != truth
        failed["middle"] = failed["S2"] ^ ((column[spot] >= 1) & (column[spot] < 3))
        failed["final"] = answers(joined, join(x, n, broken(x, readings, events, reference))) != truth
        for k, f in failed.items():
            total[k] += int((f & ~clean).sum()), int((clean & ~f).sum())
    label, b, t = geo.HW[i]
    return dict(set=i, calibration=label, basis=b, rounds=t, n=repeat * geo.N, clean=int(clean.sum()), archive=supplied,
                **{k: v.tolist() for k, v in total.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("willow", "check"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    records = ROOT / "records"
    records.mkdir(parents=True, exist_ok=True)
    path = lambda i: records / f"willow-{i:02}.json"  # noqa: E731
    if a.arm == "check":
        print(sum(path(i).exists() for i in range(36)), "of 36 Willow sets")
        return
    geo.check_archive()
    todo = sorted((i for i in range(36) if not path(i).exists()), key=lambda i: -geo.HW[i][2])
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(willow, i) for i in todo]):
            write(path(f.result()["set"]), f.result())
            print(f.result()["set"], flush=True)


if __name__ == "__main__":
    main()
