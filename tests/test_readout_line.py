"""Check the every-line shortcut against circuits whose observable sits on another line."""
import gzip
import json
import unittest
from pathlib import Path

import numpy as np
import pymatching
import stim

from faultline.experiments import readout_line as line
from faultline.experiments import site_cost

RECORDS = Path(__file__).resolve().parents[1] / "data" / "readout_line" / "records"


def moved(circuit, j):
    """The same memory with its observable on line j, counted from the default line."""
    data, first = line.line_of(circuit)
    axis = 0 if len({q[0] for q in first}) == 1 else 1
    levels = sorted({q[axis] for q in data})
    if first[0][axis] == levels[-1]:
        levels = levels[::-1]
    picked = [i - len(data) for i, q in enumerate(data) if q[axis] == levels[j - 1]]
    out = stim.Circuit()
    for op in circuit.flattened():
        if op.name != "OBSERVABLE_INCLUDE":
            out.append(op)
    out.append("OBSERVABLE_INCLUDE", [stim.target_rec(i) for i in picked], 0)
    return out


class ReadoutLine(unittest.TestCase):
    def test_moved_observable(self):
        n = 3000
        for basis, d in (("X", 3), ("Z", 5)):
            pipe, column = line.surface_model(basis, d, 1, 5000)
            c = pipe.circuit
            raw = c.compile_sampler(seed=7).sample(n)
            spot = np.random.default_rng(8).integers(c.num_detectors, size=n)
            fails = []
            for j in range(1, d + 1):
                m = moved(c, j)
                det, obs = m.compile_m2d_converter().convert(measurements=raw, separate_observables=True)
                match = pymatching.Matching.from_detector_error_model(m.detector_error_model(decompose_errors=True))
                clean = match.decode_batch(det)[:, 0] != obs[:, 0]
                det[np.arange(n), spot] ^= True
                fails.append((match.decode_batch(det)[:, 0] != obs[:, 0], clean))
            for _, clean in fails:                      # the clean run fails on all lines or on none
                self.assertTrue((clean == fails[0][1]).all())
            got = line.every_line(d, column, np.arange(n), spot, *fails[0])
            for j, (bad, clean) in enumerate(fails):
                self.assertEqual((got["harm"][j], got["repair"][j]),
                                 (int((bad & ~clean).sum()), int((clean & ~bad).sum())), (basis, d, j + 1))

    def test_noiseless_count(self):
        """On an empty record line j costs (R+1)/(2R) ((d+1)/2 - j)/(d-1) up to the middle line."""
        for d in (3, 5, 7):
            pipe, column = line.surface_model("Z", d, 1, 1000)
            size = pipe.circuit.num_detectors
            empty = np.zeros((size, size), bool)
            np.fill_diagonal(empty, True)
            match = pymatching.Matching.from_detector_error_model(
                pipe.circuit.detector_error_model(decompose_errors=True))
            bad = match.decode_batch(empty)[:, 0].astype(bool)
            got = line.every_line(d, column, np.arange(size), np.arange(size), bad, np.zeros(size, bool))
            for j in range(1, (d + 1) // 2 + 1):
                self.assertAlmostEqual(got["harm"][j - 1] / size, (d + 1) / (2 * d) * ((d + 1) / 2 - j) / (d - 1), 12)

    def test_published_block(self):
        i = next(i for i in line.CELLS if site_cost.plan()[i][2] == 3)
        r = json.loads(gzip.decompress((RECORDS / f"surface-{i:03}.json.gz").read_bytes()))
        parts = [line.surface_block(i, b) for b in range(r["blocks"])]
        for s in line.SITES:
            for k in ("harm", "repair"):
                self.assertEqual(np.sum([p["sites"][s][k] for p in parts], axis=0).tolist(), r["sites"][s][k])


if __name__ == "__main__":
    unittest.main()
