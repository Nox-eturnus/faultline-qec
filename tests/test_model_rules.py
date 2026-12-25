"""Check the union-find kernel with timed flips and the rule for invalid link frames."""
import unittest
from pathlib import Path

import numpy as np

from faultline.decoders.common import Surface
from faultline.decoders.union_find import inspect, planes
from faultline.experiments import resent_frames, site_cost, stopped_runs
from faultline.io import read
from faultline.syndrome import link, words

DATA = Path(__file__).resolve().parents[1] / "data"


class TimedFlips(unittest.TestCase):
    def setUp(self):
        self.g = Surface(5, 5000)
        self.s, _ = self.g.sample(4000, 11)
        self.rng = np.random.default_rng(12)

    def test_flip_before_the_first_step(self):
        """Same answers and stopped runs as the decoder of the published records."""
        for name, field, bit in planes(self.g.n):
            loc = self.rng.integers(self.g.e if field == 3 else self.g.n, size=len(self.s), dtype=np.int32)
            correction, trap = self.g.uf(self.s, field, bit, loc)
            answer, invalid = inspect(self.g, correction, self.s)
            got, state, _ = stopped_runs.decode(self.g, self.s, field, bit, loc)
            self.assertTrue(np.array_equal(got, answer), name)
            self.assertTrue(np.array_equal(state == 2, trap > 0), name)
            self.assertTrue(np.array_equal(state > 0, invalid | (trap > 0)), name)

    def test_unused_pointers_stop(self):
        """Before the first step a run stops exactly when the flipped pointer has no vertex."""
        for bit in range(7):
            loc = self.rng.integers(self.g.n, size=len(self.s), dtype=np.int32)
            _, state, _ = stopped_runs.decode(self.g, self.s, 2, bit, loc)
            self.assertTrue(np.array_equal(state == 2, (loc ^ (1 << bit)) >= self.g.n))

    def test_flip_after_the_last_step(self):
        """The low bit of a growth counter is not read after the last step."""
        ref, _, steps = stopped_runs.decode(self.g, self.s)
        loc = self.rng.integers(self.g.e, size=len(self.s), dtype=np.int32)
        got, state, _ = stopped_runs.decode(self.g, self.s, 3, 0, loc, steps)
        self.assertTrue(np.array_equal(got, ref) and not state.any())


class InvalidFrames(unittest.TestCase):
    def test_validity_rule(self):
        """A frame counts as invalid when an address is out of range, out of order or repeated, or the end mark is wrong."""
        w = 24
        det = np.packbits(np.random.default_rng(3).random((500, w)) < .15, axis=1, bitorder="little")
        frame = words(det, w)
        sizes = np.diff(frame[2]) * w.bit_length()
        changed, invalid = link(det, w, frame, np.random.default_rng(4).integers(sizes), False)
        moved = np.unpackbits(changed ^ det, axis=1, count=w, bitorder="little").sum(1)
        self.assertTrue((moved[~invalid] == 2).all())  # a valid frame moves one event to a free place
        self.assertTrue(0 < invalid.mean() < 1)

    def test_published_block(self):
        plan = site_cost.plan()
        i = next(i for i in resent_frames.CELLS if plan[i][2:5] == [3, 1, 5000])
        r = read(DATA / "resent_frames" / "records" / f"surface-{i:03}.json")
        parts = [resent_frames.block(i, j) for j in range(r["blocks"])]
        for k in ("n", "clean", "bits", "invalid", "harm", "repair"):
            self.assertEqual(sum(p[k] for p in parts), r[k])
        self.assertEqual(sum(p["every"]["harm"][0] for p in parts), r["edge_harm"])


if __name__ == "__main__":
    unittest.main()
