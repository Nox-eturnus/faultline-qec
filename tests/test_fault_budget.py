"""Check the relation between events and final data readings, and the graph that uses it."""
import unittest
from pathlib import Path

import numpy as np
import pymatching

from faultline.experiments import final_readings as final
from faultline.experiments import correlated_matching, data_readings, raw_rate, site_cost
from faultline.io import read
from faultline.syndrome import convert, decode, setup, toggle

DATA = Path(__file__).resolve().parents[1] / "data"


class FinalReadings(unittest.TestCase):
    def setUp(self):
        self.pipe, self.events, self.data, self.graph = final.model("X", 5, 1, 5000)
        self.meas = self.pipe.circuit.compile_sampler(seed=3).sample(2000, bit_packed=True)
        self.det, self.obs = convert(self.pipe, self.meas)
        self.readings = final.parity(self.meas, self.data)

    def test_relation(self):
        """Holds on every record, also after a raw reading is flipped, and names the check of a flipped event."""
        n, w = len(self.det), self.pipe.n_syn
        self.assertFalse(final.broken(self.det, self.readings, self.events).any())
        spot = np.random.default_rng(4).integers(w, size=n)
        raw = self.meas.copy()
        toggle(raw, np.arange(n), spot)
        self.assertFalse(final.broken(convert(self.pipe, raw)[0], self.readings, self.events).any())
        owner = np.full(w, -1)
        for j, col in enumerate(self.events):
            owner[col] = j
        flipped = self.det.copy()
        toggle(flipped, np.arange(n), spot)
        marks = final.broken(flipped, self.readings, self.events)
        self.assertTrue(np.array_equal(marks.sum(1), (owner[spot] >= 0).astype(int)))
        hit = np.flatnonzero(owner[spot] >= 0)
        self.assertTrue(np.array_equal(marks[hit].argmax(1), owner[spot[hit]]))

    def test_unflipped_records(self):
        """Without a flip the extended graph gives the answers of the standard decoder."""
        extra = final.broken(self.det, self.readings, self.events)
        got = self.graph.decode_batch(final.join(self.det, self.pipe.n_syn, extra), bit_packed_shots=True)[:, 0]
        self.assertTrue(np.array_equal(got != self.obs[:, 0], decode(self.pipe, self.det, self.obs)))

    def test_every_line(self):
        """The outcome is the same for a logical value read along any line, because the correction meets the final readings."""
        from faultline.experiments.readout_line import line_of
        import stim
        c, n = self.pipe.circuit, 2000
        data, first = line_of(c)
        axis = 0 if len({q[0] for q in first}) == 1 else 1
        fails = []
        for level in sorted({q[axis] for q in data}):
            m = stim.Circuit()
            for op in c.flattened():
                if op.name != "OBSERVABLE_INCLUDE":
                    m.append(op)
            m.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - len(data)) for i, q in enumerate(data) if q[axis] == level], 0)
            det, obs = m.compile_m2d_converter().convert(measurements=self.meas, separate_observables=True, bit_packed=True)
            graph = final.extended(pymatching.Matching.from_detector_error_model(m.detector_error_model(decompose_errors=True)),
                                   self.events, m.num_detectors)
            toggle(det, np.arange(n), np.random.default_rng(5).integers(m.num_detectors, size=n))
            extra = final.broken(det, self.readings, self.events)
            fails.append(graph.decode_batch(final.join(det, m.num_detectors, extra), bit_packed_shots=True)[:, 0] != obs[:, 0])
        for f in fails:
            self.assertTrue(np.array_equal(f, fails[0]))

    def test_published_blocks(self):
        plan = site_cost.plan()
        i = next(i for i in final.CELLS if plan[i][2:5] == [3, 1, 5000])
        r = read(DATA / "final_readings" / "records" / f"surface-{i:03}.json")
        parts = [final.surface_block(i, b) for b in range(r["blocks"])]
        for k in ("n", "clean", "marked", "harm", "repair"):
            self.assertEqual(sum(p[k] for p in parts), r[k])


class DataReadings(unittest.TestCase):
    def test_flip_before_the_events(self):
        """The events then agree with the readings, and both decoders give the same answer."""
        pipe, events, data, graph = final.model("Z", 5, 1, 5000)
        n = 2000
        meas = pipe.circuit.compile_sampler(seed=6).sample(n, bit_packed=True)
        toggle(meas, np.arange(n), pipe.n_syn + np.random.default_rng(7).integers(25, size=n))
        det, obs = convert(pipe, meas)
        extra = final.broken(det, final.parity(meas, data), events)
        self.assertFalse(extra.any())
        got = graph.decode_batch(final.join(det, pipe.n_syn, extra), bit_packed_shots=True)[:, 0]
        self.assertTrue(np.array_equal(got != obs[:, 0], decode(pipe, det, obs)))

    def test_every_line(self):
        """With the final readings, a flip after the events gives the same outcome on every line."""
        from faultline.experiments.readout_line import line_of
        import stim
        pipe, events, data, _ = final.model("X", 5, 1, 5000)
        n, w = 2000, pipe.n_syn
        meas = pipe.circuit.compile_sampler(seed=8).sample(n, bit_packed=True)
        flipped = meas.copy()
        toggle(flipped, np.arange(n), w + np.random.default_rng(9).integers(25, size=n))
        spots, first = line_of(pipe.circuit)
        axis = 0 if len({q[0] for q in first}) == 1 else 1
        fails = []
        for level in sorted({q[axis] for q in spots}):
            m = stim.Circuit()
            for op in pipe.circuit.flattened():
                if op.name != "OBSERVABLE_INCLUDE":
                    m.append(op)
            m.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - 25) for i, q in enumerate(spots) if q[axis] == level], 0)
            turn = m.compile_m2d_converter()
            det, _ = turn.convert(measurements=meas, separate_observables=True, bit_packed=True)
            _, value = turn.convert(measurements=flipped, separate_observables=True, bit_packed=True)
            graph = final.extended(pymatching.Matching.from_detector_error_model(m.detector_error_model(decompose_errors=True)), events, w)
            extra = final.broken(det, final.parity(flipped, data), events)
            fails.append(graph.decode_batch(final.join(det, w, extra), bit_packed_shots=True)[:, 0] != value[:, 0])
        self.assertTrue(all(np.array_equal(f, fails[0]) for f in fails) and len(fails) == 5)

    def test_published_blocks(self):
        plan = site_cost.plan()
        i = next(i for i in final.CELLS if plan[i][2:5] == [3, 1, 5000])
        r = read(DATA / "data_readings" / "records" / f"surface-{i:03}.json")
        parts = [data_readings.surface_block(i, b) for b in range(r["blocks"])]
        for k in data_readings.WAYS:
            self.assertEqual(np.sum([p[k] for p in parts], 0).tolist(), r[k])


class CorrelatedMatching(unittest.TestCase):
    def test_unflipped_records(self):
        """Without a flip the extra nodes leave the answers of correlated matching unchanged, and the pass changes some."""
        pipe, events, data, _ = final.model("X", 5, 1, 5000)
        meas = pipe.circuit.compile_sampler(seed=10).sample(20000, bit_packed=True)
        det, obs = convert(pipe, meas)
        dem = pipe.circuit.detector_error_model(decompose_errors=True)
        graph = correlated_matching.matching(dem)
        joined = final.extended(correlated_matching.matching(dem), events, pipe.n_syn)
        plain = correlated_matching.answers(graph, det)
        extra = final.broken(det, final.parity(meas, data), events)
        self.assertTrue(np.array_equal(plain, correlated_matching.answers(joined, final.join(det, pipe.n_syn, extra))))
        self.assertLess((plain != obs[:, 0]).sum(), decode(pipe, det, obs).sum())

    def test_published_records(self):
        """With the pass, clean failures lie within half a point of those in the archive and below those of the standard decoder."""
        for i in range(36):
            r = read(DATA / "correlated_matching" / "records" / f"willow-{i:02}.json")
            standard = read(DATA / "final_readings" / "records" / f"willow-{i:02}.json")
            self.assertEqual([r[k] for k in ("calibration", "basis", "rounds", "n")],
                             [standard[k] for k in ("calibration", "basis", "rounds", "n")])
            self.assertLess(abs(r["clean"] - r["archive"]), 50)
            self.assertLess(r["clean"], standard["clean"])


class RawRate(unittest.TestCase):
    def test_flip_count(self):
        """The number of flipped bits follows the rate, and unflipped records are left alone."""
        pipe = setup("Z", 3, 1, 5000)
        out = raw_rate.part("Z", 3, 5000, .02, 0)
        self.assertEqual(out["n"], raw_rate.size(3, .02)[0] * raw_rate.size(3, .02)[1])
        self.assertTrue(all(h < out["n"] * pipe.n_syn * r for h, r in zip(out["harm"], raw_rate.RATES)))


if __name__ == "__main__":
    unittest.main()
