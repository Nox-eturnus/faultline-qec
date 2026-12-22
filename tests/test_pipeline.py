"""Injection, detector conversion and paired accounting on surface-code memories."""
import unittest
from math import sqrt
from unittest.mock import Mock

from faultline import Fault, Pipeline, inject, memory, summarize, wilson
import numpy as np
import stim
from scipy.stats import fisher_exact


def setup(basis, d, ppm):
    return Pipeline(memory(basis, d, ppm/1e6), d*(d*d-1))


class Checks(unittest.TestCase):
    def test_zero_rate(self):
        pipe = setup("Z", 5, 2000)
        plain = pipe.sample(5000, [], 42)[0]
        for site in ("S1", "S2"):
            actual = pipe.sample(5000, [Fault(site, "rate")], 42)[0]
            np.testing.assert_array_equal(plain, actual)

    def test_raw_geometry(self):
        # Predict the two time coordinates from the physical ancilla and round,
        # independently of the converter's measurement-record parity lists.
        rng = np.random.default_rng(17)
        for basis in ("X", "Z"):
            pipe = setup(basis, 5, 2000)
            c = pipe.circuit
            coords = c.get_final_qubit_coordinates()
            det_ids = {tuple(v): k for k, v in c.get_detector_coordinates().items()}
            ancillas = [t.value for op in c.flattened() if op.name == "MR"
                        for t in op.targets_copy()]
            self.assertEqual(len(ancillas), pipe.n_syn)
            indices = rng.integers(pipe.n_syn, size=5000)
            meas = c.compile_sampler(seed=91).sample(len(indices))
            original, obs = pipe.convert(meas)
            meas[np.arange(len(indices)), indices] ^= True
            changed, after = pipe.convert(meas)
            expected = np.zeros_like(original)
            for i, bit in enumerate(indices):
                t = bit // 24
                for time in (t, t+1):
                    key = (*coords[ancillas[bit]], time)
                    if key in det_ids:
                        expected[i, det_ids[key]] = True
            self.assertTrue(np.all(np.isin(expected.sum(axis=1), (1, 2))))
            np.testing.assert_array_equal(changed ^ original, expected)
            np.testing.assert_array_equal(obs, after)

    def test_measurement_equivalence(self):
        p, eps, n = .002, .01, 100000
        for basis in ("Z", "X"):
            c = memory(basis, 3, p)
            control = stim.Circuit()
            ops = list(c.flattened())
            replaced = 0
            for i, op in enumerate(ops):
                if op.name == "X_ERROR" and ops[i+1].name == "MR":
                    # Sequential independent flips combine by XOR, on ancillas only.
                    control.append("X_ERROR", op.targets_copy(), p + eps - 2*p*eps)
                    replaced += 1
                else:
                    control.append(op)
            self.assertEqual(replaced, 3)
            pipe = Pipeline(c, 24)
            raised = Pipeline(control, 24, pipe.decoder)
            k1 = pipe.run(n, [Fault("S1", "rate", eps)], 902)["failures"]
            k2 = raised.run(n, [], 903)["failures"]
            pv = fisher_exact([[k1, n-k1], [k2, n-k2]]).pvalue
            self.assertGreater(pv, .01, (basis, k1, k2, pv))

    def test_cancel_and_models(self):
        rng = np.random.default_rng(51)
        bits = np.zeros((1024, 30), dtype=bool)
        for f in (Fault("S1"), Fault("S2", "burst", length=8)):
            pos = inject(bits[:, :24], f, rng)
            np.testing.assert_array_equal(bits.sum(axis=1), np.full(1024, f.length))
            for j in range(f.length):
                bits[np.arange(1024), pos+j] ^= True
            self.assertFalse(bits.any())
        inject(bits[:, :24], Fault("S1", "rate", 1), rng)
        self.assertTrue(bits[:, :24].all())
        self.assertFalse(bits[:, 24:].any())
        inject(bits, Fault("S2", "stuck", index=3, value=0), rng)
        self.assertFalse(bits[:, 3].any())

    def test_linear_regime(self):
        pipe = setup("Z", 3, 2000)
        raw, det = Fault("S1", "rate", .001), Fault("S2", "rate", .0001)
        n = 100000
        q = [pipe.run(n, f, 100+i)["probability"]
             for i, f in enumerate([[], [raw], [det], [raw, det]])]
        se = sqrt(sum(x*(1-x)/n for x in q))
        self.assertLess(abs(q[3]-q[1]-q[2]+q[0]), 3*se)

    def test_reporting_and_paired_difference(self):
        for k in (0, 99, 100, 200):
            failed = np.arange(200) < k
            result = summarize(failed, failed)
            self.assertEqual(result["upper_bound_only"], k < 100)
            self.assertEqual(result["kappa"], 0)
            self.assertLessEqual(result["lo"], k/200)
            self.assertGreaterEqual(result["hi"], k/200)
        self.assertAlmostEqual(wilson(0, 200000)[1], 1.96**2/(200000+1.96**2))

    def test_injected_decoder(self):
        decoder = Mock()
        decoder.decode_batch.side_effect = lambda det: np.zeros((len(det), 1), dtype=bool)
        Pipeline(memory("X", 3, .002), 24, decoder).run(13, [], 123, 7)
        self.assertEqual(decoder.decode_batch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
