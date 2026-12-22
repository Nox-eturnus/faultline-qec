"""Recompute one published block of every experiment and compare it with the record in data/."""
import gzip
import json
import unittest
from pathlib import Path

from faultline.experiments import (boundary_geometry, cross_code, decoder_faults, detector_priors,
                                   protection, site_cost, suppression)

DATA = Path(__file__).resolve().parents[1] / "data"


def plain(x):
    return json.loads(json.dumps(x))


def record(folder, name):
    return json.loads((DATA/folder/"records"/name).read_bytes())


class Records(unittest.TestCase):
    def test_site_cost(self):
        for i in (20, 229, 457):
            with gzip.open(DATA/"site_cost"/"records"/f"{i:03}.jsonl.gz", "rt") as f:
                first = json.loads(f.readline())
            self.assertEqual(plain(site_cost.simulate(site_cost.plan()[i], 0, site_cost.SEED+i)), first)

    def test_detector_priors(self):
        r = record("detector_priors", "000.json")
        self.assertEqual(plain(detector_priors.simulate(0, r["cell"], [0])[1])["0"], r["blocks"]["0"])

    def test_decoder_faults(self):
        r = record("decoder_internals", "surface-003-01000-000.json")
        self.assertEqual(plain(decoder_faults.injection("surface", 3, 1000, 0)), r["data"])

    def test_protection(self):
        r = record("protection", "surface-03-00-01000-01.json")
        self.assertEqual(plain(protection.compute(tuple(r["key"]))), r["blocks"])

    def test_cross_code(self):
        r = record("cross_code", "surface-005-05000-001.json")
        r.pop("config")
        self.assertEqual(plain(cross_code.simulate(tuple(r["key"]))), r)

    def test_suppression(self):
        with (DATA/"budgets"/"records"/"suppression.jsonl").open() as f:
            r = json.loads(f.readline())
        self.assertEqual(plain(suppression.block(tuple(r["job"]))), r)

    def test_boundary_geometry(self):
        r = record("geometry", "cal-00-00.json")
        for k, v in plain(boundary_geometry.collect(tuple(r["job"]))).items():
            self.assertEqual(v, r[k])
        self.assertEqual(plain(boundary_geometry.seeds(tuple(r["job"]))), r["seeds"])


if __name__ == "__main__":
    unittest.main()
