"""Boundary geometry, encodings of detection events and their bounds, with counterexamples."""
from itertools import product
import unittest

import numpy as np

from faultline.analysis.boundary_geometry import exact,kl,absolute,improvement,relative
from faultline.signatures import check_map,link_witness,binary_rank
from faultline.encoding import DetectorCodec
from faultline.experiments.boundary_geometry import SIM,HW,JOBS,seeds,syn


class Geometry(unittest.TestCase):
    def test_rank_and_roundtrip(self):
        codec=DetectorCodec([[0,1],[1,2],[0,2]],3)
        self.assertEqual(codec.raw_count,2)
        self.assertEqual(len(codec.extra),1)
        x=np.array(list(product((0,1),repeat=3)),np.uint8)
        self.assertTrue(np.array_equal(x,codec.decode(codec.encode(x))))
        self.assertTrue(np.array_equal(x,codec.encode(codec.decode(x))))
        self.assertEqual(binary_rank(codec.columns),3)
        with self.assertRaises(ValueError):
            codec.encode(x[:,:2])

    def test_joint_signatures(self):
        c=syn.setup("X",5,2,4000).circuit
        r,design=check_map(c,"simulated_new","X",5,10,True)
        self.assertEqual(r["raw_rank"],228)
        self.assertEqual(r["direct_inside"],24)
        self.assertEqual(len(design["extra_units"]),12)
        self.assertLess(r["physical_S2"],r["detector_only_S2"])

    def test_payload(self):
        r=link_witness()
        self.assertNotEqual(r["rle"]["flag"],r["sparse"]["flag"])
        for v in r.values():
            self.assertNotEqual(*v["deltas"])

    def test_identity(self):
        for a,b,c,d in product(range(3),repeat=4):
            n=a+b+c+d
            if not n:
                continue
            p=(c+d)/n
            q=(b+d)/n
            cov=d/n-p*q
            g=.27
            self.assertAlmostEqual((b-d)/n,g*(1-2*p)+(q-g)*(1-2*p)-2*cov)

    def test_bounds(self):
        self.assertEqual(exact(0,0),[0,1])
        self.assertEqual(exact(99,500)[0],0)
        self.assertEqual(kl(1000,20000,99)[0],0)
        self.assertGreater(kl(1000,20000,100)[0],0)
        self.assertEqual(kl(0,320000,0)[0],0)
        self.assertEqual(kl(320000,320000,10000)[1],1)

    def test_decisions(self):
        self.assertEqual(absolute([1,2],[2,4]),[0,3])
        self.assertEqual(relative([.8,1.2],[1,1]),"support")
        self.assertEqual(relative([1,1],[0,1]),"open")
        self.assertEqual(improvement([1,2],[0,1]),"open")
        self.assertEqual(improvement([0,1],[2,3]),"contradiction")

    def test_plan(self):
        self.assertEqual((len(SIM),len(HW),len(JOBS)),(36,36,3636))
        self.assertEqual(len({s for j in JOBS for s in seeds(j)}),2*len(JOBS))
