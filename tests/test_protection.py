"""Relation coverage, output-check soundness, SECDED and voting, certificates and the cost model."""
import unittest
import numpy as np
from faultline.analysis.protection import decision, bounds, wilson, schemes
from faultline.protection import soundness, redundancy, cost, coverage
from faultline.experiments.protection import measure, schedule
from faultline.certificates import examples


class Protection(unittest.TestCase):
    def test_soundness(self):
        self.assertEqual(sum(soundness().values()),1376)

    def test_redundancy(self):
        self.assertEqual(redundancy()["secded_double"],2556)

    def test_relation_coverage(self):
        rows=list(coverage())
        self.assertEqual(len(rows),24)
        self.assertEqual(sum(r["detected"] for r in rows),3756)
        for r in rows:
            self.assertEqual(r["relations"],1 if r["code"]=="toric" else 6)
            self.assertEqual(r["coverage"],1)

    def test_matching_certificates(self):
        self.assertTrue(all(r["alternative"]>r["optimum"] for r in examples()))

    def test_measure_retains_repairs(self):
        clean=np.array([0,1,0,1],bool)
        r=measure(clean,~clean,np.array([1,0,0,0],bool))
        self.assertEqual((r["harm"],r["repair"],r["left"],r["restored"]),(2,2,1,2))
        self.assertEqual((r["clean"],r["raw"],r["fixed"]),(2,2,1))

    def test_boundary_and_sparse(self):
        raw=[.1,.1,.1]
        self.assertEqual(decision(raw,[.001]*3,.049,False)["decision"],"support")
        self.assertEqual(decision(raw,[0]*3,.05,False)["decision"],"cost miss")
        self.assertFalse(decision([1]*3,[.1]*3,.01,False)["below_tenfold"])
        self.assertEqual(decision([0,-.1,.1],[0]*3,.01,False)["decision"],"unresolved baseline")
        for f in (bounds,wilson):
            self.assertEqual(f(99,1000)[0],0)
            self.assertGreater(f(100,1000)[0],0)
            self.assertGreater(f(0,1000)[1],0)

    def test_shared_inputs(self):
        counts=dict(n=1000,harm=500,repair=100,left=0,restored=0,retry=1000)
        for field in ("S2","rle","sparse","burst3"):
            a,_=schemes(("Z",3,1,1000,"link",field),counts)
            self.assertEqual(a["unchecked"],a["tmr"])
            self.assertEqual(a["protected"],[0]*3)
        a,_=schemes(("surface",3,1,1000,"matching","output"),counts)
        self.assertEqual(a["ecc"],a["unchecked"])
        self.assertEqual(a["tmr"],a["protected"])

    def test_cost_and_grid(self):
        self.assertEqual(cost("UF",24,78,132,1)["core_bits"],29)
        self.assertEqual(cost("BP",72,144,432,12)["core_bits"],110)
        self.assertEqual(len(set(schedule("decoder"))),222)
        self.assertEqual(sum(j[-1] for j in schedule("link")),1780)
