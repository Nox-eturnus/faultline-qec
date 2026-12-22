"""Sampling plan and decision rules for decoder faults. All numerical examples are synthetic."""
from math import exp
from unittest import TestCase
import numpy as np
from faultline.experiments.decoder_faults import MAIN, EXTRA, config, plan, seed, permutation, path
from faultline.analysis.decoder_faults import classify, interval, paired, decide, fit, prior, ratio, field


class Sampling(TestCase):
    def test_allocation(self):
        self.assertEqual(len({path(j) for j in plan()}),1862)
        self.assertEqual(len({seed(d,b) for d in (15,17) for b in range(120)}),240)
        self.assertEqual(set(MAIN)|set(EXTRA),set(range(1,265)))
        self.assertFalse(set(MAIN)&set(EXTRA))
        self.assertEqual(26398//100,263)
        self.assertEqual(sum(1000 if j[0]=="screen" else 10000 for j in plan()
                             if j[0] in ("line","random","screen")),5286000)

    def test_prefixes(self):
        cfg=config()
        self.assertEqual(len({tuple(permutation(b)) for b in range(12)}),12)
        for b in range(12):
            prefix=permutation(b)
            self.assertEqual(len(set(prefix)),264)
            self.assertEqual(prefix,cfg["layouts"][b])

    def test_proved_requires_zero(self):
        self.assertEqual(classify(0,200000,True)["kind"],"proof")
        with self.assertRaises(AssertionError):
            classify(1,200000,True)
        self.assertEqual(classify(0,200000)["kind"],"upper")
        self.assertEqual(classify(0,10000)["kind"],"fail")

    def test_precision_branches(self):
        self.assertEqual(classify(99,200000)["kind"],"upper")
        self.assertEqual(classify(100,200000)["kind"],"upper")
        self.assertEqual(classify(100,200000)["bounds"][0],0.)
        self.assertEqual(classify(200,200000)["kind"],"relative")
        self.assertEqual(classify(100,10000)["kind"],"fail")
        for k in range(151):
            self.assertNotEqual(classify(k,200000)["kind"],"fail")

    def test_strictness(self):
        self.assertEqual(decide((.19,.2)),"support")
        self.assertEqual(decide((.20,.3)),"unresolved")
        self.assertEqual(decide((.90,.99),True),"unresolved")
        self.assertEqual(decide((.8,.9),True),"contradict")
        self.assertEqual(ratio([.1,.2],[0,.25]),(.4,float("inf")))

    def test_interval_limits(self):
        for n in (1000,3000,10000,120000,200000,1200000):
            for k in (0,1,99,100,n//2,n-1,n):
                lo,hi=interval(k,n)
                self.assertTrue(0<=lo<=k/n<=hi<=1)
                self.assertEqual(interval(k,n,True)[0]==0,k<100)

    def test_harm_repair_symmetry(self):
        plus=paired(dict(harm=177,repair=16,n=3000))
        minus=paired(dict(harm=16,repair=177,n=3000))
        np.testing.assert_allclose(plus,-np.array(minus[::-1]))
        self.assertGreater(plus[0],0)

    def test_unobserved_output_change(self):
        counts=dict(n=200000,masked=200000,visible=0,harmless=0,silent=0,
                    harm=0,repair=0,wrong=0,clean=10,faulty=10,width=20)
        r=field("uf",3,1000,"growth0",[counts])
        self.assertEqual(r["decision"],"unresolved")
        self.assertEqual(r["risk_bounds"],[0.,1.])

    def test_shape_certificate(self):
        line=[]
        for k in range(1,17):
            center=exp(-7+.01*k+.8*max(k-12,0))
            line.append(dict(k=k,risk=[center*.99,center*1.01]))
        base=[exp(-7.01),exp(-6.99)]
        data={"line":line,"shape":{"single":fit(line,base,False),"hinge":fit(line,base,True)}}
        self.assertGreater(data["shape"]["single"]["gap"],.5)
        self.assertAlmostEqual(data["shape"]["hinge"]["gap"],0)

    def test_rate_rise_is_not_the_power_law(self):
        counts=dict(n=120000,masked=119700,visible=0,harmless=100,silent=200,
                    clean=120,faulty=320,wrong=200,harm=200,repair=0)
        r=prior("line",16,[counts],[.0009,.0011],[1.5,2.])
        self.assertEqual(r["decision"],"contradict")
        self.assertEqual(r["sign"],"increase")
