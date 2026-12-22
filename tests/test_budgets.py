"""Rate limits, suppression intervals, the energy model and replay of suppression blocks."""
from itertools import product
from math import comb
import unittest

from faultline.analysis.rate_limits import relative,suppression,exact,qubits
from faultline.analysis.budgets import cap,energy
from faultline.experiments.suppression import block


class Budgets(unittest.TestCase):
    def test_root(self):
        for w,h,b in product((1,2,400,500000),(0.,.3,1.),(1e-12,1e-6)):
            e=cap(w,h,b)
            if w==1 and h==0:
                self.assertEqual(e,1)
            else:
                self.assertAlmostEqual((w*h*e+comb(w,2)*e**2)/b,1)
        self.assertIsNone(cap(1,1,-1e-9))

    def test_pair_bound(self):
        for n in range(2,10):
            e=cap(n,0,1e-6)
            actual=sum(comb(n,k)*e**k*(1-e)**(n-k) for k in range(2,n+1))
            self.assertLessEqual(actual,1e-6+1e-17)

    def test_paired(self):
        self.assertEqual(relative((.25,.5),(0,.125),(0,.125)),(.5,1.5))
        self.assertEqual(suppression((1,4),(1,4),2),[.5,2.])
        self.assertEqual(relative((.25,.5),(0,0),(.125,.125)),(.5,.75))

    def test_limits(self):
        self.assertEqual(exact(99,200,.01)[0],0)
        self.assertGreater(exact(100,200,.01)[0],0)
        self.assertEqual(exact(200,200,.01)[1],1)
        self.assertEqual(qubits(5)-qubits(3),32)

    def test_cost(self):
        for name,s in (("thermal",0),("CMOS",.005),("CMOS",.05)):
            costs=[energy(e,name,s,1) for e in (1e-16,1e-12,1e-6,.001,.0046)]
            self.assertTrue(all(a>b>0 for a,b in zip(costs,costs[1:])))

    def test_replay(self):
        for job in (("X",3,0),("Z",7,0)):
            self.assertEqual(block(job),block(job,parts=3,control=True))
