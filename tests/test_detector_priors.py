"""Fault-aware matching graphs: mechanisms, boundary geometry, replay and inference."""
import unittest
from itertools import product
import math

import numpy as np
import stim
from scipy.stats import binomtest

import faultline.experiments.detector_priors as study
from faultline.analysis.detector_priors import component, difference, gain, scaling, TAIL
from faultline.detector_models import decoder, extended, geometry, mechanisms, predict, raw_supports
from faultline.syndrome import setup


class ModelTests(unittest.TestCase):
    def test_s1_columns(self):
        for b,d,m in product('XZ',(3,5),(1,3)):
            p = setup(b,d,m,1000)
            raw = np.eye(p.n_syn,p.circuit.num_measurements,dtype=bool)
            det,obs = p.convert(raw)
            self.assertFalse(obs.any())
            expected = [np.flatnonzero(x).tolist() for x in det]
            self.assertEqual(raw_supports(p),expected)
            dem = mechanisms(p,'S1',1e-5)
            self.assertEqual([[t.val for t in x.targets_copy()] for x in dem],expected)
            self.assertEqual(len(extended(p,'S1',1e-5).shortest_graphlike_error()),d)

    def test_graph_and_boundary(self):
        for b,d,m in product('XZ',(3,5),(1,3)):
            p = setup(b,d,m,500)
            n = p.n_syn
            near,edge,layer = geometry(p.circuit,b,d)
            self.assertEqual(near.mean(),(m*d+1)/(4*m*d))
            np.testing.assert_array_equal(edge,layer==1)
            eps = 2e-5
            g = decoder(extended(p,'S2',eps))
            self.assertEqual(g.num_detectors,n)
            # Independent parity composition on parallel edges. The physical
            # logical explanation dominates when a physical boundary exists.
            original = {i:t for i,j,t in p.decoder.edges() if j is None}
            edges = {i:t for i,j,t in g.edges() if j is None}
            self.assertEqual(len(edges),n)
            for i,t in edges.items():
                old = original.get(i,dict(error_probability=0,fault_ids=set()))
                r = old['error_probability']
                q = r + eps - 2*r*eps
                self.assertEqual(old['fault_ids'],t['fault_ids'])
                self.assertAlmostEqual(math.log((1-q)/q),t['weight'],places=7)
                if 0 in t['fault_ids']:
                    self.assertTrue(edge[i])
                    self.assertGreater(r,eps)
            dem = extended(p,'S2',eps)
            self.assertEqual(len(dem.shortest_graphlike_error()),2)
            pure = mechanisms(p,'S2',eps).flattened()
            self.assertEqual(pure.num_observables,0)
            self.assertEqual([x.targets_copy() for x in pure],[[stim.target_relative_detector_id(i)] for i in range(n)])

    def test_zero_and_batch(self):
        for b in 'XZ':
            p = setup(b,7,1,5000)
            det = p.circuit.compile_detector_sampler(seed=332).sample(201,bit_packed=True)
            for site in ['S1','S2']:
                g = decoder(extended(p,site,0))
                compare = np.concatenate([predict(g,x) for x in np.array_split(det,5)])
                np.testing.assert_array_equal(compare,predict(p.decoder,det))

    def test_schedule_and_replay(self):
        plan = study.config()
        self.assertEqual(len(plan['cells']),200)
        self.assertEqual(sum(c[-1] for c in plan['cells']),33280000)
        cell = ['X',5,1,500,8000]
        _,both = study.simulate(2001,cell,[0,1])
        _,second = study.simulate(2001,cell,[1])
        self.assertEqual(second[1],both[1])
        self.assertNotEqual(both[0]['sha256'],both[1]['sha256'])


class InferenceTests(unittest.TestCase):
    def test_sparse(self):
        for k in (0,99,100,500,1000):
            ci = binomtest(k,1000).proportion_ci(1-2*TAIL)
            c = component(k,1000)
            self.assertAlmostEqual(c['lo'],0 if k<100 else ci.low)
            self.assertAlmostEqual(c['hi'],ci.high)
            self.assertEqual(c['upper_only'],k<100)

    def test_decisions(self):
        u = difference([30000,200],100000)
        a = difference([2000,200],100000)
        self.assertEqual(gain(u,a,3)['decision'],'supported')
        self.assertEqual(gain(u,u,3)['decision'],'contradicted')
        self.assertEqual(gain(u,u,1)['decision'],'unresolved')
        def point(v):
            return dict(value=v,lo=v,hi=v)
        self.assertEqual(scaling(point(9),point(21))['decision'],'linear')
        self.assertEqual(scaling(point(81),point(441))['decision'],'quadratic')
        self.assertEqual(scaling(point(0),point(441))['decision'],'unresolved')


if __name__ == '__main__':
    unittest.main()
