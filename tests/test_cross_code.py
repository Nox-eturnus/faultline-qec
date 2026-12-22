"""Code families, interventions and tie handling in the cross-code comparison."""
import unittest
import numpy as np
from faultline.decoders.validation import reference
from faultline.decoders import interfaces as internals
from faultline.codes import memory
from faultline.analysis.cross_code import orders,possibilities,bounds,risk
from faultline.experiments.cross_code import grid,streams


def cases():
    for kind in ("surface","toric","colour","bicycle"):
        for d in ((72,144) if kind=="bicycle" else (5,7)):
            yield memory(kind,d,20000)


class Transfer(unittest.TestCase):
    def setUp(self):
        self.before=internals.LIB

    def tearDown(self):
        internals.LIB=self.before

    def test_grid(self):
        self.assertEqual(len(set(grid())),944)
        self.assertEqual(len({streams(k)[0] for k in grid()}),944)

    def test_individual_errors(self):
        for a in cases():
            s=a.matrix.T.copy()
            self.assertFalse(a.project(s)[1].any())
            if a.kind=="bicycle":
                y,_=a.bp(s)
                np.testing.assert_array_equal(y,np.eye(len(s),dtype=np.uint8))
                masks=np.zeros((len(s),12,len(a.g.col)),np.uint8)
                np.testing.assert_array_equal(y,a.g.decode(s,4,masks=masks)[0])
                pred=y@a.obs%2
            elif a.kind=="colour":
                pred=a.colour(s)
            else:
                pred=a.g.plain.decode_batch(s)[:,0]
            np.testing.assert_array_equal(pred,a.obs)

    def test_raw_cancellation(self):
        for a in cases():
            raw,s,t=a.sample(10000,827)
            m=a.m
            idx=np.arange(len(s))
            z=np.random.default_rng(63).integers(m,size=len(s))
            original=raw.copy()
            raw[idx,z]^=True
            delta,out=a.convert.convert(measurements=raw,separate_observables=True)
            s[idx,z]^=1
            s[idx,z+m]^=1
            np.testing.assert_array_equal(delta,s)
            np.testing.assert_array_equal(t,out[:,0])
            raw[idx,z]^=True
            np.testing.assert_array_equal(raw,original)

    def test_invalid_completion(self):
        for a in cases():
            changed,invalid=a.project(np.eye(a.width,dtype=np.uint8))
            self.assertTrue(np.all(invalid==(a.kind in ("toric","bicycle"))))
            np.testing.assert_array_equal(a.project(changed)[0],changed)
            np.testing.assert_array_equal(changed[:,a.select],np.eye(a.width)[:,a.select])
            if a.kind=="bicycle":
                y,_=a.bp(changed)
                np.testing.assert_array_equal(y@a.matrix.T%2,changed)
            if a.kind=="toric":
                y=a.edge.decode_batch(changed)
                np.testing.assert_array_equal((a.g.h@y.T).T%2,changed)

    def test_uf_reference(self):
        for d in (3,5,7):
            a=memory("surface",d,20000)
            if d==3:
                s=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1)
            else:
                _,s,_=a.sample(1200,921)
            y,tr=a.uf(s)
            self.assertFalse(tr.any())
            edges=a.g.ends.tolist()
            for v,out in zip(s.tolist(),y):
                self.assertEqual(reference(v,edges),set(np.flatnonzero(out)))

    def test_structural_tie(self):
        self.assertEqual(len(orders(5)[0]),540)
        v=[[0,.1,.2],[0,.7,.8],[0,.4,.5],[0,.7,.8],[0,.9,1]]
        self.assertEqual(len(possibilities(v,True)),1)
        self.assertEqual(len(possibilities(v,False)),3)
        v[3][1]=.8
        self.assertEqual(len(possibilities(v,False)),2)

    def test_signed_sparse(self):
        self.assertEqual(bounds(99,1000)[0],0)
        self.assertGreater(bounds(100,1000)[0],0)
        self.assertLess(risk(dict(n=1000,harm=2,repair=100),"")[0],0)

