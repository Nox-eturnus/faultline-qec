"""Decoder kernels against independent references, register faults and the output checker."""
import unittest
import numpy as np
from faultline.decoders.interfaces import Surface, Bicycle
from faultline.decoders.common import fates
from faultline.decoders.union_find import inspect
from faultline.decoders.neural import flip
from faultline.decoders.belief_propagation import rate_masks
from faultline.decoders.validation import reference


def min_sum_reference(g,syndrome,field,position):
    # Independent Python implementation, recomputing each excluded minimum.
    def flip_word(x):
        raw=(int(x) ^ (1<<(position%6)))%64
        return raw if raw<32 else raw-64
    channel=np.full(g.n,g.llr)
    if field==2:
        channel[position//6]=flip_word(channel[position//6])
    v=channel[g.col]
    if field==1:
        v[position//6]=flip_word(v[position//6])
    for iteration in range(12):
        incoming=v.reshape(-1,6)
        out=np.empty_like(incoming)
        for j in range(6):
            others=np.delete(incoming,j,axis=1)
            negative=(syndrome+(others<0).sum(axis=1))%2
            out[:,j]=(1-2*negative)*((3*np.abs(others).min(axis=1)+2)//4)
        c=out.ravel()
        if iteration==0 and field==5:
            c[position//6]=flip_word(c[position//6])
        total=channel.copy()
        np.add.at(total,g.col,c)
        y=(total<0).astype(np.uint8)
        if np.array_equal(g.h@y%2,syndrome):
            return y
        v=np.clip(total[g.col]-c,-32,31)
    return None


class Internals(unittest.TestCase):
    def test_empty_growth_and_pointer(self):
        g=Surface(3,1000)
        pos=np.arange(g.e,dtype=np.int32)
        blank=np.zeros((g.e,g.n),np.uint8)
        for bit in (0,1):
            y,trap=g.uf(blank,3,bit,pos)
            self.assertFalse(y.any() or trap.any())
        pos=np.arange(g.n,dtype=np.int32)
        _,trap=g.uf(blank[:g.n],2,4,pos)
        np.testing.assert_array_equal(trap,(pos^16)>=g.n)

    def test_checker_every_correction_bit(self):
        for d in (3,5):
            g=Surface(d,5000)
            s,_=g.sample(128,915+d)
            for y in (g.uf(s)[0],g.matching(edges=True).decode_batch(s)):
                self.assertFalse(inspect(g,y,s)[1].any())
                # Linearity makes each residual independent of the clean correction.
                idx=np.arange(g.e)%len(s)
                faulty=y[idx]^np.eye(g.e,dtype=np.uint8)
                self.assertTrue(inspect(g,faulty,s[idx])[1].all())
                np.testing.assert_array_equal((g.h@faulty.T).T%2^s[idx],g.h.toarray().T)
            edges=g.ends.tolist()
            for row,y in zip(s.tolist(),g.uf(s)[0]):
                self.assertEqual(reference(row,edges),set(np.flatnonzero(y)))

    def test_bp_reference_and_fallback(self):
        for n in (72,144):
            g=Bicycle(n,50000)
            gen=np.random.default_rng(n)
            x=(gen.random((50,n))<.05).astype(np.uint8)
            s=x@g.h.T%2
            for field,width in ((0,1),(1,6*len(g.col)),(2,6*n),(5,6*len(g.col))):
                pos=gen.integers(width,size=len(x),dtype=np.int32)
                y,osd=g.decode(s,field,pos)
                np.testing.assert_array_equal(y@g.h.T%2,s)
                for i,row in enumerate(s):
                    ref=min_sum_reference(g,row,field,int(pos[i]))
                    self.assertEqual(ref is None,bool(osd[i]))
                    if ref is not None:
                        np.testing.assert_array_equal(y[i],ref)

    def test_zero_rate_and_decision_register(self):
        for n in (72,144):
            g=Bicycle(n,20000)
            s=g.h.T.copy()
            masks,k=rate_masks(g,0,n,np.random.default_rng(123))
            self.assertEqual(k,0)
            clean=g.decode(s)[0]
            np.testing.assert_array_equal(clean,g.decode(s,4,masks=masks)[0])
            y=g.decode(s,3,np.arange(n,dtype=np.int32))[0]
            np.testing.assert_array_equal((clean^y)@g.h.T%2,s)
            self.assertTrue((s.sum(axis=1)==3).all())

    def test_quantized_flip(self):
        values=np.zeros((8,1),np.int8)
        flip(values,np.arange(8))
        self.assertEqual(values[:,0].tolist(),[1,2,4,8,16,32,64,-128])
        flip(values,np.arange(8))
        self.assertFalse(values.any())

    def test_four_fates(self):
        changed=np.array([False,True,True,True])
        invalid=np.array([False,True,False,False])
        logical=np.array([False,False,False,True])
        r=fates(changed,invalid,logical,logical,np.zeros(4,bool))
        self.assertEqual([r[k] for k in ("masked","visible","harmless","silent")],[1]*4)
        self.assertEqual((r["harm"],r["repair"],r["wrong"]),(0,1,0))

if __name__=="__main__":
    unittest.main()
