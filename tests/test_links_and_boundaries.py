"""Compressed links against a bit-by-bit reference, packed memories, stability and windowed decoding."""
import unittest
from itertools import product

import numpy as np

from faultline import memory
from faultline.syndrome import setup, toggle, convert, decode, link, words, rate
from faultline.boundaries import prepare, stress, stability, Windows, parity_patch


def reference(bits, flip, rle):
    n = len(bits)
    events = list(np.flatnonzero(bits)) + [n]
    wire = []
    prev = -1
    for pos in events:
        value = pos-prev-1 if rle else pos
        wire.extend((value >> i) & 1 for i in range(n.bit_length()))
        prev = pos
    parity = sum(wire) % 2
    wire[flip] ^= 1
    assert parity != sum(wire) % 2
    decoded = np.zeros(n, bool)
    seen = []
    for start in range(0,len(wire),n.bit_length()):
        value = sum(v << i for i,v in enumerate(wire[start:start+n.bit_length()]))
        if rle:
            value += (seen[-1]+1 if seen else 0)
        seen.append(value)
        if value < n:
            decoded[value] ^= True
    return decoded, seen[-1] != n or any(a >= b for a,b in zip(seen,seen[1:]))


class Experiments(unittest.TestCase):
    def test_codec_exhaustive(self):
        for n in range(1,8):
            frames = [(x,i) for x in product((0,1), repeat=n)
                      for i in range((1+sum(x))*n.bit_length())]
            det = np.packbits([x for x,i in frames], axis=1, bitorder="little")
            frame = words(det,n)
            for rle in (True,False):
                actual,bad = link(det,n,frame,np.array([i for x,i in frames]),rle)
                expected,malformed = zip(*(reference(x,i,rle) for x,i in frames))
                np.testing.assert_array_equal(bad,malformed)
                np.testing.assert_array_equal(actual,np.packbits(expected,axis=1,bitorder="little"))

    def test_packed_memory(self):
        for basis in "XZ":
            for m in (1,3):
                p = setup(basis,5,m,2000)
                if m == 1:
                    self.assertEqual(p.circuit,memory(basis,5,.002))
                raw = p.circuit.compile_sampler(seed=24).sample(2000)
                packed = np.packbits(raw,axis=1,bitorder="little")
                rows = np.arange(len(raw))
                flips = np.random.default_rng(72).integers(p.n_syn,size=len(rows))
                toggle(packed,rows,flips)
                raw[rows,flips] ^= True
                plain = p.convert(raw)
                packed_det,obs = convert(p,packed)
                np.testing.assert_array_equal(packed_det,np.packbits(plain[0],axis=1,bitorder="little"))
                np.testing.assert_array_equal(decode(p,packed_det,obs),p.decode(*plain,137))

    def test_rate_against_dense_mask(self):
        p = setup("Z",7,3,3000)
        n = 5000
        streams = np.random.SeedSequence(727).spawn(5)
        results = rate(p,n,streams)
        seed = int(streams[0].generate_state(1,dtype=np.uint64)[0])
        det,obs = p.circuit.compile_detector_sampler(seed=seed).sample(n,separate_observables=True)
        for i,ppm in enumerate([5,10,20],1):
            rng = np.random.default_rng(streams[i])
            k = rng.binomial(det.size,ppm/1e6)
            mask = np.zeros_like(det,order="C")
            mask.flat[rng.choice(det.size,k,replace=False)] = True
            wrong = p.decode(det ^ mask,obs,n)
            row = results[str(ppm)]
            self.assertEqual(row["k"],wrong.sum())
            self.assertEqual(row["multi_k"],wrong[mask.sum(axis=1)>1].sum())

    def test_stability(self):
        for basis in "XZ":
            p,stars = prepare("stability",basis,5,1,2000)
            self.assertEqual(len(p.circuit.shortest_graphlike_error()),5)
            c,n = parity_patch(basis,5,5,0)
            raw = c.compile_sampler(seed=21).sample(512)
            self.assertFalse((raw[:,:stars].sum(axis=1)%2).any())
            self.assertTrue(raw[:,:stars].any())
            det,obs = p.convert(raw)
            self.assertFalse(det.any() or obs.any())
            raw[:,0] ^= True
            changed,after = p.convert(raw)
            self.assertTrue(after.all())
            self.assertTrue(np.all(changed.sum(axis=1)==1))
            self.assertFalse(p.decode(changed,after,512).any())
            raw[:,np.arange(stars+(5-1)**2,n,stars+(5-1)**2)] ^= True
            changed,after = p.convert(raw)
            self.assertFalse(changed.any())
            self.assertTrue(after.all())
            self.assertEqual(stability((p,stars),512,np.random.SeedSequence(42).spawn(24))
                             ["parity"]["n"],512)

    def test_windows(self):
        for basis in "XZ":
            p,windows = prepare("stress",basis,5,3,2000)
            det,_ = p.circuit.compile_detector_sampler(seed=143).sample(1000,separate_observables=True)
            expected = p.decoder.decode_batch(det)[:,0]
            np.testing.assert_array_equal(Windows(p,16,1).predict(det),expected)
            self.assertEqual(len(windows.windows),3)
            coords = p.circuit.get_detector_coordinates()
            cross = [(a,b) for a,b,meta in p.decoder.edges() if b is not None and
                     {coords[a][2],coords[b][2]} in ({4,5},{9,10})]
            self.assertTrue(cross)
            syndromes = np.zeros((len(cross),p.n_syn),bool)
            for i,(a,b) in enumerate(cross):
                syndromes[i,[a,b]] = True
            np.testing.assert_array_equal(windows.predict(syndromes),
                                          p.decoder.decode_batch(syndromes)[:,0])
            test = stress((p,windows),100,np.random.SeedSequence(72).spawn(24))
            self.assertEqual(test["clean"],test["padding"])
            self.assertEqual(len(test),20)

if __name__ == "__main__":
    unittest.main()
