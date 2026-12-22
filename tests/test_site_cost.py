"""Site-cost plan, block replay, basis duality and decisions on synthetic counts."""
import unittest
from unittest.mock import patch
import faultline.experiments.site_cost as runner
from faultline.sampling import setup, dual
import faultline.analysis.site_cost as analysis
from faultline.analysis.site_cost import cp, interval, minima, analyse, monotonicity, native, reduction
from faultline.analysis.tails import exact


class SiteCost(unittest.TestCase):
    def test_plan(self):
        cells=runner.plan()
        self.assertEqual(len(cells),837)
        self.assertEqual(len({tuple(r) for r in cells}),837)
        self.assertEqual(sum(c[5] for c in cells if c[0]=="baseline"),641780000)
        self.assertEqual(sum(c[5] for c in cells if c[0]=="validation"),641780000)
        self.assertEqual(sum(c[5]//c[6] for c in cells),235398)
        self.assertEqual(sum(k-j for i,c,j,k in runner.jobs(range(837),cells)),235398)

    def test_control(self):
        for b in "XZ":
            c=setup(b,5,3,500).circuit
            self.assertEqual(dual(dual(c)),c)
            self.assertEqual(runner.simulate(["dual",b,5,3,500,512,512],0,2111)["dual"]["mismatches"],0)

    def test_blocks(self):
        modes=("trend","stress","stability","single","baseline","validation")
        cells=[[m,"X",5,1,500,100,100] for m in modes]
        cells[0].extend(["raw_1e-4","raw_1e-3"])
        saved=[]
        for i,c in enumerate(cells):
            # Test seeds are separate from the published ones.
            with patch.object(runner,"SEED",801):
                part=runner.batch(i,c,0,1)
                self.assertEqual(runner.batch(i,c,0,1),part)
                saved.append(part[2])
        with patch.object(analysis,"read",lambda i,c:saved[i]):
            totals,num=reduction(cells)
        self.assertEqual(num,len(cells))
        self.assertIn(("single","X",5,1,500,"rle_swap"),totals)

    def test_synthetic(self):
        data={}
        for mode,b,d,m,p,n,unit,*history in runner.plan():
            labels=dict(single=["S1","S2","pair","rle","sparse","clean"],
                baseline=["clean"],validation=["clean","5","10","20"],
                stress=["S1_"+str(i) for i in range(2,9)]+["S2_"+str(i) for i in range(2,9)]+
                       ["window_S1","window_S2","padding","window","guess","clean"],
                stability=["raw","parity","clean"],dual=[],trend=["low","high"])[mode]
            for label in labels:
                k=int(.003*n)
                h=0
                if label=="S2":
                    h=n//4
                if label.isdigit():
                    h=int(.25*d*m*(d*d-1)*int(label)*1e-6*n)
                data[mode,b,d,m,p,label,*history]=dict(k=k+h,harm=h,repair=0,n=n,upper_only=False,
                    up=h,down=0,one_n=h*4,one_k=h,one_clean=0,flips=h*4,multi_k=0,multi_clean=0)
        r=analyse(data)
        self.assertEqual(len(r["curves"]),60)
        self.assertEqual(len(r["law"]),600)
        self.assertEqual(len(monotonicity(data)),1797)
        self.assertEqual(len(native(data)),895)

    def test_bounds(self):
        self.assertEqual(cp(0,50)[0],0.)
        for k,n in ((0,50),(1,50),(120,4000),(50,50)):
            for x,y in zip(cp(k,n,1e-5),exact(k,n,1e-5)):
                self.assertAlmostEqual(x,y,places=9)
        self.assertEqual(interval(.81,1.04,.85,1.15),"unresolved")
        self.assertEqual(interval(.85,1.15,.85,1.15),"supported")
        self.assertEqual(interval(1.16,1.22,.85,1.15),"contradicted")
        points={3:(.1,.09,.11),5:(.2,.18,.23)}
        self.assertEqual(minima(points,points,True)["decision"],"contradicted")
        self.assertEqual(minima(points,points,False)["decision"],"supported")
        points[5]=(.12,.1,.14)
        self.assertEqual(minima(points,points,True)["decision"],"unresolved")
