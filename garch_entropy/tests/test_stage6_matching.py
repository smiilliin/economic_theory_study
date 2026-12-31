import unittest
import numpy as np
from garch_entropy.stage6_matching import (A,variance_cells,match_vol_cells,joint_original,intersect_risk_levels,group_vertices,common_pair)
from garch_entropy.stage5_matching import (N,vertices,clean_weight,exposure_ew,vol_gradient,covar,TTOL,VTOL,validate_weight)
from garch_entropy.stage3_portfolio import trade

class Stage6MatchingTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(12)
        R=rng.normal(0,.08,(400,N));R[:,-1]=.001
        self.C=covar(R,np.full(len(R),1/len(R)))
        self.ref=clean_weight([.21,.24,.08,.14,.13,.06,1-A],A)
        self.current=clean_weight([.3,.1,.15,.15,.09,.07,1-A],A)
        self.center=exposure_ew(A);self.fee=.001;self.V=vertices(A)
    def test_product_box_simplex(self):
        V=group_vertices([.1,0,.02],[.3,.3,.3],.42)
        self.assertTrue(len(V)>1)
        self.assertTrue(all(abs(x.sum()-.42)<1e-10 for x in V))
        self.assertEqual(group_vertices([.2],[.3],.1),[])
    def test_joint_exact_known_feasible(self):
        T=trade(self.current,self.ref,self.fee)[1];v=vol_gradient(self.C,self.ref)[0]
        cells,cert=variance_cells(self.current,A,self.fee,T,self.C)
        self.assertTrue(cells)
        self.assertTrue(all(cell["low"]<=cell["high"]+VTOL for cell in cells))
        w,d=match_vol_cells(self.current,A,self.fee,T,self.C,cells,self.center,v,cert)
        self.assertTrue(d["matched"])
        self.assertTrue(validate_weight(w,A))
        self.assertLessEqual(abs(trade(self.current,w,self.fee)[1]-T),TTOL)
        self.assertLessEqual(abs(vol_gradient(self.C,w)[0]-v),VTOL)
    def test_joint_infeasible_clipping(self):
        T=trade(self.current,self.ref,self.fee)[1]
        w,d=joint_original(self.current,A,self.fee,T,self.C,self.center,.5,self.V)
        self.assertFalse(d["matched"])
        self.assertEqual(d["feasibility_status"],"certified_outside_union")
        self.assertLessEqual(abs(trade(self.current,w,self.fee)[1]-T),TTOL)
    def test_common_joint(self):
        wr,wb,d=common_pair(self.current,self.current,A,self.fee,self.C,self.ref,self.center,self.V,joint=True)
        self.assertTrue(d["matched"])
        self.assertAlmostEqual(trade(self.current,wr,self.fee)[1],trade(self.current,wb,self.fee)[1],places=7)
        self.assertAlmostEqual(vol_gradient(self.C,wr)[0],vol_gradient(self.C,wb)[0],places=7)
    def test_separate_intervals_not_filled(self):
        one=[{"low":.1,"high":.15},{"low":.2,"high":.25}]
        two=[{"low":.16,"high":.19}]
        self.assertIsNone(intersect_risk_levels(one,two,.18))
        self.assertAlmostEqual(intersect_risk_levels(one,[{"low":.14,"high":.23}],.18),.2)
if __name__=="__main__":unittest.main()
