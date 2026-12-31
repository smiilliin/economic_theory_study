import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.optimize import linprog
from garch_entropy.stage5_entropy import (allocate,objective,smooth_denominator,
    kkt_diagnostics,capped_projection,_linearized_gap,coefficients)
from garch_entropy.stage3_portfolio import solve_target

class TestStage5Entropy(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(419)
        self.R=rng.normal(.006,.06,(200,7));self.R[:,-1]=.003+rng.normal(0,.0005,200)
        self.p=np.full(len(self.R),1/len(self.R))
        self.old=np.array([.1,.2,.1,.1,.03,.07,.4]);self.ref=np.full(7,1/7)
    def test_gradient(self):
        w=np.full(7,1/7)
        for kind in ("reference","temporal","double","l1","l2","cost_only"):
            for fee in (0.,.001):
                x=np.r_[w,np.abs(w-self.old)+.01] if fee or kind=="l1" else w
                args=(self.R,self.p,self.old,self.ref,kind,.013,.007,fee,1e-6,4.)
                f=lambda z:objective(z,*args)[0]
                analytic=objective(x,*args)[1]
                np.testing.assert_allclose(analytic,approx_derivative(f,x).ravel(),atol=2e-8,err_msg=kind)
    def test_constraints_certificate(self):
        for kind in ("reference","temporal","double","l1","l2","cost_only"):
            w,d=allocate(self.R,self.p,self.old,self.ref,kind,alpha=.02,beta=.015)
            self.assertAlmostEqual(w.sum(),1,12)
            self.assertTrue((w>=0).all(),kind);self.assertLessEqual(w[:-1].max(),.3000001,kind)
            self.assertLessEqual(d["linearized_optimality_gap"],1e-5,kind)
            self.assertLessEqual(d["kkt_primal"],1e-7,kind)
            self.assertTrue(d["numerically_certified"],kind)
            self.assertLess(d["epigraph_slack"],1e-7,kind)
    def test_zero_anchors_no_mutation(self):
        old=np.r_[np.zeros(6),1.];ref=np.array([.3,.3,.3,0,0,0,.1]);old0=old.copy();ref0=ref.copy()
        for floor in (1e-8,1e-6,1e-4):
            w,d=allocate(self.R,self.p,old,ref,"double",alpha=.003,beta=.003,floor=floor)
            self.assertTrue(np.isfinite(d["objective"]))
            self.assertTrue((w>0).all())
            self.assertEqual(d["reference_zero_count"],3);self.assertEqual(d["current_zero_count"],6)
        np.testing.assert_array_equal(old,old0);np.testing.assert_array_equal(ref,ref0)
    def test_zero_coeff_reproduces_pure_or_cost_only(self):
        base,d=allocate(self.R,self.p,self.old,self.ref,"cost_only",fee=0.)
        legacy,_=solve_target(self.R,self.p,"crra",fee=0.)
        np.testing.assert_allclose(base,legacy,atol=1e-4)
        cost,_=allocate(self.R,self.p,self.old,self.ref,"cost_only",fee=.001)
        w,_=allocate(self.R,self.p,self.old,self.ref,"double",alpha=0.,beta=0.,fee=.001)
        np.testing.assert_allclose(w,cost,atol=1e-9)
    def test_high_temporal_reduces_l1(self):
        lo,_=allocate(self.R,self.p,self.old,self.ref,"cost_only",fee=.001)
        hi,d=allocate(self.R,self.p,self.old,self.ref,"temporal",beta=.1,fee=.001)
        self.assertLess(np.abs(hi-self.old).sum(),np.abs(lo-self.old).sum())
        self.assertAlmostEqual(d["cost_penalty"],.001*np.abs(hi-self.old).sum(),12)
    def test_partial_and_cap(self):
        raw,_=allocate(self.R,self.p,self.old,self.ref,"cost_only",fee=0.)
        w,d=allocate(self.R,self.p,self.old,self.ref,"partial",eta=.25)
        np.testing.assert_allclose(w,.75*self.old+.25*raw,atol=1e-10)
        self.assertFalse(d["kkt_applicable"]);self.assertTrue(np.isnan(d["kkt_residual"]))
        drift=np.array([.4,.1,.1,.1,.1,.1,.1])
        w,d=allocate(self.R,self.p,drift,self.ref,"partial",eta=.1)
        self.assertLessEqual(w[:-1].max(),.30000001)
        self.assertTrue(d["forced_cap_projection"])
    def test_cap_ablation(self):
        R=np.tile(np.array([.15,.01,.01,.01,.01,.01,.001]),(10,1));p=np.full(10,.1)
        a,_=allocate(R,p,self.old,self.ref,"cost_only",fee=0.)
        b,_=allocate(R,p,self.old,self.ref,"cost_only",fee=0.,cap=1.)
        self.assertAlmostEqual(a[0],.3,7)
        self.assertAlmostEqual(b[0],1.,7)
    def test_linearized_gap_vs_lp(self):
        rng=np.random.default_rng(17);n=7;g=rng.normal(0,.1,n);c=.015
        w=capped_projection(rng.uniform(0,1,n));hi=np.r_[np.full(n-1,.3),1.]
        A=np.block([[np.eye(n),-np.eye(n)],[-np.eye(n),-np.eye(n)]])
        r=linprog(np.r_[g,np.full(n,c)],A_ub=A,b_ub=np.r_[self.old,-self.old],
            A_eq=np.r_[np.ones(n),np.zeros(n)][None,:],b_eq=[1.],
            bounds=list(zip(np.zeros(n),hi))+[(0,1)]*n,method="highs")
        self.assertTrue(r.success)
        actual=g@w+c*np.abs(w-self.old).sum()-r.fun
        self.assertAlmostEqual(actual,_linearized_gap(w,g,self.old,c,hi,np.zeros(n)),12)
    def test_objective_components(self):
        w,d=allocate(self.R,self.p,self.old,self.ref,"double",alpha=.014,beta=.008)
        z=d["negative_utility"]+d["reference_penalty"]+d["temporal_penalty"]+d["cost_penalty"]
        self.assertAlmostEqual(d["objective"],z,12)
    def test_invalid(self):
        with self.assertRaises(ValueError):allocate(self.R,self.p,self.old,self.ref,"double",floor=0)
        with self.assertRaises(ValueError):allocate(self.R,self.p,self.old,self.ref,"l1",beta=-.1)

if __name__=="__main__":unittest.main()

