import unittest
import numpy as np
from garch_entropy.stage7_allocate import allocate,covariance_calibrate,linear_scenarios
from garch_entropy.stage5_risk import covariance,allocate as prior

class TestStage7Allocator(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(719)
        self.R=rng.normal(.004,.07,(512,7));self.R[:,-1]=.003
        self.p=np.full(len(self.R),1/len(self.R))
        self.m=np.array([.8,1.25,.9,1.1,.7,1.3]);self.b=np.ones(6)/6
    def test_covariance_and_mean(self):
        rt,d=linear_scenarios(self.R,self.p,self.m)
        self.assertTrue(d["support_valid"])
        np.testing.assert_allclose(self.p@rt,self.p@self.R,atol=1e-13)
        np.testing.assert_allclose(covariance(rt,self.p),covariance_calibrate(covariance(self.R,self.p),np.r_[self.m,1.]),atol=1e-13)
        np.testing.assert_array_equal(rt[:,-1],self.R[:,-1])
    def test_rp_identity(self):
        a=6/7
        w,_=allocate(self.R,self.p,self.m,"A3",exposure=a,cap=1.)
        z,d=allocate(self.R,self.p,self.m,"A4",exposure=a,cap=1.)
        v=w[:-1]/a/np.sqrt(self.m);expected=np.r_[a*v/v.sum(),1-a]
        np.testing.assert_allclose(z,expected,atol=2e-6)
        self.assertLess(d["risk_budget_l1_calibrated"],1e-5)
    def test_common_scaling(self):
        for original,calib in (("A1","A2"),("A3","A4")):
            a,_=allocate(self.R,self.p,np.ones(6),original)
            b,_=allocate(self.R,self.p,np.full(6,2.),calib)
            np.testing.assert_allclose(a,b,atol=2e-6)
    def test_prior_exact(self):
        for kind,old in (("A1","minvar"),("A3","riskparity")):
            w,_=allocate(self.R,self.p,np.ones(6),kind)
            v,_=prior(self.R,self.p,old,exposure=6/7)
            np.testing.assert_allclose(w,v,atol=1e-7)
    def test_all_policies(self):
        for kind in ("A0","A1","A2","A3","A4","A5","A6","A7","A8"):
            w,d=allocate(self.R,self.p,self.m,kind,budget=np.array([.08,.13,.2,.2,.22,.17]))
            self.assertAlmostEqual(w.sum(),1.,10,kind)
            self.assertLessEqual(w[:-1].max(),.3000001,kind)
            self.assertTrue(np.isfinite(w).all())
            self.assertGreaterEqual(w.min(),-1e-9)
            self.assertAlmostEqual(w[-1],1-6/7,10)
    def test_outer_risk(self):
        for kind in ("A2","A4","A6"):
            w,d=allocate(self.R,self.p,self.m,kind,outer="vol8",outer_risk="calibrated")
            self.assertLessEqual(d["vol_calibrated"],.08*np.sqrt(21/252)+1e-6)
            self.assertLessEqual(w[:-1].max(),.3000001)
            self.assertAlmostEqual(w.sum(),1.,10)
    def test_invalid_support_separate(self):
        R=self.R.copy();R[0,0]=-.9;m=self.m.copy();m[0]=4.
        rt,d=linear_scenarios(R,self.p,m)
        self.assertLess(rt[0,0],-1.)
        self.assertFalse(d["support_valid"])
        w,d=allocate(R,self.p,m,"A4")
        self.assertFalse(d["support_valid"])
        self.assertTrue(np.isnan(d["cvar_calibrated"]))
        with self.assertRaises(ValueError):allocate(R,self.p,m,"A6")
        w,d=allocate(R,self.p,m,"A6",scenario_transform="log")
        self.assertTrue(d["support_valid"])
    def test_correlation_shrink(self):
        w,d=allocate(self.R,self.p,self.m,"A4",corr_shrink=.25)
        self.assertTrue(d["support_valid"])
        self.assertLess(d["covariance_correlation_error"],1e-9)
        self.assertLess(d["scenario_covariance_error"],1e-9)
    def test_information_budget_required(self):
        with self.assertRaises(ValueError):allocate(self.R,self.p,self.m,"A7")
    def test_zero_and_cap_boundary(self):
        w,d=allocate(self.R,self.p,self.m,"A4",exposure=0.)
        np.testing.assert_array_equal(w,np.r_[np.zeros(6),1.])
        w,d=allocate(self.R,self.p,self.m,"A4",exposure=.6,cap=.1)
        np.testing.assert_allclose(w,np.r_[np.full(6,.1),.4],atol=1e-12)

if __name__=="__main__":unittest.main()

