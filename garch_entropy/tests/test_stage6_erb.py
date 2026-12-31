import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from garch_entropy.stage6_erb import (allocate,risk_contributions,risk_contribution_jacobian,objective,contribution_metrics)
from garch_entropy.stage5_risk import _riskparity

class TestStage6ERB(unittest.TestCase):
    def setUp(self):
        vols=np.array([.05,.07,.06,.09,.08,.1])
        corr=np.full((6,6),.3);np.fill_diagonal(corr,1.)
        self.S=corr*np.outer(vols,vols)
        self.b=np.full(6,1/6);self.old=np.r_[np.zeros(6),1.]
    def test_rc_jacobian(self):
        v=np.full(6,1/6)
        J=risk_contribution_jacobian(self.S,v)
        num=approx_derivative(lambda x:risk_contributions(self.S,x),v)
        np.testing.assert_allclose(J,num,atol=2e-8)
        self.assertAlmostEqual(risk_contributions(self.S,v).sum(),1.,12)
    def test_entropy_gradient(self):
        v=np.array([.12,.22,.17,.14,.17,.18])
        ref=np.full(6,1/6);cur=np.array([.2,.14,.2,.18,.12,.16])
        f=lambda z:objective(z,self.S,self.b,ref,cur,.05,.03)[0]
        g=objective(v,self.S,self.b,ref,cur,.05,.03)[1]
        np.testing.assert_allclose(g,approx_derivative(f,v).ravel(),atol=2e-8)
    def test_uniform_equivalence(self):
        for a in (6/7,1.):
            w,d=allocate(self.S,self.b,exposure=a,starts=3)
            r,_=_riskparity(self.S,a,.30,self.b)
            self.assertLess(np.max(abs(w-r)),2e-6)
            self.assertLess(d["tracking_kl"],1e-9)
            self.assertLess(d["tracking_l1"],1e-5)
            self.assertAlmostEqual(d["normalized_entropy"],1.,7)
            self.assertGreaterEqual(d["starts_attempted"],2)
    def test_info_equivalence(self):
        b=np.array([.1,.12,.15,.2,.22,.21])
        w,d=allocate(self.S,b,exposure=6/7)
        self.assertLess(d["tracking_kl"],1e-8)
    def test_cap_bound_approximation(self):
        S=np.diag(np.array([.015,.10,.13,.16,.19,.22])**2)
        w,d=allocate(S,self.b,exposure=1.)
        self.assertLessEqual(w[:-1].max(),.3000001)
        self.assertGreater(d["tracking_kl"],1e-5)
        self.assertTrue(d["nonnegative_rc_domain"])
        self.assertGreaterEqual(d["active_risky_caps"],1)
    def test_negative_rc_is_invalid_not_clipped(self):
        S=np.array([[.04,-.018],[-.018,.01]])
        v=np.array([.15,.85]);c=risk_contributions(S,v)
        self.assertLess(c[0],0.)
        d=contribution_metrics(S,v,[.5,.5])
        self.assertFalse(d["nonnegative_rc_domain"])
        self.assertTrue(np.isnan(d["tracking_kl"]))
        self.assertTrue(np.isnan(d["entropy"]))
        with self.assertRaises(ValueError):objective(v,S,[.5,.5],[.5,.5],[.5,.5])
        with self.assertRaises(RuntimeError):allocate(S,np.array([.5,.5]),exposure=.6,cap=.30)
        w,d=allocate(S,np.array([.5,.5]),exposure=.45,cap=.30)
        self.assertEqual(d["negative_rc_count"],0)
    def test_regularization_full_cost(self):
        # Fixed risk exposure makes initial all-SGOV buy+sell turnover constant.
        w,d=allocate(self.S,self.b,exposure=.7,current=self.old,reference=np.full(6,1/6),alpha=.1,beta=.1,gamma=1.,fee=.001)
        self.assertAlmostEqual(d["full_turnover_l1"],1.4,12)
        self.assertAlmostEqual(d["cost_penalty"],.0014,12)
        self.assertEqual(d["initial_anchor_source"],"all_SGOV_reference")
        self.assertLess(d["epigraph_slack"],1e-7)
        self.assertAlmostEqual(d["objective"],d["tracking_kl"]+d["reference_penalty"]+d["temporal_penalty"]+d["cost_penalty"],11)
    def test_initial_anchors_and_floor(self):
        ref=np.array([.3,.2,.2,.1,.1,.1]);old=self.old.copy()
        w,d=allocate(self.S,self.b,current=old,reference=ref,beta=.1,initial_anchor="equal",floor=1e-4)
        self.assertEqual(d["initial_anchor_source"],"all_SGOV_equal")
        np.testing.assert_array_equal(old,self.old)
        for floor in (1e-8,1e-4):
            current=np.array([.0,.25,.2,.1,.0,.15,.3])
            w,d=allocate(self.S,self.b,current=current,reference=ref,beta=.1,gamma=1.,floor=floor)
            self.assertEqual(d["initial_anchor_source"],"actual_risky_sleeve")
            self.assertTrue(d["nonnegative_rc_domain"])
            self.assertLess(d["cap_violation"],1e-7)
    def test_zero_exposure(self):
        w,d=allocate(self.S,self.b,exposure=0.,current=self.old)
        np.testing.assert_allclose(w,self.old,atol=1e-12)
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):allocate(self.S,np.r_[0.,np.full(5,.2)])
        with self.assertRaises(ValueError):allocate(self.S,self.b,exposure=1.,cap=.1)
        with self.assertRaises(ValueError):allocate(self.S-np.eye(6),self.b)

if __name__=="__main__":unittest.main()


