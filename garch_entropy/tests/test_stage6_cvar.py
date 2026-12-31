import unittest
import numpy as np
from scipy.optimize import check_grad
from garch_entropy.stage6_cvar import allocate,tail_contributions,ratio_jacobian,contribution_entropy
from garch_entropy.stage5_risk import allocate as stage5_allocate

class CvarRiskTests(unittest.TestCase):
    def setUp(self):
        self.R=np.random.default_rng(29).normal(.006,.05,(512,7))
        self.R[:,-1]=.003
        self.p=np.ones(512)/512
        self.b=np.ones(6)/6
    def test_signed_contributions_entropy_undefined(self):
        L=np.array([[1.,-.2],[-1.,.2]])
        risk,g,c,d=tail_contributions(L,np.array([.5,.5]),np.array([.5,.5]),alpha=.75)
        np.testing.assert_allclose(c,[1.25,-.25])
        self.assertAlmostEqual(c.sum(),1)
        z=contribution_entropy(c,np.array([.5,.5]))
        self.assertFalse(z["entropy_defined"]);self.assertIsNone(z["risk_kl"]);self.assertIsNone(z["entropy"])
    def test_var_tie_fraction(self):
        L=np.array([[3.,1.],[1.,3.],[-2.,-2.]])
        r,g,c,d=tail_contributions(L,np.array([.2,.3,.5]),np.array([.5,.5]),alpha=.75)
        self.assertAlmostEqual(r,2.)
        self.assertEqual(d["var_tie_count"],2)
        np.testing.assert_allclose(g,[1.8,2.2])
        self.assertAlmostEqual(c.sum(),1.)
    def test_fixed_tail_gradient(self):
        L=-self.R[:,:-1];v=np.array([.16,.13,.12,.17,.20,.22])
        r,g,c,d=tail_contributions(L,self.p,v)
        J=ratio_jacobian(v,g,r)
        for i in range(len(v)):
            self.assertLess(check_grad(lambda x:tail_contributions(L,self.p,x)[2][i],lambda x:J[i],v),1e-6)
    def test_convex_reproduces_stage5(self):
        v,d=allocate(self.R,self.p,self.b)
        w,s=stage5_allocate(self.R,self.p,"cvarbudget",budget=self.b)
        np.testing.assert_allclose(v,w,atol=1e-10)
        self.assertAlmostEqual(sum(d["risk_contributions"]),1.,places=7)
    def test_zero_certificates(self):
        for k in ("convex","signed_l2","erb"):
            w,d=allocate(self.R,self.p,self.b,kind=k)
            self.assertTrue(d["global_zero_certificate"])
            self.assertLess(d["risk_budget_max_abs_error"],1e-5)
            self.assertLess(d["risk_kl"],1e-8)
            self.assertLess(d["simplex_residual"],1e-8)
    def test_multistart_record(self):
        w,d=allocate(self.R,self.p,self.b,kind="erb",starts=3,force_multistart=True)
        self.assertEqual(d["multistart_attempted"],3)
        self.assertEqual(len(d["multistart_details"]),3)
        self.assertTrue(d["entropy_defined"])
    def test_raw_and_centered_separate(self):
        w,d=allocate(self.R,self.p,self.b,centered=False)
        self.assertFalse(d["centered"])
        self.assertGreater(d["sleeve_cvar"],0)
        self.assertAlmostEqual(sum(d["risk_contributions"]),1,places=6)
    def test_raw_noncoercive_and_zero_exposure(self):
        with self.assertRaises(RuntimeError):
            allocate(np.ones((20,7))*.01,np.ones(20)/20,self.b,centered=False)
        with self.assertRaises(ValueError):allocate(self.R,self.p,self.b,exposure=0.)

if __name__=="__main__":unittest.main()

