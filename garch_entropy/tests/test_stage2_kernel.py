import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from garch_entropy.stage2_kernel import (
    clip_weights, macro_masses, kernel_signal, crra_cost_objective,
    solve_cost_aware,kernel_variants,forecasts_kernel)
from garch_entropy.synthetic import forecasts

class TestExp15(unittest.TestCase):
    def setUp(self):
        self.R=np.array([[-.1,.02,.003],[.15,-.06,.003],[.04,.07,.003],[-.04,.04,.003]])
        self.p=np.ones(4)/4
        self.signals=[{"down_ratio":2.,"discount":.9975,"macro_p":[.01,.14,.65,.17,.03],"macro_q":[.03,.20,.58,.16,.03]},
                      {"down_ratio":.75,"discount":.9975,"macro_p":[.01,.14,.65,.17,.03],"macro_q":[.01,.12,.67,.17,.03]}]
    def test_analytic_gradient(self):
        x=np.array([.25,.35,.40,.15,.20])
        bonus=np.array([.003,.004,0])
        f=lambda a:crra_cost_objective(a,self.R,self.p,bonus,.001)[0]
        grad=crra_cost_objective(x,self.R,self.p,bonus,.001)[1]
        np.testing.assert_allclose(grad,approx_derivative(f,x).ravel(),atol=2e-9)
    def test_conditional_kernel_identity(self):
        z=kernel_signal(self.signals)
        np.testing.assert_allclose(z["raw"],z["normalised_tail"],atol=1e-14)
        self.assertEqual(z["macro_mode"],"five_state")
    def test_constraints_and_zero_fee(self):
        current=np.array([.2,.3,.5])
        all_=kernel_variants(self.R,self.p,self.signals,current,0.)
        for name,(w,d) in all_.items():
            self.assertAlmostEqual(w.sum(),1,12,name)
            self.assertTrue(np.all(w>=0),name)
            self.assertLessEqual(w[:-1].max(),.450001,name)
        np.testing.assert_allclose(all_["Exp15_CostAware"][0],all_["Exp15_LogReward"][0],atol=1e-10)
        np.testing.assert_allclose(all_["Exp15_TailMeanKernel"][0],all_["Exp15_RawRatio"][0],atol=1e-9)
    def test_cost_aware_feasible_and_penalizes_trades(self):
        old=np.array([.10,.12,.78]);bonus=np.array([.002,.006,0])
        w0,_=solve_cost_aware(self.R,self.p,bonus,old,0)
        w,d=solve_cost_aware(self.R,self.p,bonus,old,.05)
        self.assertLessEqual(np.abs(w[:-1]-old[:-1]).sum(),np.abs(w0[:-1]-old[:-1]).sum()+1e-7)
        self.assertLessEqual(d["epigraph_slack"],1e-7)
    def test_macro_mass(self):
        s=np.array([.7,.9,1.,1.10,1.20]);p=np.ones(5)/5;q=np.arange(1,6)/15
        a,b=macro_masses(s,p,q)
        np.testing.assert_allclose(a,p)
        np.testing.assert_allclose(b,q)
    def test_drift_cap(self):
        w=clip_weights(np.array([.6,.2,.2]))
        np.testing.assert_allclose(w,[.45,.2,.35])
    def test_forecast_exact_replay(self):
        _,R1,p1,s1,f1=next(forecasts(391,2))
        _,R2,p2,s2,f2=next(forecasts_kernel(391,2))
        np.testing.assert_array_equal(R1,R2)
        np.testing.assert_array_equal(p1,p2)
        np.testing.assert_array_equal(f1,f2)
        np.testing.assert_allclose([x["kl"] for x in s1],[x["kl"] for x in s2],atol=1e-12)

if __name__=="__main__":unittest.main()

