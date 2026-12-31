import unittest
import numpy as np
from garch_entropy.stage2_divergence import information, decompose, divergence, jsd, partition_edges, prior

class TestInformation(unittest.TestCase):
    def setUp(self):
        self.s=np.linspace(.60,1.50,180)
        self.p=np.exp(-.5*((self.s-1.03)/.10)**2);self.p/=self.p.sum()
        self.q=self.p*np.exp(3*np.maximum(1-self.s,0));self.q/=self.q.sum()
    def test_normalization_validation(self):
        with self.assertRaises(ValueError): information(self.s,self.p*2,self.q)
        with self.assertRaises(ValueError): information(self.s[::-1],self.p,self.q)
    def test_identity(self):
        d=information(self.s,self.p,self.p)
        for k in ["kl","reverse_kl","jeffreys","js","hellinger","wasserstein","cg_kl","cg_js","micro_kl","down_kl"]:
            self.assertAlmostEqual(d[k],0.,places=13)
    def test_js_upper_bound_disjoint(self):
        p=np.array([1.,0.]);q=np.array([0.,1.])
        d=information(np.array([.9,1.1]),p,q)
        self.assertTrue(np.isinf(d["kl"]))
        self.assertTrue(np.isinf(d["reverse_kl"]))
        self.assertAlmostEqual(d["js"],np.log(2),places=14)
        self.assertAlmostEqual(d["hellinger"],1.,places=14)
        self.assertAlmostEqual(d["wasserstein"],.2,places=14)
    def test_rare_probability(self):
        p=np.array([1e-300,.5,.5]);q=np.array([1e-100,.6,.4])
        d=information(np.array([.3,1.,1.4]),p,q)
        self.assertTrue(np.isfinite(d["kl"]))
        self.assertGreaterEqual(d["kl"],0.)
        self.assertGreaterEqual(d["js"],0.)
        self.assertLessEqual(d["js"],np.log(2)+1e-14)
    def test_chain_and_data_processing(self):
        full=divergence(self.q,self.p)
        for scheme in ["fixed","quantile","standardized","asymmetric"]:
            for n in [3,5,9,17]:
                d=decompose(self.s,self.p,self.q,partition_edges(self.s,self.p,scheme,n))
                self.assertAlmostEqual(full,d["macro"]+d["micro_total"],places=13)
                self.assertLessEqual(d["macro"],full+1e-13)
                self.assertLessEqual(d["cg_js"],jsd(self.p,self.q)+1e-13)
                self.assertGreaterEqual(d["macro"],-1e-14)
                self.assertAlmostEqual(d["p"].sum(),1.,places=14)
                self.assertAlmostEqual(d["q"].sum(),1.,places=14)
    def test_nested_coarse_nonincrease(self):
        a=decompose(self.s,self.p,self.q,[-.05,.05])
        b=decompose(self.s,self.p,self.q,[-.15,-.05,.05,.15])
        self.assertLessEqual(a["macro"],b["macro"]+1e-14)
    def test_empty_bins(self):
        d=decompose(np.array([.99,1.01]),np.array([.5,.5]),np.array([.4,.6]),[-.15,-.05,.05,.15])
        self.assertAlmostEqual(d["macro"],0.,places=14)
        self.assertAlmostEqual(d["chain_error"],0.,places=14)
    def test_prior_floor(self):
        x=np.linspace(-.1,.1,201)
        s,p,ret=prior(x,(-.2,.2),301,0.,1e-10)
        self.assertTrue((p>0).all());self.assertAlmostEqual(p.sum(),1.,places=14)
        self.assertEqual(ret,1.)
class TestProductionGradients(unittest.TestCase):
    def _wrapper(self,fun,x0,*args,**kwargs):
        # Intercept the actual production optimizer closure; test at start and
        # a small perturbation, then delegate to scipy unchanged.
        from scipy.optimize import minimize
        for x in [np.asarray(x0,dtype=float),np.asarray(x0,dtype=float)+.01]:
            loss,analytic=fun(x)
            e=np.eye(len(x))*1e-6
            numerical=np.array([(fun(x+step)[0]-fun(x-step)[0])/(2e-6) for step in e])
            np.testing.assert_allclose(analytic,numerical,rtol=2e-5,atol=2e-7)
        return minimize(fun,x0,*args,**kwargs)
    def test_pq_analytic_gradient(self):
        from unittest.mock import patch
        from garch_entropy.pq_engine import synth_quotes,project
        s=np.linspace(.7,1.3,201)
        p=np.exp(-.5*((s-1.03)/.1)**2);p/=p.sum()
        f=1.003;k,kind,bid,ask,mid,q=synth_quotes(s,p,f,1/f)
        with patch("garch_entropy.pq_engine.minimize",side_effect=self._wrapper):
            pr=project(s,p,k,kind,bid,ask,f,1/f)
        self.assertTrue(pr.diagnostics["feasible"])
    def test_policy_gradients(self):
        from unittest.mock import patch
        from garch_entropy.policies import solve
        R=np.array([[-.1,.02,.003],[.15,-.06,.003],[.04,.07,.003],[-.04,.04,.003]])
        p=np.ones(4)/4
        with patch("garch_entropy.policies.minimize",side_effect=self._wrapper):
            for kind in ["mv","crra","entropic","dro"]:
                w,d=solve(R,p,kind)
                self.assertTrue(d["success"])
if __name__=="__main__":unittest.main()


