import unittest
import numpy as np
from garch_entropy.stage3_physical import physical_forecasts,joint_marginal_scenarios,cdf_score,ewma_corr,tcopula_fit,dcc_fit
from garch_entropy.synthetic import market

class PhysicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=market(391,1)[0][:756]
    def test_prior_finite_and_reproducible(self):
        a=physical_forecasts(self.x[:,0],21,seed=2,paths=1500)
        b=physical_forecasts(self.x[:,0],21,seed=2,paths=1500)
        a=a["StudentT_terminal"];b=b["StudentT_terminal"]
        self.assertNotIn("error",a)
        np.testing.assert_array_equal(a["p"],b["p"])
        self.assertAlmostEqual(a["p"].sum(),1.,places=12)
        self.assertTrue(np.all(a["states"]>0))
        self.assertTrue(.99<a["retained_mass"]<=1.)
    def test_dividend_adjustment_is_explicit(self):
        a=physical_forecasts(self.x[:,0],5,seed=3,paths=1500)["StudentT_terminal"]
        b=physical_forecasts(self.x[:,0],5,seed=3,paths=1500,log_dividend_adjustment=.003)["StudentT_terminal"]
        np.testing.assert_allclose(a["logs"]-.003,b["logs"],atol=1e-14)
        np.testing.assert_allclose(a["states"]*np.exp(-.003),b["states"],atol=1e-12)
        self.assertTrue(b["diagnostics"]["is_price_relative_approximation"])
    def test_egarch_fit(self):
        a=physical_forecasts(self.x[:,0],5,seed=3,paths=1500,models=("EGARCH_t_fitted",))["EGARCH_t_fitted"]
        self.assertNotIn("error",a)
        self.assertAlmostEqual(a["p"].sum(),1.,places=12)
    def test_marginal_preservation_and_positive_corr(self):
        s=np.array([.8,.95,1.05,1.2]);p=np.array([.1,.2,.4,.3])
        for method in ("ewma","gaussian","t","dcc"):
            R,w,d=joint_marginal_scenarios([(s,p)]*3,self.x,method,paths=2048,seed=5)
            self.assertAlmostEqual(w.sum(),1.,places=12)
            self.assertGreater(d["min_eigenvalue"],0)
            for j in range(3):
                for v,expected in zip(s-1,p):
                    self.assertAlmostEqual(w[np.isclose(R[:,j],v)].sum(),expected,delta=.001)
    def test_scores(self):
        s=np.exp(np.array([-.1,0,.1]));p=np.array([.2,.6,.2])
        d=cdf_score(s,p,0.)
        self.assertAlmostEqual(d["pit"],.5)
        self.assertGreaterEqual(d["crps"],0)
        self.assertTrue(cdf_score(s,p,.5)["outside_support"])
        self.assertTrue(np.isinf(cdf_score(s,p,.5)["nlpd"]))

if __name__=="__main__":unittest.main()

