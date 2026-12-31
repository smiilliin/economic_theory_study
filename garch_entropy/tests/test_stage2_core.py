import unittest
import numpy as np
from garch_entropy.stage2_core import risky_mix,Book,covariance
from garch_entropy.stage2_regimes import rank_radius
from garch_entropy.stage2_market import regime_market,copula_scenarios
from garch_entropy.policies import solve

class Stage2(unittest.TestCase):
    def test_risk_match(self):
        cov=np.diag([.02,.03,.04,0])
        x=np.array([.25,.25,.25,.25])
        a,d=risky_mix(x,exposure=.2,cov=cov)
        self.assertAlmostEqual(a[:-1].sum(),.2,12)
        self.assertFalse(d["match_clipped"])
        target=.04
        w,d=risky_mix(x,vol=target,cov=cov)
        self.assertAlmostEqual(np.sqrt(w@cov@w),target,12)
    def test_cap_clip(self):
        w,d=risky_mix([.4,0,0,.6],exposure=.9,cov=np.diag([.03,.02,.01,0]))
        self.assertAlmostEqual(w[0],.45,12)
        self.assertTrue(d["match_clipped"])
    def test_past_rank(self):
        self.assertEqual(rank_radius(100,[0,1]),.03)
        self.assertGreater(rank_radius(9,list(range(8))),.03)
        self.assertLess(rank_radius(-1,list(range(8))),.03)
        self.assertAlmostEqual(rank_radius(4,[4]*10),.03)
    def test_book_accounting(self):
        b=Book(4,.001);R=np.array([[.03,-.05,.02,.001],[.02,.01,-.01,.001]])
        w=np.array([.3,.3,.2,.2]);cov=np.diag([.01,.02,.03,0])
        d,_=b.step(w,R,0,1,"test","label",cov)
        self.assertAlmostEqual(np.prod([1+r["daily_return"] for r in d]),b.nav)
        self.assertAlmostEqual(b.w.sum(),1,12)
    def test_regime_reproducible(self):
        a=regime_market(42,2);b=regime_market(42,2)
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[-1],b[-1])
    def test_copula_marginal_preservation(self):
        rng=np.random.default_rng(41)
        hist=rng.normal(size=(756,3))
        m=[(np.array([.9,1.,1.1]),np.array([.25,.5,.25]))]*3
        a,p=copula_scenarios(m,hist,rng,"t",n=1024)
        self.assertAlmostEqual(p.sum(),1)
        np.testing.assert_allclose(p@a[:,:3],np.zeros(3),atol=1e-12)
    def test_dro_dual(self):
        rng=np.random.default_rng(11);R=np.c_[rng.normal(.01,.05,size=(300,3)),np.full(300,.003)]
        _,d=solve(R,np.full(300,1/300),"dro",radius=.04)
        self.assertLessEqual(d["adversary_kl"],.04000001)
        self.assertLess(abs(d["dual_bound"]-d["worst_loss"]),1e-6)

if __name__=="__main__":unittest.main()

