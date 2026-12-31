import unittest
import numpy as np
from scipy.integrate import quad
from garch_entropy.stage2_tail import ConditionalLaw, simulate, from_garch, modified_fit, model_set, js
from garch_entropy.pq_engine import Garch, discretize, synth_quotes, project
from garch_entropy.synthetic import market

class TailLawTests(unittest.TestCase):
    def test_restandardized_density(self):
        for law in (ConditionalLaw(7.,cut=5.),ConditionalLaw(7.,tau=.04)):
            limit=law.cut/law.sd if law.cut else 40/law.sd
            density=lambda z:np.exp(law.logpdf(z))
            self.assertAlmostEqual(quad(density,-limit,limit,epsabs=1e-10)[0],1,places=8)
            self.assertAlmostEqual(quad(lambda z:z*density(z),-limit,limit)[0],0.,places=8)
            self.assertAlmostEqual(quad(lambda z:z*z*density(z),-limit,limit,epsabs=1e-9)[0],1.,places=7)
    def test_truncated_support_and_inverse(self):
        law=ConditionalLaw(7.,cut=5.)
        z=law.inverse(np.linspace(.000001,.999999,100000))
        self.assertLessEqual(np.abs(z).max(),5./law.sd)
        self.assertTrue(np.isneginf(law.logpdf(6./law.sd)))
        self.assertAlmostEqual(z.mean(),0,places=6)
        self.assertAlmostEqual(z.var(),1,places=3)
    def test_refit_sanity(self):
        history,*_=market(391,1)
        models,errors=model_set(history[:756,0])
        self.assertIn("Tempered_t_refit_fixed_nu",models,str(errors))
        self.assertIn("Truncated_t_refit_fixed_nu",models,str(errors))
        for n in ("Truncated_t_refit_fixed_nu","Tempered_t_refit_fixed_nu"):
            m=models[n]
            self.assertTrue(m.fit_success)
            self.assertLessEqual(m.alpha+m.beta,.99901)
            self.assertGreater(m.next_var,0)
    def test_simulate_reproducibility(self):
        g=Garch(.0002,1e-6,.06,.90,7.,.00008)
        law=ConditionalLaw(7.,tau=.04)
        u=np.random.default_rng(22).uniform(size=(21,1000))
        m=from_garch(g,law)
        np.testing.assert_array_equal(simulate(m,u),simulate(m,u))
    def test_same_chain_feasible(self):
        rng=np.random.default_rng(7)
        u=rng.uniform(size=(21,12000))
        g=Garch(.0002,1e-6,.06,.90,7.,.00008)
        a=simulate(from_garch(g),u)
        b=simulate(from_garch(g,ConditionalLaw(7.,tau=.04)),u)
        bounds=(-.4,.4)
        s,p,_=discretize(a,.001,301,bounds)
        _,p2,_=discretize(b,.001,301,bounds)
        strikes,kinds,bid,ask,mid,q0=synth_quotes(s,p,1.0025,1/1.0025,5.,.04)
        for mass in [p,p2]:
            pr=project(s,mass,strikes,kinds,bid,ask,1.0025,1/1.0025)
            self.assertTrue(pr.diagnostics["feasible"])
            self.assertAlmostEqual(pr.q.sum(),1.,places=12)
            self.assertGreaterEqual(js(mass,pr.q),-1e-12)
            self.assertLessEqual(js(mass,pr.q),np.log(2)+1e-12)

if __name__=="__main__":unittest.main()

