import unittest
import numpy as np
import pandas as pd
from garch_entropy.stage3_q import (carry_forward,binomial_prices,implied_american_iv,estimate_q,
                                     calibrate_corrected,truncation_sensitivity,soft_project)
from garch_entropy.pq_engine import tilted_q,payoffs

class TestAmerican(unittest.TestCase):
    def test_nondiv_call_no_premium(self):
        a,e,p=binomial_prices(100,100,.3,.04,.27,"call",n_steps=300)
        self.assertAlmostEqual(a,e,places=10)
        self.assertLessEqual(p,1e-10)
    def test_dividend_call_premium_and_forward(self):
        div=[(.10,4.)]
        a,e,p=binomial_prices(100,85,.25,.04,.20,"call",div,n_steps=200)
        self.assertGreater(p,.5)
        self.assertAlmostEqual(carry_forward(100,.25,.04,div)["forward"],(100-4*np.exp(-.004))*np.exp(.01),places=12)
    def test_european_parity_dividends(self):
        div=[(.12,2.)];T=.25;r=.035
        _,c,_=binomial_prices(100,100,T,r,.25,"call",div,n_steps=250)
        _,p,_=binomial_prices(100,100,T,r,.25,"put",div,n_steps=250)
        f=carry_forward(100,T,r,div)["forward"]
        self.assertAlmostEqual(c-p,np.exp(-r*T)*(f-100),places=8)
    def test_european_parity_yield(self):
        T=.1;r=.04;y=.02
        _,c,_=binomial_prices(100,100,T,r,.25,"call",dividend_yield=y,n_steps=200)
        _,p,_=binomial_prices(100,100,T,r,.25,"put",dividend_yield=y,n_steps=200)
        self.assertAlmostEqual(c-p,100*np.exp(-y*T)-100*np.exp(-r*T),places=8)
    def test_iv_inverse(self):
        args=(100,102,.20,.04);div=[(.08,1.)]
        a,e,p=binomial_prices(*args,.3,"put",div,n_steps=120)
        v=implied_american_iv(a,*args,"put",div,n_steps=120)
        self.assertAlmostEqual(v,.3,places=4)
        self.assertIsNone(implied_american_iv(999,*args,"put",div,n_steps=120))

class TestQ(unittest.TestCase):
    def setUp(self):
        self.s=np.linspace(.5,1.7,501)
        self.p=np.exp(-.5*((self.s-1.015)/.10)**2);self.p/=self.p.sum()
        self.T=.2;self.r=.04;self.spot=100;self.discount=np.exp(-self.r*self.T)
        self.fwd=np.exp(self.r*self.T)
        self.q=tilted_q(self.s,self.p,self.fwd,4.)
        rows=[]
        for K in [85,90,95,98,100,102,105,110,115]:
            for kind in ["call","put"]:
                mid=float(self.spot*self.discount*(payoffs(self.s,[K/100],[kind]).T@self.q).item())
                width=max(.025*mid,.002)
                rows.append(dict(strike=K,optionType=kind,bid=max(mid-width,.001),ask=mid+width,expiration="test"))
        self.chain=pd.DataFrame(rows)
    def test_hard_uniform_soft(self):
        est=estimate_q(self.s,self.p,self.chain,self.spot,self.T,self.r,option_style="european")
        self.assertTrue(est.diagnostics["feasible"])
        self.assertIsNotNone(est.q_uniform)
        self.assertIsNotNone(est.q_soft)
        self.assertAlmostEqual(est.q.sum(),1.,places=11)
        self.assertAlmostEqual(est.q@self.s,self.fwd,places=6)
        self.assertLessEqual(est.diagnostics["hard"]["max_spread_violation"],2e-7)
        self.assertAlmostEqual(est.info["ep_kernel"],self.discount,places=11)
        self.assertTrue(est.diagnostics["soft"]["soft"])
        self.assertFalse(est.diagnostics["soft"]["hard_constraint"])
        self.assertGreaterEqual(est.info["cg_kl_quantile"],-1e-12)
        self.assertEqual(len(est.macro_kernel.scheme.unique()),3)
        self.assertTrue(est.parity.corrected_contains_carry.all())
    def test_infeasible_never_promoted(self):
        q=pd.DataFrame(dict(strike_rel=[.85,.9,1.1,1.15],kind=["put","put","call","call"],
                            euro_bid=[.8,.8,.8,.8],euro_ask=[.81,.81,.81,.81],selected=True))
        carry=carry_forward(self.spot,self.T,self.r)
        est=calibrate_corrected(self.s,self.p,q,carry,compare_uniform=False)
        self.assertIsNone(est.q);self.assertIsNone(est.info)
        self.assertFalse(est.diagnostics["feasible"])
        self.assertIsNotNone(est.q_soft)
        self.assertFalse(est.diagnostics["soft"]["hard_feasible"])
        self.assertLessEqual(abs(est.q_soft@self.s-self.fwd),2e-7)
    def test_american_calibration(self):
        div=[(.1,1.)];rows=[]
        for K in [85,90,95,98,100,102,105,110,115]:
            for kind in ["call","put"]:
                a,e,prem=binomial_prices(100,K,self.T,self.r,.23,kind,div,n_steps=100)
                width=max(.03*a,.005)
                if a-width>0:rows.append(dict(strike=K,kind=kind,bid=a-width,ask=a+width))
        est=estimate_q(self.s,self.p,pd.DataFrame(rows),100,self.T,self.r,dividends=div,n_steps=100,max_quotes=18)
        self.assertGreaterEqual(est.diagnostics["selected_quotes"],4)
        self.assertTrue(est.diagnostics["feasible"],est.diagnostics)
        self.assertTrue(est.quotes[est.quotes.selected].model_dependent.all())
        self.assertAlmostEqual(est.q@self.s,carry_forward(100,self.T,self.r,div)["forward_rel"],places=6)
    def test_ambiguous_expiries_reject(self):
        c=self.chain.copy();c.loc[c.index[0],"expiration"]="other"
        with self.assertRaises(ValueError):
            estimate_q(self.s,self.p,c,self.spot,self.T,self.r,option_style="european")
    def test_truncation_reuses_quotes(self):
        est=estimate_q(self.s,self.p,self.chain,self.spot,self.T,self.r,option_style="european")
        logs=np.random.default_rng(5).normal(0,.1,10000)
        sens=truncation_sensitivity(logs,est,cutoffs=(.001,.01),grids=(101,))
        self.assertEqual(len(sens),2)
        self.assertIn("feasible",sens)
if __name__=="__main__":unittest.main()

