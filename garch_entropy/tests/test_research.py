import unittest
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from garch_entropy.pq_engine import Garch,simulate_terminal,discretize,project,synth_quotes,tail_stats,kl
from garch_entropy.policies import solve,targets
from garch_entropy.experiments import trade,perf
from garch_entropy.synthetic import market,joint_scenarios

class TestPQ(unittest.TestCase):
    def setUp(self):
        self.s=np.linspace(.6,1.5,301)
        self.p=np.exp(-.5*((self.s-1.01)/.10)**2)
        self.p/=self.p.sum()
        self.f=1.003;self.d=1/self.f
        self.k,self.kind,self.bid,self.ask,self.mid,self.q0=synth_quotes(self.s,self.p,self.f,self.d)
    def test_forward_bid_ask(self):
        a=project(self.s,self.p,self.k,self.kind,self.bid,self.ask,self.f,self.d)
        self.assertTrue(a.diagnostics["feasible"])
        self.assertAlmostEqual(a.q.sum(),1,12)
        self.assertAlmostEqual(a.q@self.s,self.f,7)
        self.assertAlmostEqual(a.diagnostics["ep_m"],self.d,12)
        self.assertLessEqual(a.diagnostics["kl"],kl(self.q0,self.p)+1e-7)
    def test_exact_mids(self):
        a=project(self.s,self.p,self.k,self.kind,self.mid,self.mid,self.f,self.d)
        self.assertTrue(a.diagnostics["feasible"])
        np.testing.assert_allclose(a.prices,self.mid,atol=2e-7)
    def test_tail_chain_rule(self):
        d=tail_stats(self.s,self.p,self.q0)
        self.assertAlmostEqual(d["kl_binary"]+d["kl_down_cond"]+d["kl_up_cond"],kl(self.q0,self.p),12)
    def test_prior_feasible_is_solution(self):
        f=self.p@self.s
        a=project(self.s,self.p,self.k,self.kind,np.zeros(len(self.k)),np.full(len(self.k),5.),f,1/f)
        np.testing.assert_allclose(a.q,self.p,atol=1e-10)
    def test_discretization_mass(self):
        logs=np.linspace(-1,1,10001)
        s,p,m=discretize(logs,.01,201)
        self.assertAlmostEqual(p.sum(),1,12)
        self.assertTrue(np.all(p>0)); self.assertTrue(np.all(s>0))
        self.assertAlmostEqual(m,.98,3)
    def test_simulation_deterministic(self):
        g=Garch(.0002,1e-6,.05,.9,7.,.0001)
        a=simulate_terminal(g,21,200,np.random.default_rng(1))
        b=simulate_terminal(g,21,200,np.random.default_rng(1))
        np.testing.assert_array_equal(a,b)
    def test_invalid_forward(self):
        with self.assertRaises(ValueError):
            project(self.s,self.p,self.k,self.kind,self.bid,self.ask,2.,.99)

class TestPolicies(unittest.TestCase):
    def setUp(self):
        self.R=np.array([[-.10,.02,.003],[.15,-.06,.003],[.04,.07,.003],[-.04,.04,.003]])
        self.p=np.ones(4)/4
    def test_constraints(self):
        for kind in ["mv","crra","entropic","dro"]:
            w,d=solve(self.R,self.p,kind)
            self.assertAlmostEqual(w.sum(),1,7)
            self.assertTrue(np.all(w>=0));self.assertLessEqual(w[:-1].max(),.450001)
            self.assertTrue(d["success"])
    def test_zero_radius(self):
        w,d=solve(self.R,self.p,"crra")
        w0,_=solve(self.R,self.p,"dro",radius=0)
        np.testing.assert_allclose(w0,w,atol=1e-8)
    def test_dro_duality(self):
        w,d=solve(self.R,self.p,"dro",radius=.02)
        self.assertLessEqual(d["adversary_kl"],.0201)
        self.assertAlmostEqual(d["worst_loss"],d["dual_bound"],places=6)
    def test_pq_equals_excess(self):
        cash=self.R[0,-1]
        mean=self.p@self.R
        w1,_=solve(self.R,self.p,"mv")
        w2,_=solve(self.R,self.p,"mv",mu=np.r_[mean[:-1]-cash,0]+cash)
        np.testing.assert_allclose(w1,w2,atol=1e-9)
    def test_trade_accounting(self):
        current=np.array([.2,.3,.5]);target=np.array([.4,.1,.5])
        s,t=trade(current,target,.001)
        self.assertAlmostEqual(s+.001*t,1,12)
        self.assertAlmostEqual(t,np.abs(s*target[:-1]-current[:-1]).sum(),12)
        self.assertAlmostEqual(trade(current,current,0)[0],1,12)
    def test_risk_free_sharpe_undefined(self):
        rf=np.expm1(.03/252)
        df=pd.DataFrame(dict(daily_return=np.full(30,rf),nav=np.cumprod(np.full(30,1+rf)),turnover=0.,cost=0.))
        self.assertTrue(np.isnan(perf(df)["Sharpe"]))
    def test_no_future_in_joint_sim(self):
        x,*_=market(42,months=1)
        marginals=[(np.array([.9,1.1]),np.array([.5,.5]))]*3
        a,p=joint_scenarios(marginals,x[:756],np.random.default_rng(12),128)
        x[756:]=999.
        b,_=joint_scenarios(marginals,x[:756],np.random.default_rng(12),128)
        np.testing.assert_array_equal(a,b)

if __name__=="__main__": unittest.main()

