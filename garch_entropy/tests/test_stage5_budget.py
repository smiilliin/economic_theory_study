import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize
from garch_entropy.stage5_budget import (TICKERS,SIGNAL_METRICS,rank_signals,signals_for_date,signal_panel,
    allocate,_es,_sleeve)

def fake(score):
    return dict(ranks={k:score for k in SIGNAL_METRICS+("composite",)},hard_q=True,warmup=False)

class TestSignals(unittest.TestCase):
    def test_actual_coverage(self):
        panel=signal_panel()
        self.assertEqual(len(panel),11)
        self.assertEqual(sum(s is not None for a in panel.values() for s in a),44)
        self.assertEqual(sum(s is not None and not s["warmup"] for a in panel.values() for s in a),33)
        first=list(panel.values())[0]
        self.assertEqual(sum(s is None for s in first),3)
        for s in first:
            if s is not None:self.assertIsNone(s["ranks"]["composite"])
    def test_past_only_rank(self):
        history=[[{"js":.1}], [{"js":.2}], [{"js":.3}]]
        row=rank_signals([{"js":.25},None],history)[0]
        self.assertAlmostEqual(row["ranks"]["js"],2/3)
        self.assertIsNone(rank_signals([{"js":.25}],history[:2])[0]["ranks"]["js"])
        self.assertEqual(row["rank_prior_dates"]["js"],3)
        self.assertIsNone(rank_signals([None],history)[0])
    def test_no_current_in_rank(self):
        a=rank_signals([{"js":2.}],[[{"js":1.}],[{"js":1.}],[{"js":1.}]])
        self.assertEqual(a[0]["ranks"]["js"],1.)

class TestAllocation(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(35)
        self.R=np.c_[rng.normal(.01,.12,(1600,6)),np.full(1600,.002)]
        self.p=np.ones(len(self.R))/len(self.R)
        self.signal=[fake(.9),fake(.1),None,fake(.8),fake(.2),None]
    def check(self,w,a=None):
        self.assertAlmostEqual(w.sum(),1.,places=9)
        self.assertGreaterEqual(w.min(),-1e-10)
        self.assertLessEqual(w[:-1].max(),.3000001)
        if a is not None:self.assertAlmostEqual(w[:-1].sum(),a,places=8)
    def test_direction_budget(self):
        w,d=allocate(self.R,self.p,self.signal,kind="info",direction="defensive")
        x,e=allocate(self.R,self.p,self.signal,kind="info",direction="reward")
        self.check(w,.75);self.check(x,.75)
        self.assertLess(d["risk_budget"][0],d["risk_budget"][1])
        self.assertGreater(e["risk_budget"][0],e["risk_budget"][1])
        self.assertEqual(d["budget_multiplier"][2],1.)
        self.assertEqual(d["q_missing"],2)
        self.assertTrue(d["success"]);self.assertTrue(e["success"])
    def test_noq_neutral(self):
        w,d=allocate(self.R,self.p,[None]*6,kind="info",direction="defensive")
        x,e=allocate(self.R,self.p,[None]*6,kind="info",direction="reward")
        np.testing.assert_allclose(w,x,atol=1e-12)
        self.assertEqual(d["rank_available"],0)
        np.testing.assert_allclose(d["risk_budget"],np.full(6,1/6))
    def test_twolayer_exposure_direction(self):
        high=[fake(.9)]*6
        w,d=allocate(self.R,self.p,high,kind="twolayer",outer="info",sleeve="ew",direction="defensive",exposure=.5)
        x,e=allocate(self.R,self.p,high,kind="twolayer",outer="info",sleeve="ew",direction="reward",exposure=.5)
        self.assertLess(w[:-1].sum(),.5);self.assertGreater(x[:-1].sum(),.5)
        np.testing.assert_allclose(d["inner_weights"],e["inner_weights"])
    def test_final_not_sleeve_cap(self):
        rng=np.random.default_rng(6)
        R=np.c_[rng.normal(0,[.001,.08,.09,.10,.11,.12],(3000,6)),np.zeros(3000)]
        w,d=allocate(R,np.ones(3000),kind="twolayer",outer="fixed",sleeve="minvar",exposure=.4)
        self.check(w,.4)
        self.assertGreater(max(d["inner_weights"]),.3)
        self.assertLessEqual(max(w[:-1]),.3+1e-8)
    def test_vol_exact(self):
        w,d=allocate(self.R,self.p,kind="twolayer",exposure_rule="volatility",inner="riskparity",annual_vol_target=.08,horizon=21)
        self.check(w);self.assertTrue(d["target_risk_matched"])
        self.assertLessEqual(abs(d["predicted_vol"]-.08*np.sqrt(21/252)),1e-5)
    def test_cvar_exact(self):
        w,d=allocate(self.R,self.p,kind="twolayer",outer="cvar",sleeve="ew",cvar_target=.035)
        self.check(w);self.assertTrue(d["target_risk_matched"])
    def test_all_sleeves(self):
        for s in ["ew","rp","minvar","cvar_budget","entropy"]:
            w,d=allocate(self.R,self.p,kind="twolayer",outer="fixed",sleeve=s,exposure=.9)
            self.check(w,.9);self.assertTrue(d["success"],s)
    def test_drawdown(self):
        x,d=allocate(self.R,self.p,kind="twolayer",outer="drawdown",sleeve="ew",drawdown=-.12,exposure=.75)
        self.check(x,.75*np.exp(-.24))
        y,e=allocate(self.R,self.p,kind="twolayer",outer="drawdown",sleeve="ew")
        self.assertTrue(e["drawdown_history_missing"]);self.check(y,.75)
    def test_es_boundary(self):
        a,v=_es([3.,2.,1.],np.array([.03,.04,.93]))
        self.assertAlmostEqual(a,2.6)
        self.assertAlmostEqual(v.sum(),1.)
    def test_analytic_gradients(self):
        def wrapper(fun,x0,*args,**kwargs):
            for x in [np.asarray(x0,dtype=float),np.asarray(x0,dtype=float)+1e-4]:
                val,an=fun(x); h=1e-7; steps=np.eye(len(x))*h
                numerical=np.array([(fun(x+v)[0]-fun(x-v)[0])/(2*h) for v in steps])
                np.testing.assert_allclose(an,numerical,rtol=2e-4,atol=2e-6)
            return minimize(fun,x0,*args,**kwargs)
        with patch("garch_entropy.stage5_budget.minimize",side_effect=wrapper):
            for s in ["rp","minvar","cvar_budget","entropy"]:
                w,d=allocate(self.R,self.p,kind="twolayer",outer="fixed",sleeve=s)
                self.check(w)
if __name__=="__main__":unittest.main()

