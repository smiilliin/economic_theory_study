import unittest
import numpy as np
import pandas as pd
from garch_entropy.stage7_calibration import (prepare_panel,mature_train,standardize_matched,build_predictions,
    fit_log,fit_qlike,_variant,paired_loss_bootstrap,EPS)

class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=pd.read_csv("research_results_stage7/garch_risk_forecast_errors.csv")
        cls.base=prepare_panel(cls.panel)
        cls.pred=build_predictions(cls.panel,include_variants=False,
             model_ids=["R0","R1","R1_smear","R1_qlike","R2_down","R3_down","R4_down","R5","R6","R6_matched","R7"])
    def test_maturity_strict(self):
        t=mature_train(self.base,pd.Timestamp("2026-03-06"))
        self.assertEqual(len(t),6)
        self.assertTrue((t.expiry<pd.Timestamp("2026-03-06")).all())
        self.assertNotIn(pd.Timestamp("2026-03-06"),set(t.expiry))
    def test_no_future_label_leak(self):
        date=pd.Timestamp("2026-05-06")
        raw=self.panel.copy()
        mask=pd.to_datetime(raw.expiry)>=date
        raw.loc[mask,"RV2"]*=30
        altered=build_predictions(raw,include_variants=False,model_ids=["R3_down","R7"])
        a=self.pred[(self.pred.date<=date)&self.pred.model.isin(["R3_down","R7"])].sort_values(["model","date","ticker"])
        b=altered[(altered.date<=date)&altered.model.isin(["R3_down","R7"])].sort_values(["model","date","ticker"])
        np.testing.assert_allclose(a.multiplier,b.multiplier,rtol=0,atol=0)
    def test_fixed_formula(self):
        d=pd.Timestamp("2026-04-07");s=standardize_matched(self.base,d,"down_prob_diff")
        self.assertTrue(s["ready"]);self.assertEqual(s["n_train"],11)
        x=self.base[(self.base.date==d)&self.base.q_available]
        p=self.pred[(self.pred.date==d)&(self.pred.model=="R2_down")&self.pred.q_available]
        m=x.merge(p,on="ticker")
        expected=np.exp(.5*(m.down_prob_diff-s["mean"])/s["std"])
        np.testing.assert_allclose(m.multiplier,expected,rtol=1e-12)
    def test_missing_fallback(self):
        for model,baseline in [("R3_down","R1"),("R7","R6")]:
            a=self.pred[(self.pred.model==model)&(~self.pred.q_available)]
            b=self.pred[(self.pred.model==baseline)&(~self.pred.q_available)]
            z=a.merge(b,on=["date","ticker"],suffixes=("_a","_b"))
            np.testing.assert_allclose(z.multiplier_a,z.multiplier_b)
            self.assertTrue(a.fallback.all())
    def test_qlike_intercept_smear(self):
        a=self.pred[self.pred.model=="R1_smear"].sort_values(["date","ticker"])
        b=self.pred[self.pred.model=="R1_qlike"].sort_values(["date","ticker"])
        np.testing.assert_allclose(a.multiplier,b.multiplier,rtol=1e-9)
    def test_matched_train(self):
        a=self.pred[(self.pred.model=="R7")&self.pred.learned_ready]
        b=self.pred[(self.pred.model=="R6_matched")&self.pred.learned_ready]
        z=a.merge(b,on=["date","ticker"],suffixes=("_7","_6"))
        self.assertEqual(len(z),33)
        np.testing.assert_array_equal(z.n_train_7,z.n_train_6)
        np.testing.assert_array_equal(z.max_train_expiry_7,z.max_train_expiry_6)
    def test_variant_invariants(self):
        a=self.pred[self.pred.model=="R3_down"].copy()
        z=_variant(a,"zero",rho=0.)
        np.testing.assert_array_equal(z.multiplier,np.ones(len(a)))
        c=_variant(a,"clip",clip=(.8,1.25))
        self.assertGreaterEqual(c.multiplier.min(),.8-1e-12)
        self.assertLessEqual(c.multiplier.max(),1.25+1e-12)
        s=_variant(a,"smooth",smoothing=.25)
        self.assertTrue(np.all(s.loc[~s.q_available,"option_increment"]==0))
    def test_bootstrap_deterministic_and_whole_date(self):
        a=self.pred[self.pred.model=="R3_down"];b=self.pred[self.pred.model=="R0"]
        x=paired_loss_bootstrap(a,b,"qlike",block=3)
        y=paired_loss_bootstrap(a,b,"qlike",block=3)
        self.assertEqual(x,y);self.assertEqual(x["n"],66);self.assertEqual(x["dates"],11)

class TestFits(unittest.TestCase):
    def test_log_ridge_intercept_unpenalized(self):
        X=np.ones((4,1));y=np.array([.1,.2,-.1,.6])
        b,d=fit_log(X,y,ridge=10.)
        self.assertAlmostEqual(b[0],y.mean(),places=13)
        self.assertAlmostEqual(np.exp(d["log_smear"]),np.exp(y-y.mean()).mean(),places=13)
    def test_qlike_intercept(self):
        X=np.ones((4,1));y=np.array([.1,.2,-.1,.6])
        b,d=fit_qlike(X,y,ridge=10.)
        self.assertTrue(d["success"]);self.assertAlmostEqual(b[0],np.log(np.exp(y).mean()),places=12)
    def test_qlike_numeric_gradient_at_solution(self):
        rng=np.random.default_rng(70);X=np.column_stack([np.ones(30),rng.normal(size=(30,2))]);y=rng.normal(size=30)
        b,d=fit_qlike(X,y,1.)
        def objective(b):
            u=y-X@b
            return np.mean(np.exp(u)-u-1)+.5*(b[1:]@b[1:])/len(y)
        h=1e-6;e=np.eye(len(b))*h
        num=np.array([(objective(b+x)-objective(b-x))/(2*h) for x in e])
        self.assertTrue(d["success"]);self.assertLess(np.max(np.abs(num)),1e-7)
if __name__=="__main__":unittest.main()

