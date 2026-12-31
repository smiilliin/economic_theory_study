"""Mathematical and no-future-information tests, synthetic fixtures only."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from garch_entropy.stage7_panel import conditional_variance_sum,variance_error,option_extensions,prior_error
from garch_entropy.stage6_predictive import garch_path_vol
from garch_entropy.stage5_budget import _signal_from_frame


class TestVarianceModels(unittest.TestCase):
    def test_expected_variance_excludes_daily_mean_squared(self):
        m=SimpleNamespace(mu=.003,omega=.00001,alpha=.15,beta=.80,nu=6.,next_var=.0003)
        D=6;vals=[m.next_var]
        for _ in range(D-1):vals.append(m.omega+(.95)*vals[-1])
        self.assertAlmostEqual(conditional_variance_sum(m,D),sum(vals),places=14)
        # Stage6 forecasts expected squared log returns, explicitly different.
        old=garch_path_vol(m,D)**2*D/252
        self.assertAlmostEqual(old-conditional_variance_sum(m,D),D*m.mu**2,places=14)

    def test_log_variance_target(self):
        self.assertAlmostEqual(variance_error(.01,.04,0.),np.log(4.))
        self.assertAlmostEqual(variance_error(.01,.01),0.)
        with self.assertRaises(ValueError):variance_error(0.,0.,0.)
        with self.assertRaises(ValueError):variance_error(.01,-.01)

    def test_no_future_matured_feature(self):
        # e.g. prior forecast expiry equals current observation date: excluded.
        f=pd.DataFrame({"date":["2026-01-01","2026-01-15","2026-02-01","2026-01-01"],
                        "expiry":["2026-01-25","2026-02-01","2026-02-25","2026-01-25"],
                        "ticker":["A","A","A","B"],"y":[.3,99.,100.,200.]})
        self.assertEqual(prior_error(f,"2026-02-01","A"),(.3,"2026-01-01","2026-01-25"))
        self.assertTrue(np.isnan(prior_error(f,"2026-01-25","A")[0]))
        # Alter all not-yet-observed outcomes.
        f.loc[pd.to_datetime(f.expiry)>=pd.Timestamp("2026-02-01"),"y"]=-1e9
        self.assertEqual(prior_error(f,"2026-02-01","A"),(.3,"2026-01-01","2026-01-25"))


class TestNewInformationDefinitions(unittest.TestCase):
    def setUp(self):
        self.s=np.array([.7,.8,.95,.99,1.1,1.3])
        self.p=np.array([.04,.06,.2,.3,.25,.15])
        self.q=np.array([.10,.13,.18,.17,.27,.15])

    def test_terminal_variance_gap_and_ratio(self):
        z,detail=option_extensions(self.s,self.p,self.q)
        r=self.s-1
        vp=self.p@((r-self.p@r)**2);vq=self.q@((r-self.q@r)**2)
        self.assertAlmostEqual(z["terminal_variance_gap"],vq-vp)
        self.assertAlmostEqual(z["terminal_variance_ratio"],vq/vp)
        self.assertAlmostEqual(z["lower_tail_premium"],(self.q-self.p)@np.maximum(-r,0.))

    def test_stage6_fixed_threshold_includes_exact_tie_correctly(self):
        f=pd.DataFrame({"state":self.s,"P":self.p,"Q":self.q})
        old=_signal_from_frame(f,1.)
        extra,detail=option_extensions(self.s,self.p,self.q)
        self.assertAlmostEqual(extra["down_diff_fixed_0p05"],old["down_prob_diff"],places=15)
        self.assertAlmostEqual(detail["down_diff_fixed_0p05"]["p_event"],.1)
        self.assertAlmostEqual(detail["down_diff_fixed_0p05"]["q_event"],.23)

    def test_quantiles_strict_boundary_mass_reported(self):
        extra,detail=option_extensions(self.s,self.p,self.q)
        q=detail["down_diff_pquantile_0p05"]
        self.assertAlmostEqual(q["cut_simple_return"],-.2)
        self.assertAlmostEqual(q["p_event"],.04)
        self.assertAlmostEqual(q["q_event"],.10)
        self.assertAlmostEqual(q["signal"],.06)

    def test_identical_distributions(self):
        z,_=option_extensions(self.s,self.p,self.p)
        self.assertAlmostEqual(z["terminal_variance_gap"],0)
        self.assertAlmostEqual(z["terminal_variance_ratio"],1)
        self.assertAlmostEqual(z["lower_tail_premium"],0)
        self.assertAlmostEqual(z["lower_tail_es_premium"],0)
        self.assertTrue(all(abs(v)<1e-14 for k,v in z.items() if k.startswith("down_diff")))


if __name__=="__main__":
    unittest.main()

