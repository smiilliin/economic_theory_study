import unittest
import numpy as np
from garch_entropy.stage6_signals import (build_signal_data,budget_for_date,signals_for_date,gibbs_budget,verify_gibbs,
    METRICS,CONTROL_METRICS,ETA_GRID,PLACEBOS,TICKERS,_signal_vector,_transformed)

class TestGibbs(unittest.TestCase):
    def test_eta_zero_exact(self):
        ref=np.arange(1.,7.);ref/=ref.sum()
        b,d=gibbs_budget([.1,-.3,np.nan,2.,-.9,0.],0.,b_ref=ref)
        np.testing.assert_allclose(b,ref/ref.sum(),atol=0,rtol=0)
    def test_defensive_reward_and_neutral(self):
        x=[.5,-.5,np.nan,.2,np.nan,-.1]
        a,d=gibbs_budget(x,2.,"defensive");b,e=gibbs_budget(x,2.,"reward")
        self.assertLess(a[0],a[1]);self.assertGreater(b[0],b[1])
        self.assertEqual(d["multiplier"][2],1.);self.assertEqual(e["multiplier"][4],1.)
        self.assertAlmostEqual(a.sum(),1.,places=14);self.assertTrue((a>0).all())
    def test_variational_identity(self):
        t=verify_gibbs()
        self.assertTrue(t.solver_success.all())
        self.assertLess(t.gibbs_gap.abs().max(),1e-12)
        self.assertLess(t.identity_error.max(),1e-11)
        self.assertLess(t.direct_l1_error.max(),1e-5)
        self.assertLess(t.gradient_error.max(),1e-6)
    def test_rank_ties(self):
        x=np.array([0.,1.,2.]);r,_=_transformed(x,np.array([1.,1.,2.]),"rank")
        np.testing.assert_allclose(r,[-.5,-1/6,1/3])
    def test_z_clip(self):
        z,raw=_transformed(np.array([100.,0.]),np.array([0.,1.,2.]),"z")
        self.assertEqual(z[0],3.);self.assertGreater(raw[0],3.)
        self.assertEqual(z[1],-1.)

class TestHistoricalSignals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=build_signal_data()
        cls.dates=sorted(cls.data)
    def test_coverage(self):
        self.assertEqual(len(self.data),11)
        self.assertEqual(sum(r["q_available"] for g in self.data.values() for r in g),44)
        for date,rows in self.data.items():
            self.assertEqual([r["ticker"] for r in rows],list(TICKERS))
            for r in rows:
                if not r["q_available"]:self.assertTrue(all(np.isnan(r[m]) for m in METRICS))
                self.assertTrue(all(np.isfinite(r[m]) for m in CONTROL_METRICS))
    def test_warmup_and_noq(self):
        for date in self.dates[:3]:
            b,d=budget_for_date(date,data=self.data)
            np.testing.assert_allclose(b,np.ones(6)/6)
            self.assertEqual(d["available_scores"],0)
        n=0
        for date in self.dates[3:]:
            b,d=budget_for_date(date,data=self.data)
            n+=d["available_scores"]
            mask=~np.asarray(d["q_available_mask"])
            self.assertTrue(np.isnan(np.asarray(d["signal_scores"])[mask]).all())
            np.testing.assert_allclose(np.asarray(d["multiplier"])[mask],1.)
            self.assertLess(d["prior_last_date"],date)
        self.assertEqual(n,33)
    def test_future_perturbation_no_effect(self):
        from copy import deepcopy
        d=self.dates[5]
        a,x=budget_for_date(d,data=self.data,transform="z")
        clone=deepcopy(self.data)
        for day,rows in clone.items():
            if day>d:
                for r in rows:r["cg_kl_quantile"]=1e9
        b,y=budget_for_date(d,data=clone,transform="z")
        np.testing.assert_array_equal(a,b)
        self.assertEqual(x["prior_observations"],y["prior_observations"])
    def test_placebo_preserves_missing_and_seed(self):
        date=self.dates[-2]
        base,d=budget_for_date(date,data=self.data,transform="z")
        mask=np.isfinite(np.asarray(d["signal_scores"]))
        for pl in PLACEBOS[1:]:
            a,x=budget_for_date(date,data=self.data,transform="z",placebo=pl)
            b,y=budget_for_date(date,data=self.data,transform="z",placebo=pl)
            np.testing.assert_array_equal(a,b)
            v=np.asarray(x["signal_scores"])
            self.assertTrue(np.isnan(v[~mask]).all())
            if pl=="permute":
                np.testing.assert_allclose(np.sort(v[mask]),np.sort(np.asarray(d["signal_scores"])[mask]))
            if pl=="delay":
                self.assertLess(x["delay_source_date"],date)
            if pl=="noise":
                self.assertAlmostEqual(x["scale_rms_before"],x["scale_rms_after"],places=12)
    def test_placebo_common_across_eta_direction(self):
        date=self.dates[-1]
        for pl in PLACEBOS:
            a,d=budget_for_date(date,data=self.data,eta=.25,direction="defensive",placebo=pl)
            b,e=budget_for_date(date,data=self.data,eta=4.,direction="reward",placebo=pl)
            np.testing.assert_allclose(d["signal_scores"],e["signal_scores"],equal_nan=True)
    def test_controls_matched_mask(self):
        date=self.dates[3]
        full,d=budget_for_date(date,data=self.data,metric="garch_vol")
        matched,e=budget_for_date(date,data=self.data,metric="garch_vol",mask_q=True)
        self.assertEqual(d["available_scores"],6)
        self.assertEqual(e["available_scores"],e["q_available"])
        self.assertTrue(np.isnan(np.asarray(e["signal_scores"])[~np.asarray(e["q_available_mask"])]).all())

if __name__=="__main__":unittest.main()


