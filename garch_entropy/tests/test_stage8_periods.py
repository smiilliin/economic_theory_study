import unittest
import numpy as np
import pandas as pd
from garch_entropy.stage8_periods import (read_native,get_market_regimes,period_contributions,period_loo,
                    regime_performance,native_bootstrap,paired_period_bootstrap,holm_table,summarize_selected)

class TestFrozenPeriods(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest,cls.daily,cls.targets=read_native("research_results_stage8/frozen_model_manifest.json")
        cls.labels=get_market_regimes(cls.daily,cls.targets)
        cls.period=period_contributions(cls.daily,cls.targets,cls.labels)
        cls.loo=period_loo(cls.daily,cls.period)
    def test_complete_frozen_paths(self):
        self.assertEqual(len(self.daily),9*231)
        self.assertEqual(len(self.period),99)
        self.assertTrue((self.period.days==21).all())
        self.assertTrue((self.targets.max_risky_weight<=.3000001).all())
        for m,g in self.daily.groupby("model_id"):
            p=self.period[self.period.model_id==m]
            self.assertAlmostEqual(p.log_return_contribution.sum(),np.log(g.nav.iloc[-1]),places=11)
            self.assertAlmostEqual(p.log_return_contribution_absolute_share.sum(),1.,places=11)
    def test_strict_earlier_vol_median(self):
        r=self.labels.sort_values("cohort")
        self.assertTrue(pd.isna(r.iloc[0].prior_observation_vol_median))
        self.assertEqual(r.iloc[0].volatility_regime,"missing_warmup")
        for j in range(1,len(r)):
            self.assertAlmostEqual(r.iloc[j].prior_observation_vol_median,float(r.trailing_annual_vol.iloc[:j].median()),places=12)
            self.assertEqual(r.iloc[j].prior_vol_observation_count,j)
        self.assertTrue((r.history_end<=r.cohort).all())
        self.assertTrue((r.realized_proxy_classification=="ex_post_descriptive_only").all())
        self.assertEqual((r.half=="first5").sum(),5)
    def test_loo_is_additive_no_bridge(self):
        self.assertEqual(len(self.loo),99)
        self.assertTrue((self.loo.days==210).all())
        self.assertTrue((self.loo.periods==10).all())
        np.testing.assert_allclose(self.loo.log_return_contribution+self.loo.omitted_log_contribution,self.loo.original_log_return,atol=1e-12)
        self.assertFalse(self.loo.retrained.any())
        gap=self.loo[~self.loo.contiguous_days]
        self.assertEqual(len(gap),9*9)
        self.assertTrue(gap.mdd_contiguous_only.isna().all())
        self.assertTrue(self.loo.continuous_cagr.isna().all())
    def test_regime_first_date_not_assigned_high_low(self):
        d=regime_performance(self.daily,self.labels)
        miss=d[(d.regime_type=="volatility_regime")&(d.regime=="missing_warmup")]
        self.assertEqual(len(miss),9)
        self.assertTrue((miss.periods==1).all())
    def test_bootstrap_equivalent_same_budget(self):
        b=native_bootstrap(self.daily,self.manifest)
        self.assertEqual(len(b),20)
        self.assertTrue((b.replicates==4000).all())
        self.assertTrue(b[(b.model=="M2")&(b.reference=="C2")].practical_equivalence_1e7.all())
        self.assertTrue((b.p_holm>=b.p_boot_centered-1e-14).all())

class TestBootstrapMath(unittest.TestCase):
    def test_known_constant_delta(self):
        a=pd.DataFrame({"date":["a","b","c","d"],"cohort":["a","a","b","b"],"daily_return":[.01,.01,.01,.01]})
        b=a.copy();b["daily_return"]=0.
        x=paired_period_bootstrap(a,b,blocks=(1,2),replicates=4000,seed=4)
        expected=2*np.log1p(.01)
        np.testing.assert_allclose(x.estimate_mean_period_log_diff,expected)
        np.testing.assert_allclose(x.ci_low,expected);np.testing.assert_allclose(x.ci_high,expected)
        np.testing.assert_allclose(x.p_boot_centered,1/4001)
    def test_reject_unpaired_dates(self):
        a=pd.DataFrame({"date":["a","b","c"],"cohort":["a","a","b"],"daily_return":[.01,.02,.03]})
        b=a.copy();b.loc[1,"cohort"]="b"
        with self.assertRaises(ValueError):paired_period_bootstrap(a,b)
    def test_holm(self):
        x=holm_table([dict(family="f",block=3,p_boot_centered=.01),dict(family="f",block=3,p_boot_centered=.04),dict(family="f",block=3,p_boot_centered=.03)])
        np.testing.assert_allclose(x.p_holm,[.03,.06,.06])
    def test_gap_step_not_compound_drawdown(self):
        a=pd.DataFrame(dict(date=["a","c"],cohort=["a","c"],day_index=[0,2],daily_return=[-.1,-.1],
                       daily_sgov=[0.,0.],turnover=[0.,0.],cost=[0.,0.]))
        d=summarize_selected(a)
        self.assertFalse(d["contiguous_days"]);self.assertTrue(np.isnan(d["mdd_contiguous_only"]))
        self.assertAlmostEqual(d["worst_retained_contiguous_segment_mdd"],-.1)
        self.assertAlmostEqual(d["selected_return_aggregate"],-.19)

if __name__=="__main__":unittest.main()

