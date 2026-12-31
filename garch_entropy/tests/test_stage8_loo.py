import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from garch_entropy.stage8_loo import restrict_inputs,restrict_context,evaluate,frozen_predictions,SYMS,ASSETS
from garch_entropy.stage6_signals import budget_for_date,build_signal_data

class TestStage8LOO(unittest.TestCase):
    def test_restrict_paths_exact(self):
        R=np.arange(28,dtype=float).reshape(4,7)/100
        p=np.full(4,.25);Sigma=np.eye(6);close=pd.DataFrame(np.ones((4,7)),columns=ASSETS)
        c=dict(R=R,p=p,Sigma=Sigma,irrelevant=2)
        r=restrict_context(c,close,"JPM")
        idx=[0,2,3,4,5,6]
        np.testing.assert_array_equal(r["R"],R[:,idx])
        np.testing.assert_array_equal(r["p"],p)
        np.testing.assert_array_equal(r["Sigma"],Sigma[np.ix_(idx[:-1],idx[:-1])])
        self.assertEqual(r["asset_names"],[t for t in ASSETS if t!="JPM"])
    def test_strict_refit_heldout_invariance(self):
        panel=pd.read_csv("research_results_stage7/garch_risk_forecast_errors.csv")
        data=build_signal_data()
        p,d=restrict_inputs(panel,data,"MSFT")
        poisoned=panel.copy();poisoned.loc[poisoned.ticker=="MSFT","RV2"]=10.
        poisoned.loc[poisoned.ticker=="MSFT","down_prob_diff"]=100.
        p2,d2=restrict_inputs(poisoned,data,"MSFT")
        a,_=frozen_predictions(p);b,_=frozen_predictions(p2)
        np.testing.assert_array_equal(a.multiplier.to_numpy(),b.multiplier.to_numpy())
        self.assertFalse((a.ticker=="MSFT").any())
        exp=pd.to_datetime(a.max_train_expiry).fillna(pd.Timestamp("1900-01-01"))
        self.assertTrue((exp<pd.to_datetime(a.date)).all())
    def test_rank_exclusion_and_renormalization(self):
        panel=pd.read_csv("research_results_stage7/garch_risk_forecast_errors.csv")
        data=build_signal_data();_,d=restrict_inputs(panel,data,"KO")
        date=sorted(d)[-1]
        b,z=budget_for_date(date,data=d,metric="cg_kl_quantile",transform="rank",eta=1.,direction="defensive")
        self.assertEqual(len(b),5);self.assertAlmostEqual(b.sum(),1.,12)
        count=sum(r["q_available"] and np.isfinite(r.get("cg_kl_quantile",np.nan))
                  for dd,rs in d.items() if dd<date for r in rs)
        self.assertEqual(count,z["prior_observations"])
        self.assertTrue(all(r["ticker"]!="KO" for rows in d.values() for r in rows))
        full,_=budget_for_date(date,data=data,metric="cg_kl_quantile",transform="rank",eta=1.,direction="defensive")
        subset=np.delete(full,SYMS.index("KO"));subset/=subset.sum()
        self.assertAlmostEqual(subset.sum(),1.,12)
    def test_execution_exact_cost(self):
        dates=pd.bdate_range("2025-01-01",periods=232)
        prices=np.exp(np.arange(232)*.00015)
        close=pd.DataFrame(np.tile(prices[:,None],(1,7)),index=dates,columns=ASSETS)
        kept=[t for t in ASSETS if t!="MSFT"];w=np.r_[np.full(5,(6/7)/5),1/7]
        rows=[]
        for j in range(11):
            rows.append(dict(excluded_asset="MSFT",training_mode="strict_refit",model="B0",label="EW",date=str(dates[j*21].date()),
                execution=str(dates[j*21].date()),end=str(dates[(j+1)*21].date()),
                risky_exposure=6/7,max_target_risky_weight=w[:-1].max(),concentration=float(w@w),
                risk_concentration=.2,risk_budget_l1_orig=0.,risk_budget_l1_calib=0.,success=True,**dict(zip(kept,w))))
        s,d,e=evaluate(pd.DataFrame(rows),close,"MSFT",.001)
        self.assertEqual(len(d),231);self.assertLess(s["max_self_financing_error"],1e-12)
        self.assertGreater(e.iloc[0].turnover,1.6)
        self.assertLess(e.iloc[1:].turnover.abs().max(),1e-10)
        self.assertEqual(s["days"],231)
        self.assertAlmostEqual(1+s["period_return"],(1-e.iloc[0].execution_cost_fraction)*prices[-1],12)

if __name__=="__main__":unittest.main()

