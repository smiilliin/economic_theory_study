"""Synthetic mathematical and temporal-leakage tests only."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from garch_entropy.stage6_predictive import (
    annualized_qv,garch_path_vol,weighted_spearman,_date_weights,holm,
    ridge_train_predict,prior_matured,rolling_predictions,summarize_incremental,
    METRICS,OUTCOMES,BASE_FEATURES,
)


class TestPathRisk(unittest.TestCase):
    def test_annualized_qv(self):
        r=np.array([.01,-.02,.015])
        self.assertAlmostEqual(annualized_qv(r),np.sqrt(252*np.mean(r*r)))
        self.assertEqual(annualized_qv(np.zeros(5)),0.)
        with self.assertRaises(ValueError):annualized_qv([])

    def test_garch_path_forecast_recursion(self):
        m=SimpleNamespace(mu=.001,omega=.00001,alpha=.10,beta=.85,nu=5.,next_var=.0004)
        h=[m.next_var]
        for _ in range(4):h.append(m.omega+(.95)*h[-1])
        expected=np.sqrt(252*np.mean(np.array(h)+m.mu*m.mu))
        self.assertAlmostEqual(garch_path_vol(m,5),expected,places=12)
        self.assertAlmostEqual(garch_path_vol(m,1),np.sqrt(252*(m.next_var+m.mu**2)))
        with self.assertRaises(ValueError):garch_path_vol(m,1.5)
        m.nu=2.
        with self.assertRaises(ValueError):garch_path_vol(m,4)


class TestDateBootstrap(unittest.TestCase):
    def test_weighted_spearman_matches_duplicate_observations_with_ties(self):
        x=np.array([2.,1.,2.,5.,6.,4.]);y=np.array([4.,3.,4.,2.,7.,2.])
        w=np.array([[2,1,0,3,1,2],[0,1,1,3,0,0],[1,1,1,1,1,1]])
        actual=weighted_spearman(x,y,w)
        expected=[spearmanr(np.repeat(x,j),np.repeat(y,j)).statistic for j in w]
        np.testing.assert_allclose(actual,expected,atol=1e-13)

    def test_date_blocks_preserve_cross_section(self):
        labels=["2026-01-02","2026-01-02","2026-02-02","2026-03-03","2026-03-03"]
        count,idx,days=_date_weights(labels,n_boot=200,block=2,seed=71)
        self.assertEqual(len(days),3)
        np.testing.assert_allclose(count.sum(axis=1),3.)
        np.testing.assert_array_equal(count[:,idx[0]],count[:,idx[1]])
        np.testing.assert_array_equal(count[:,idx[3]],count[:,idx[4]])

    def test_holm_adjustment(self):
        f=pd.DataFrame({"scope":["a"]*4,"p_boot_centered":[.01,.04,.03,np.nan]})
        x=holm(f,["scope"])
        np.testing.assert_allclose(x.p_holm.to_numpy()[:3],[.03,.06,.06])
        self.assertTrue(np.isnan(x.p_holm.iloc[3]))


class TestStrictMaturity(unittest.TestCase):
    def test_expiry_strictly_prior_to_test(self):
        f=pd.DataFrame({"date":["2026-01-01","2026-01-02","2026-01-03","2026-02-01"],
                        "expiry":["2026-01-20","2026-02-01","2026-02-05","2026-02-25"]})
        self.assertEqual(prior_matured(f,"2026-02-01").index.tolist(),[0])

    def test_ridge_constant_features(self):
        X=np.ones((5,2));y=np.arange(5.)
        np.testing.assert_allclose(ridge_train_predict(X,y,np.ones((2,2))),2.)

    def test_rolling_forecast_invariant_to_future_or_unmatured_outcomes(self):
        # Pure synthetic fixture; all outcomes are invented for leakage testing only.
        rows=[]
        for i,d in enumerate(pd.date_range("2026-01-01",periods=7,freq="15D")):
            for j in range(3):
                r=dict(date=d.strftime("%Y-%m-%d"),expiry=(d+pd.Timedelta(days=18)).strftime("%Y-%m-%d"),ticker=str(j))
                r.update({k:.1*i+.13*j+.02*z for z,k in enumerate(BASE_FEATURES)})
                r.update({k:.2*i-.11*j+.03*z for z,k in enumerate(METRICS)})
                r.update({k:.05*i+.02*j-.01*z for z,k in enumerate(OUTCOMES)})
                rows.append(r)
        f=pd.DataFrame(rows)
        before,_=rolling_predictions(f,min_dates=1,min_rows=3)
        d=pd.Timestamp("2026-03-02")
        changed=f.copy()
        mask=pd.to_datetime(changed.expiry)>=d
        # Includes same-date test as well as before-date but immature response.
        changed.loc[mask,list(OUTCOMES)]+=10000
        after,_=rolling_predictions(changed,min_dates=1,min_rows=3)
        pick=before.date.eq(d.strftime("%Y-%m-%d"));p2=after.date.eq(d.strftime("%Y-%m-%d"))
        self.assertTrue(pick.any())
        np.testing.assert_allclose(before.loc[pick,["base_prediction","augmented_prediction"]],
                                   after.loc[p2,["base_prediction","augmented_prediction"]])
        self.assertTrue((pd.to_datetime(before.train_last_expiry)<pd.to_datetime(before.date)).all())
        summary=summarize_incremental(before)
        self.assertEqual(len(summary),len(METRICS)*len(OUTCOMES))
        self.assertTrue(summary.p_holm.between(0.,1.).all())


if __name__=="__main__":
    unittest.main()

