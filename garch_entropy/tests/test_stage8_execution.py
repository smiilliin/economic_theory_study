import unittest
import numpy as np
import pandas as pd
from garch_entropy.stage8_execution import simulate
from garch_entropy.stage3_portfolio import trade

class ExecutionTests(unittest.TestCase):
    def setUp(self):
        idx=pd.bdate_range("2026-01-05",periods=9)
        self.close=pd.DataFrame({
            "A":[100,102,105,104,111,107,108,112,109],
            "B":[50,49,51,54,55,58,57,56,60],
            "SGOV":100*np.exp(.0001*np.arange(9))},index=idx)
        self.t=pd.DataFrame([
            dict(frozen_model="model",policy="exact",date="2026-01-02",execution=str(idx[0].date()),
                 end=str(idx[4].date()),A=.3,B=.2,SGOV=.5,success=True),
            dict(frozen_model="model",policy="exact",date=str(idx[3].date()),execution=str(idx[4].date()),
                 end=str(idx[-1].date()),A=.1,B=.3,SGOV=.6,success=True)
        ])

    def test_legacy_interval_equivalence(self):
        d,e,s=simulate(self.close,self.t,.001,0)
        cur=np.array([0.,0.,1.]);nav=1.;ref=[];turn=[];costs=[]
        for r in self.t.itertuples():
            w=np.array([r.A,r.B,r.SGOV]);scale,t=trade(cur,w,.001)
            cost=nav*(1-scale);holding=nav*scale*w
            x=self.close.loc[r.execution:r.end].div(self.close.loc[r.execution]).to_numpy()
            vals=x@holding;ref+=list(vals[1:]);turn.append(t);costs.append(cost)
            nav=vals[-1];cur=holding*x[-1]/nav
        np.testing.assert_allclose(d.nav,ref,atol=1e-13)
        self.assertAlmostEqual(s["turnover"],sum(turn))
        self.assertAlmostEqual(s["cumulative_cost_relative_initial"],sum(costs))
        self.assertLess(s["max_self_financing_error"],1e-12)

    def test_delay_cash_and_common_endpoints(self):
        d,e,s=simulate(self.close,self.t,.001,2)
        self.assertEqual(s["days"],len(self.close)-1)
        self.assertEqual(s["initial_sgov_days"],2)
        self.assertEqual(s["common_start"],str(self.close.index[0].date()))
        self.assertEqual(s["common_end"],str(self.close.index[-1].date()))
        np.testing.assert_allclose(d.daily_return.iloc[:2],d.daily_sgov.iloc[:2],atol=1e-14)
        np.testing.assert_array_equal(d.turnover.iloc[:2],np.zeros(2))
        self.assertEqual(set(e.actual_execution),{str(self.close.index[2].date()),str(self.close.index[6].date())})
        self.assertEqual(e.iloc[0].first_return_date,str(self.close.index[3].date()))

    def test_fee_monotonic_fixed_targets(self):
        values=[]
        for fee in [0.,.0005,.001,.003,.005]:
            _,_,s=simulate(self.close,self.t,fee,1)
            values.append(s["period_return"])
        self.assertTrue(np.all(np.diff(values)<0))

    def test_delayed_event_past_end_skipped(self):
        t=self.t.copy()
        dt=str(self.close.index[-2].date())
        t.loc[0,"end"]=dt;t.loc[1,"execution"]=dt
        d,e,s=simulate(self.close,t,.001,2)
        self.assertEqual(s["executed_events"],1)
        self.assertEqual(s["skipped_events"],1)
        self.assertEqual(s["days"],8)
        self.assertEqual(e.iloc[-1].skip_reason,"delayed close at or beyond common evaluation end")

    def test_invalid_cap_and_endpoints(self):
        t=self.t.copy();t.loc[0,["A","B","SGOV"]]=[.4,.1,.5]
        with self.assertRaises(ValueError):simulate(self.close,t)
        with self.assertRaises(ValueError):simulate(self.close,self.t,end=self.close.index[-2])

    def test_annualized_extrapolation_label(self):
        _,_,s=simulate(self.close,self.t,0.,0)
        self.assertTrue(s["annualized_extrapolation"])
        self.assertAlmostEqual(s["cagr_annualized_extrapolation"],(1+s["period_return"])**(252/s["days"])-1)

if __name__=="__main__":unittest.main()

