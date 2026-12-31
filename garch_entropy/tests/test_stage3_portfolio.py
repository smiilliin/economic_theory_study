import unittest
import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative
from garch_entropy.stage3_portfolio import (objective,solve_target,trade,portfolio_targets,
    prospective_plan_table,volatility_match,stats,exposure_matched,turnover_matched,evaluate_prospective)

class TestStage3Portfolio(unittest.TestCase):
    def setUp(self):
        self.r=np.array([[-.12,.05,.02,.001],[.15,-.05,.08,.003],[.02,.1,-.08,.001],
                         [-.04,.03,.09,.002],[.12,.15,.11,.004],[.05,-.12,.03,.004]])
        self.p=np.full(len(self.r),1/len(self.r))
        self.tickers=["MSFT","KO","XOM","SGOV"]
        self.old=np.array([.1,.2,.3,.4])
        self.signals=[dict(kl=.03+i*.01,cg_kl_quantile=.01+i*.005,micro_kl=.01,
                        macro_p=np.array([.01,.14,.65,.17,.03]),macro_q=np.array([.03,.20,.58,.16,.03]))
                        for i in range(3)]
    def test_gradient(self):
        x=np.r_[self.old,np.abs(self.old-.25)]
        bonus=np.array([.01,.005,0,0])
        for kind in ("mv","crra","entropic","tracking","dro"):
            a=np.r_[x[:4],.13,x[4:]] if kind=="dro" else x
            f=lambda y:objective(y,self.r,self.p,kind,4.,.03,bonus,.001,self.old)[0]
            g=objective(a,self.r,self.p,kind,4.,.03,bonus,.001,self.old)[1]
            np.testing.assert_allclose(g,approx_derivative(f,a).ravel(),atol=2e-8,err_msg=kind)
    def test_cap_and_dro_dual(self):
        w,d=solve_target(self.r,self.p,"dro",current=self.old,fee=.001)
        self.assertLessEqual(w[:-1].max(),.300001)
        self.assertAlmostEqual(w.sum(),1,12)
        self.assertLessEqual(d["adversary_kl"],.03+1e-8)
        self.assertLess(abs(d["duality_gap"]),1e-5)
        self.assertLess(d["epigraph_slack"],1e-7)
    def test_explicit_p_only(self):
        f={"geometric":(self.r,self.p)}
        m=portfolio_targets(self.r,self.p,tickers=self.tickers,current=self.old,fused=f)
        self.assertEqual(set(m),set("M%02d"%i for i in range(6)))
        self.assertTrue(all(d["quote_status"]=="P_only_no_option_signal" for _,d in m.values()))
    def test_all_fusion_policies(self):
        f={k:(self.r,self.p) for k in ("geometric","macro","arithmetic","dynamic")}
        for mode in ("full","partial","deadband","cost_aware"):
            m=portfolio_targets(self.r,self.p,tickers=self.tickers,current=self.old,fused=f,signals=self.signals,adjustment=mode)
            self.assertEqual(len(m),15,mode)
            for name,(w,d) in m.items():
                self.assertAlmostEqual(w.sum(),1,10,name)
                self.assertTrue(np.all(w>=0),name)
                self.assertLessEqual(w[:-1].max(),.300001,name)
    def test_equalweight(self):
        m=portfolio_targets(self.r,self.p,tickers=self.tickers,current=self.old)
        np.testing.assert_allclose(m["M00"][0],np.full(4,.25))
    def test_self_financing_sgov(self):
        scale,turn=trade(np.array([0,0,0,1.]),np.array([.3,0,0,.7]),.001)
        self.assertAlmostEqual(scale+.001*turn,1.,12)
        self.assertGreater(turn,.59)
        self.assertLess(turn,.61)
    def test_match_all(self):
        target=np.array([.2,.25,.1,.45])
        m=exposure_matched(self.r,self.p,target)
        ew,diag=m["risk_weight_matched_EW"]
        self.assertAlmostEqual(ew[:-1].sum(),target[:-1].sum(),12)
        # construct exact feasible equal risky-sleeve target
        ew0=np.array([.15,.15,.15,.55]);target_vol=stats(self.r,self.p,ew0)[1]
        ew,diag=volatility_match(self.r,self.p,target_vol)
        self.assertTrue(diag["vol_match_feasible"]);self.assertAlmostEqual(stats(self.r,self.p,ew)[1],target_vol,12)
        ew,diag=turnover_matched(np.array([0,0,0,1.]),np.full(4,.25),.001,.4)
        self.assertTrue(diag["turnover_match_feasible"])
        self.assertLess(abs(diag["turnover_match_error"]),1e-8)
    def test_plan_shape(self):
        r,d,m=prospective_plan_table(self.r,self.p,tickers=self.tickers)
        self.assertEqual(len(d),6*6*4);self.assertEqual(len(m),len(d)*3)
        self.assertEqual(len(r),len(d)+4)
        self.assertEqual(set(r.performance_status),{"awaiting_realized_return"})
    def test_ledger_maturity(self):
        ticker_prices=pd.DataFrame({"MSFT":[100,110],"SGOV":[100,101]},index=pd.to_datetime(["2026-01-02","2026-02-03"]))
        row=dict(snapshot_id="a",policy_id="M00",as_of="2026-01-02T14:00:00-05:00",recorded_at="2026-01-02T15:00:00-05:00",
                execution_date="2026-01-02",target_date="2026-02-03",committed=True,w_MSFT=.3,w_SGOV=.7,cost_fraction=.001)
        mature=evaluate_prospective([row],ticker_prices,as_of="2026-02-04T16:30:00-05:00")
        self.assertEqual(mature.status.iloc[0],"matured_hypothetical")
        self.assertAlmostEqual(mature.net_total_return.iloc[0],(1-.001)*(.3*1.1+.7*1.01)-1,12)
        early=evaluate_prospective([row],ticker_prices,as_of="2026-02-03T12:30:00-05:00")
        self.assertEqual(early.status.iloc[0],"pending_immature")
        late=evaluate_prospective([dict(row,recorded_at="2026-01-03T15:00:00-05:00")],ticker_prices,as_of="2026-02-04T16:30:00-05:00")
        self.assertEqual(late.status.iloc[0],"blocked_not_as_of")
        no=evaluate_prospective([dict(row,committed=False)],ticker_prices,as_of="2026-02-04T16:30:00-05:00")
        self.assertEqual(no.status.iloc[0],"blocked_no_prospective_record")

    def test_buyhold_initial_cost_and_drift(self):
        plan,_,_=prospective_plan_table(self.r,self.p,tickers=self.tickers,fees=[.001])
        row=plan[plan.policy_id=="BuyHold"].iloc[0]
        self.assertGreater(row.cost_fraction,0.)
        self.assertAlmostEqual(row.pre_SGOV,1.,12)
        self.assertAlmostEqual(row.w_SGOV,.25,12)
        drift=np.array([.4,.1,.2,.3])
        plan,_,_=prospective_plan_table(self.r,self.p,tickers=self.tickers,fees=[.001],current={"BuyHold":drift})
        row=plan[plan.policy_id=="BuyHold"].iloc[0]
        self.assertAlmostEqual(row.w_MSFT,.4,12)
        self.assertAlmostEqual(row.cost_fraction,0.,12)
    def test_mature_summary_contiguous_and_overlap(self):
        from garch_entropy.stage3_portfolio import summarize_matured,paired_matured_bootstrap
        dates=pd.date_range("2024-01-01",periods=25,freq="7D")
        evals=[]
        for policy in ("M00","M03"):
            for i in range(24):
                evals.append(dict(policy_id=policy,fee=.001,adjustment="full",eta=1.,horizon=5,status="matured_hypothetical",
                    execution_date=dates[i],target_date=dates[i+1],net_total_return=.002+(policy=="M03")*.001,
                    sgov_total_return=.001,cost_fraction=0.,turnover=0.,
                    pre_MSFT=.3,pre_SGOV=.7,post_MSFT=.3,post_SGOV=.7))
        m=summarize_matured(evals,min_periods=12,min_calendar_days=100)
        self.assertEqual(set(m.status),{"matured_hypothetical_endpoint_metrics"})
        bs=paired_matured_bootstrap(evals,min_periods=12,replicates=100)
        self.assertEqual(bs.status.iloc[0],"matured_hypothetical")
        self.assertAlmostEqual(bs.paired_mean.iloc[0],.001,12)
        evals[1]["execution_date"]=dates[0]
        m=summarize_matured(evals,min_periods=12,min_calendar_days=100)
        self.assertIn("blocked_noncontiguous_or_overlap",m.status.tolist())
    def test_cli_temp_only(self):
        import tempfile,json,sys,subprocess
        from pathlib import Path
        with tempfile.TemporaryDirectory(prefix="garch_stage3_test_") as d:
            p=Path(d);input_=p/"synthetic_test.json";out=p/"smoke"
            input_.write_text(json.dumps(dict(tickers=self.tickers,R=self.r.tolist(),p=self.p.tolist(),fees=[.001])),encoding="utf-8")
            subprocess.run([sys.executable,"-B","-m","garch_entropy.stage3_portfolio","--input",str(input_),"--output",str(out)],check=True,capture_output=True)
            status=pd.read_csv(out/"portfolio_evaluation_status.csv")
            self.assertEqual(status.status.iloc[0],"blocked_no_matured_prospective_observations")
            rows=pd.read_csv(out/"portfolio_policy_summary.csv")
            self.assertFalse(rows.committed.any())
            self.assertEqual(set(rows.policy_id),set("M%02d"%i for i in range(6))|{"BuyHold"})


if __name__=="__main__":unittest.main()


