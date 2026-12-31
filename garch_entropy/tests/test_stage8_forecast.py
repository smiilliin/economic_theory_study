"""Stage8 tests. Synthetic fixtures only for behavioral verification."""
import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
from garch_entropy.stage8_forecast import frozen_predictions,train_match,verify_frozen
from garch_entropy.stage7_calibration import model_specs,prepare_panel,mature_train


class TestFrozenForecast(unittest.TestCase):
    def synthetic_panel(self):
        # Maturity deliberately overlaps the next date, and Q absent for one ticker.
        rows=[]
        for i,date in enumerate(pd.date_range("2026-01-01",periods=8,freq="16D")):
            for j in range(3):
                q=(j!=2)
                v=.008+.0002*i+.001*j
                rows.append(dict(date=date,expiry=date+pd.Timedelta(days=20),ticker=f"T{j}",D=21,
                    V_P=v,RV2=v*np.exp(.2+.1*i-.15*j),q_available=q,
                    down_prob_diff=.05+.01*i+.02*j if q else np.nan,
                    fusion_cvar_delta=.02+.003*i+.005*j if q else np.nan,
                    garch_vol=.2+.01*i+.01*j,garch_cvar=.1+.005*i+.005*j,
                    realized_vol=.25+.003*i+.02*j,past_garch_error=np.nan,
                    recent_downside_vol=.12+.004*i+.002*j,volatility_change=.005*i))
        return pd.DataFrame(rows)

    def manifest(self,panel):
        models=["R0","R1","R1_qlike","R1_matched","R1_matched_qlike","R3_down_qlike","R6_matched_qlike","R7_qlike"]
        return dict(risk_forecast_baselines=models,
                    calibration_specs=[s for s in model_specs(panel,True) if s["model"] in models])

    def test_maturity_exclusion_and_frozen_fallback(self):
        p=self.synthetic_panel()
        manifest=self.manifest(p)
        a,_=frozen_predictions(p,manifest)
        self.assertEqual(len(a),len(p)*8)
        self.assertTrue((pd.to_datetime(a.max_train_expiry).fillna(pd.Timestamp("1900-01-01"))<a.date).all())
        target=p.date.unique()[5]
        changed=p.copy()
        changed.loc[changed.expiry>=target,"RV2"]*=1000
        b,_=frozen_predictions(changed,manifest)
        x=a[a.date==target].sort_values(["model","ticker"])
        y=b[b.date==target].sort_values(["model","ticker"])
        np.testing.assert_allclose(x.multiplier,y.multiplier)
        # Missing-Q R3 must retain common scalar, not zero/fictional signal.
        ref=a[a.model=="R1_qlike"].set_index(["date","ticker"])
        noQ=a[(a.model=="R3_down_qlike")&(~a.q_available)].set_index(["date","ticker"])
        np.testing.assert_allclose(noQ.multiplier,ref.loc[noQ.index].multiplier)

    def test_matched_intercept_training_and_no_new_parameter(self):
        p=self.synthetic_panel();m=self.manifest(p)
        a,_=frozen_predictions(p,m)
        x=a[(a.model=="R3_down_qlike")&a.q_available&a.learned_ready]
        y=a[a.model=="R1_matched_qlike"].merge(x[["date","ticker"]],on=["date","ticker"])
        self.assertGreater(len(x),0)
        self.assertTrue(train_match(x,y))
        # Both masks contain identical actual training keys, not just equal counts.
        p=prepare_panel(p)
        for d in p.date.unique():
            tr=mature_train(p,d)
            down=tr.q_available&tr.down_prob_diff.notna()
            both=down&tr.fusion_cvar_delta.notna()
            self.assertEqual(set(tr[down].index),set(tr[both].index))
        modified=json.loads(json.dumps(m))
        next(s for s in modified["calibration_specs"] if s["model"]=="R3_down_qlike")["ridge"]=2.
        with self.assertRaises(ValueError):
            frozen_predictions(p,modified)


if __name__=="__main__":unittest.main()

