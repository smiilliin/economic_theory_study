import unittest
import numpy as np
import pandas as pd
from garch_entropy.stage8_interface import prospective_calibration,evaluate_observation
from garch_entropy.stage8_common import OLD7
class ProspectiveInterfaceTests(unittest.TestCase):
    def test_no_current_or_future_labels(self):
        p=pd.read_csv(OLD7/'garch_risk_forecast_errors.csv')
        date='2026-10-06';cur=p[p.date==date].copy()
        a,_=prospective_calibration(p,cur)
        x=p.copy();x.loc[p.expiry>=date,'RV2']*=10000;cur['RV2']=9999.
        b,_=prospective_calibration(x,cur)
        self.assertTrue(a.RV2.isna().all());self.assertTrue(b.RV2.isna().all())
        np.testing.assert_array_equal(a.multiplier,b.multiplier)
    def test_same_exposure_M1_B1(self):
        rng=np.random.default_rng(9);R=np.column_stack([rng.normal(.02,.08,(512,6)),np.full(512,.003)])
        p=np.full(512,1/512);x=R[:,:6]-p@R[:,:6]
        c=dict(R=R,p=p,Sigma=x.T@(x*p[:,None]),D=21,date=pd.Timestamp('2026-01-05'),h=np.zeros((756,6)))
        a=evaluate_observation(c,'M1',exposure_policy='fixed67')
        b=evaluate_observation(c,'B1',exposure_policy='fixed67')
        np.testing.assert_array_equal(a['target_weights'],b['target_weights'])
        self.assertAlmostEqual(a['risky_exposure'],6/7)
if __name__=='__main__':unittest.main()
