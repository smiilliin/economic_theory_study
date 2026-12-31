import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from garch_entropy.stage7_matching import ASSETS,A,multiplier_table,self_risk,diag,summarize
from garch_entropy.stage5_matching import covar,exposure_ew,vol_gradient,cvar_gradient

class Stage7MatchingTests(unittest.TestCase):
    def test_variance_factors_not_standard_deviation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'table.csv'
            pd.DataFrame([dict(date='2026-01-01',policy='cal',**{'mult_'+t:4. for t in ASSETS[:-1]},**{t:.1 for t in ASSETS})]).to_csv(path,index=False)
            v=multiplier_table(path,[{'date':'2026-01-01'}],['cal'])['cal','2026-01-01']
            np.testing.assert_allclose(v,np.r_[np.full(6,2.),1.])
    def test_common_risk_and_own_risk_distinct(self):
        rng=np.random.default_rng(98);R=rng.normal(.01,.03,(100,7));R[:,-1]=.001
        p=np.ones(100)/100;C=covar(R,p);w=exposure_ew(A);d={'date':'x','R':R,'p':p,'C':C}
        mp={('base','x'):np.ones(7),('cal','x'):np.r_[np.full(6,2.),1.]}
        z=self_risk({},d,w,w,'base','cal',mp)
        self.assertAlmostEqual(z['comparator_self_predicted_vol'],vol_gradient(C,w)[0]);self.assertAlmostEqual(z['reference_self_predicted_vol'],2*vol_gradient(C,w)[0])
        self.assertAlmostEqual(z['comparator_self_predicted_cvar'],cvar_gradient(R,p,w)[0])
    def test_support_violation_is_explicit(self):
        R=np.tile(np.array([-.8,.2,.1,.1,.1,.1,.001]),(2,1));R[1,0]=.2
        p=np.ones(2)/2;C=covar(R,p);w=exposure_ew(A)
        z=self_risk({},dict(date='x',R=R,p=p,C=C),w,w,'base','cal',{('cal','x'):np.r_[4.,np.ones(6)]})
        self.assertTrue(np.isnan(z['reference_self_predicted_cvar']));self.assertEqual(z['reference_self_risk_status'],'linear_scenario_support_violation')
        self.assertEqual(z['comparator_self_risk_status'],'missing_multiplier_table')

if __name__=='__main__':unittest.main()
