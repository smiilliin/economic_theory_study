import unittest
import numpy as np
import pandas as pd
from garch_entropy.stage8_matching import exposure_center,bootstrap
from garch_entropy.stage5_matching import exposure_ew,covar,validate_weight
from garch_entropy.stage5_risk import allocate

class Stage8MatchingTests(unittest.TestCase):
    def test_native_exposure_minvar_reoptimizes(self):
        rng=np.random.default_rng(103);R=rng.normal(0,.05,(400,7));R[:,0]*=.15;R[:,-1]=.001;p=np.full(400,1/400.)
        old,_=allocate(R,p,'minvar',exposure=6/7);ref,_=allocate(R,p,'minvar',exposure=.52)
        w=exposure_center({'R':R,'p':p},'B1',old,ref)
        self.assertTrue(validate_weight(w,.52));np.testing.assert_allclose(w,ref,atol=1e-9)
    def test_log_pair_bootstrap_exact_only(self):
        rows=[]
        for j in range(11):
            rows.extend([dict(model='M1',baseline='B1',comparator=lab,fee=.001,date=f'{j:02}',reference_period_log_return=.01,comparator_period_log_return=.03,matched=(lab!='bad' or j>0)) for lab in ['good','bad','JointVolCVaRUpperBudget']])
        b=bootstrap(pd.DataFrame(rows),3,nboot=100)
        good=b[b.comparator=='good'].iloc[0];self.assertAlmostEqual(good.paired_mean,.02);self.assertAlmostEqual(good.ci_lo,.02)
        self.assertTrue(b[b.comparator!='good'].paired_mean.isna().all())
if __name__=='__main__':unittest.main()
