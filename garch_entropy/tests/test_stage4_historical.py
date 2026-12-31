import unittest
import numpy as np
import pandas as pd
from garch_entropy.stage4_historical import price_grid,choose_expiry,clean_chain
from garch_entropy.stage4_report import block_delta

class HistoricalTests(unittest.TestCase):
    def test_grid(self):
        logs=np.random.default_rng(5).normal(0,.07,10000)
        s,p,m=price_grid(logs,np.array([.8,1.2]),True)
        self.assertTrue(np.all(p>0));self.assertAlmostEqual(p.sum(),1.)
        self.assertIn(.8,s);self.assertIn(1.2,s)
        self.assertGreaterEqual(m,.998)
    def test_common_expiry(self):
        dates=pd.bdate_range('2026-01-05','2026-03-31')
        frames={'x':pd.DataFrame({'expiry':['2026-01-30','2026-02-03']}),'y':pd.DataFrame({'expiry':['2026-02-03','2026-02-05']})}
        self.assertEqual(choose_expiry(dates[0],frames,dates),'2026-02-03')
    def test_clean_nonstandard(self):
        c=pd.DataFrame({'optionSymbol':['MSFT260116C00400000','MSFT1260116C00400000','MSFT260116P00400000'],'asof_valid':[True,True,False],'quality_valid':[True,True,True],'strike':[400,400,400]})
        self.assertEqual(len(clean_chain(c,'MSFT')),1)
    def test_date_cluster_boot(self):
        s=pd.DataFrame([dict(date=str(i),ticker=t,model=m,crps=x) for i in range(5) for t in ['A','B'] for m,x in [('P',.2),('Q',.1)]])
        b=block_delta(s).iloc[0];self.assertEqual(b.n_pairs,10)
        self.assertAlmostEqual(b.delta_crps,-.1);self.assertAlmostEqual(b.low,-.1)
if __name__=='__main__':unittest.main()
