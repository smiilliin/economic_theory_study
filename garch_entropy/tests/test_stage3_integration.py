import tempfile,unittest,json
from pathlib import Path
import numpy as np,pandas as pd
from garch_entropy.stage3_analysis import parse_price,rate_at,dividend_inputs
from garch_entropy.stage3_daily import guard
from garch_entropy.stage3_prospective import completed_snapshots
class Stage3Integration(unittest.TestCase):
    def test_no_future_price(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x.csv"
            pd.DataFrame({"date":["2026-12-30","2026-12-31"],"close":[100.,999.],"adj_close":[100.,999.]}).to_csv(p,index=False)
            v=parse_price(p,"2026-12-30")
            self.assertEqual(len(v),1);self.assertEqual(v.close.iloc[-1],100)
    def test_rate_proxy(self):
        r,src=rate_at({"rates":{"by_tenor":{"1mo":.04,"3mo":.05}}},30/365)
        self.assertGreater(r,.03);self.assertLess(r,.05)
        r,src=rate_at({},30/365)
        self.assertIn("ASSUMED",src)
    def test_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.assertEqual(guard(root,pd.Timestamp("2026-12-31T14:46:00Z")),"capture")
            self.assertEqual(guard(root,pd.Timestamp("2027-01-01T14:46:00Z")),"market_holiday_or_weekend")
            self.assertEqual(guard(root,pd.Timestamp("2026-12-31T06:31:00Z")),"outside_collection_window")
    def test_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"snapshots"/"s";p.mkdir(parents=True)
            (p/"metadata.json").write_text(json.dumps({"observed_at_utc":"2026-12-31T14:46:00Z","completed_at_utc":"2026-12-31T14:47:00Z"}))
            self.assertEqual(guard(root,pd.Timestamp("2026-12-31T15:00:00Z")),"already_captured_session")
    def test_incomplete_snapshot_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"snapshots"/"s";p.mkdir(parents=True)
            (p/"metadata.json").write_text(json.dumps({"observed_at_utc":"2026-12-31T14:46:00Z"}))
            self.assertEqual(completed_snapshots(root),[])
if __name__=="__main__":unittest.main()

