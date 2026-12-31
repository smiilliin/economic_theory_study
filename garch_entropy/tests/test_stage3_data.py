from garch_entropy.stage3_data import (trading_days, choose_expiries, expiry_map, normalize_chain, expiry_quality,
 interpolate_rate, universe_rows, STOCKS, CHAIN_COLUMNS)
from datetime import datetime,date,timezone,timedelta
import pandas as pd
import unittest
class DataTests(unittest.TestCase):
    def test_calendar_and_horizons(self):
        start=date(2026,12,30)
        self.assertEqual(trading_days(start,"2027-01-07"),5)
        self.assertEqual(trading_days(date(2027,3,25),"2027-03-29"),1) # Good Friday closed
        e=["2027-01-07","2027-01-29","2027-04-02"]
        choices=choose_expiries(e,start)
        self.assertEqual([x["target_trading_days"] for x in choices],[5,21,63])
        self.assertEqual(choices[0]["calendar_days"],8)
        self.assertEqual(choices[0]["trading_days"],5)
        self.assertEqual(expiry_map(["2027-01-07"],start),{"5":"2027-01-07","21":"2027-01-07","63":"2027-01-07"})
        self.assertEqual(len(choose_expiries(["2027-01-07"],start)),1)
    def test_quality_no_quote_fabrication(self):
        stamp=datetime(2026,12,31,tzinfo=timezone.utc)
        expiry=dict(expiry="2027-01-29",calendar_days=30,trading_days=20,target_trading_days=21,rate=.04)
        base=dict(contractSymbol="a",lastTradeDate="2026-12-29T20:00Z",strike=100,lastPrice=2,
                  volume=10,openInterest=100,impliedVolatility=.2,contractSize="REGULAR",currency="USD")
        r=pd.DataFrame([dict(base,bid=0,ask=0),dict(base,bid=1,ask=2),dict(base,bid=1.9,ask=2.1)])
        ch=normalize_chain(r,"MSFT",expiry,"call",stamp,100,"2026-12-30T21:00:00+00:00",date(2026,12,30))
        self.assertEqual(ch.columns.tolist(),CHAIN_COLUMNS)
        self.assertEqual(ch.quality_valid.tolist(),[False,False,True])
        self.assertTrue(ch.quote_timestamp_utc.isna().all())
        self.assertTrue(ch.last_trade_timestamp_utc.notna().all())
        self.assertTrue(ch.iloc[0].last==2 and pd.isna(ch.iloc[0].mid))
        q=expiry_quality(ch,"MSFT",expiry)
        self.assertEqual(q["valid_count"],1)
        self.assertFalse(q["calibration_candidate"])
    def test_rates_do_not_look_ahead(self):
        r={"by_tenor":{"1mo":.05,"3mo":.06},"curves":{"2026-12-29":{"1mo":.04,"3mo":.045},"2026-12-30":{"1mo":.05,"3mo":.06}}}
        self.assertAlmostEqual(interpolate_rate(r,5,date(2026,12,29)),.04)
        self.assertAlmostEqual(interpolate_rate(r,200,date(2026,12,29)),.045)
        self.assertIsNone(interpolate_rate(r,30,date(2026,12,28)))
    def test_universe_not_selected_by_price_only(self):
        rows=universe_rows({"tickers":{"MSFT":{"price_observations":1500}}},[])
        self.assertFalse(next(r for r in rows if r["ticker"]=="MSFT")["selected"])
        quality=[dict(ticker="MSFT",target_trading_days=21,calibration_candidate=True,expiry="2027-01-29",valid_count=33,valid_ratio=.7)]
        rows=universe_rows({"tickers":{"MSFT":{"price_observations":1500}}},quality)
        self.assertTrue(next(r for r in rows if r["ticker"]=="MSFT")["selected"])
if __name__=="__main__":unittest.main()
