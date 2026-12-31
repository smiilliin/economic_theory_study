"""Optional official MarketData.app historical chain retrieval.
Requires user's authorized token in MARKETDATA_TOKEN. Never creates an account
or subscribes, never calls an order endpoint, never retries quota errors.
"""
import argparse,json,os,datetime
from pathlib import Path
import requests
import pandas as pd
def fetch(date,ticker,root,token):
    d=pd.Timestamp(date).date()
    if d>=datetime.datetime.now(datetime.UTC).date():raise ValueError("Specify a completed historical date")
    dest=Path(root)/str(d)/ticker
    if (dest/"response.json").exists():return "cached"
    url=f"https://api.marketdata.app/v1/options/chain/{ticker}/"
    response=requests.get(url,params={"date":str(d),"dte":"5-65"},headers={"Authorization":"Bearer "+token},timeout=45)
    if response.status_code not in (200,203):
        raise RuntimeError(f"{ticker} HTTP {response.status_code}; no further requests without inspecting access/quota")
    data=response.json()
    if data.get("s")!="ok":raise RuntimeError(f"{ticker} provider response not ok")
    # Full raw array response retained locally per provider personal-use limits.
    n=len(data.get("optionSymbol",[]))
    if not n:raise RuntimeError("Empty chain")
    f=pd.DataFrame({k:v for k,v in data.items() if isinstance(v,list) and len(v)==n})
    f["requested_date"]=str(d)
    f["updated_utc"]=pd.to_datetime(f.updated,unit="s",utc=True,errors="coerce")
    f["asof_session"]=f.updated_utc.dt.tz_convert("America/New_York").dt.date.astype(str)
    f["asof_valid"]=f.asof_session==str(d)
    f["expiry"]=pd.to_datetime(f.expiration,unit="s",utc=True,errors="coerce").dt.date.astype(str)
    f["ticker"]=ticker
    f["relative_spread"]=(f.ask-f.bid)/((f.bid+f.ask)/2).replace(0,float("nan"))
    f["quality_valid"]=f.asof_valid&(f.bid>0)&(f.ask>=f.bid)&(f.relative_spread<=.3)
    dest.mkdir(parents=True,exist_ok=True)
    # no access token written; provenance records actual retrieval separately.
    info=dict(source="MarketData.app",date=str(d),ticker=ticker,retrieved_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),http_status=response.status_code,contracts=n,valid_asof=int(f.asof_valid.sum()),
              credit_headroom=response.headers.get("X-Api-Ratelimit-Remaining"),note="Private historical data; vendor conditions apply. Separate archival data from live snapshot predictions.")
    (dest/"response.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    (dest/"metadata.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    f.to_csv(dest/"chain_normalized.csv",index=False)
    return f"{n} actual contracts ({int(f.asof_valid.sum())} same historical session)"
def main():
    a=argparse.ArgumentParser();a.add_argument("--date",required=True);a.add_argument("--symbols",nargs="+",default=["MSFT","JPM","XOM","KO","JNJ","CAT","SPY","QQQ"])
    a.add_argument("--output",type=Path,default=Path("research_results_stage3/historical_marketdata"))
    args=a.parse_args();token=os.environ.get("MARKETDATA_TOKEN")
    if not token:raise SystemExit("No authorized MARKETDATA_TOKEN; no historical requests or subscription made.")
    if len(args.symbols)>8:raise SystemExit("Maximum eight planned symbol requests per run; check account credits first.")
    for t in args.symbols:
        if not t.isalpha() or len(t)>8:raise SystemExit("Invalid equity symbol")
        print(t,fetch(args.date,t,args.output,token),flush=True)
if __name__=="__main__":main()

