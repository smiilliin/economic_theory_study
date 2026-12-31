"""Exp21–22: real current options and historical daily prices, no synthetic chain."""
from __future__ import annotations
import argparse, json, math, time, xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, nearest_workday, sunday_to_monday,
 USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay, USLaborDay, USThanksgivingDay)
from pandas.tseries.offsets import CustomBusinessDay
import requests
import yfinance as yf

STOCKS=("MSFT","JPM","XOM","KO","JNJ","CAT")
BENCHMARKS=("SPY","QQQ")
INDUSTRIES=dict(MSFT="Software",JPM="Financials",XOM="Energy",KO="Consumer staples",JNJ="Healthcare",CAT="Industrials")
CASH="SGOV"
TICKERS=STOCKS+BENCHMARKS+(CASH,)
TARGETS=(5,21,63)
SOURCE="Yahoo Finance via yfinance"
TREASURY_SOURCE="U.S. Treasury Daily Treasury Par Yield Curve Rates"
TREASURY_URL="https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
ROOT=Path(__file__).resolve().parents[2]/"research_results_stage3"
NY=ZoneInfo("America/New_York")
UTC=timezone.utc
SPREAD_LIMIT=.50
MIN_VALID=10
MIN_OTM=3
CHAIN_COLUMNS=["ticker","source","observed_at_utc","expiry","calendar_days","trading_days","target_trading_days",
 "contract_symbol","strike","option_type","bid","ask","last","volume","open_interest","implied_volatility",
 "last_trade_timestamp_utc","quote_timestamp_utc","spot","spot_timestamp_utc","relative_spread","mid",
 "moneyness","rate","quality_valid","quality_flags"]
PRICE_COLUMNS=["date","open","high","low","close","adj_close","dividends","stock_splits","volume"]
QUALITY_COLUMNS=["ticker","expiry","target_trading_days","calendar_days","trading_days","raw_count",
 "valid_count","valid_ratio","positive_bid_ask_count","positive_bid_ask_ratio","median_relative_spread",
 "total_volume","total_open_interest","otm_put_count","otm_call_count","otm_put_min_moneyness","otm_call_max_moneyness",
 "unique_strikes","quote_timestamp_available","recent_trade_ratio","calibration_candidate","quality_reason"]

class NYSECalendar(AbstractHolidayCalendar):
    rules=[Holiday("New Year",month=1,day=1,observance=sunday_to_monday),USMartinLutherKingJr,
      USPresidentsDay, GoodFriday, USMemorialDay,
      Holiday("Juneteenth",month=6,day=19,observance=nearest_workday,start_date="2022-01-01"),
      Holiday("Independence Day",month=7,day=4,observance=nearest_workday), USLaborDay,
      USThanksgivingDay,Holiday("Christmas",month=12,day=25,observance=nearest_workday)]
BDAY=CustomBusinessDay(calendar=NYSECalendar())

def utc_now(): return datetime.now(UTC)
def iso(value): return value.astimezone(UTC).isoformat(timespec="seconds")
def number(value):
    try:
        x=float(value);return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None
def ts_epoch(value):
    try:return iso(datetime.fromtimestamp(float(value),UTC))
    except (TypeError,ValueError,OverflowError,OSError):return None
def ny_date(s):return datetime.fromisoformat(s).astimezone(NY).date()
def trading_days(asof,expiry):
    a,b=pd.Timestamp(asof),pd.Timestamp(expiry)
    return len(pd.date_range(a+pd.Timedelta(days=1),b,freq=BDAY)) if b>a else 0
def expiry_map(expiries,spot_date):
    c=[(pd.Timestamp(x).date(),trading_days(spot_date,x)) for x in expiries if pd.Timestamp(x).date()>spot_date]
    return {str(h):min(c,key=lambda x:(abs(x[1]-h),x[0]))[0].isoformat() for h in TARGETS} if c else {}
def choose_expiries(expiries,spot_date):
    result=[]
    for h,e in expiry_map(expiries,spot_date).items():
        if any(r["expiry"]==e for r in result):continue
        result.append(dict(expiry=e,target_trading_days=int(h),trading_days=trading_days(spot_date,e),
          calendar_days=(date.fromisoformat(e)-spot_date).days))
    return result

def fetch_rates(observed,directory):
    day=observed.astimezone(NY).date();ns={"m":"http://schemas.microsoft.com/ado/2007/08/dataservices/metadata"}
    raw=[]
    for year in ((day.year,day.year-1) if day.month==1 else (day.year,)):
        r=requests.get(TREASURY_URL,params={"data":"daily_treasury_yield_curve","field_tdr_date_value":str(year)},timeout=20)
        r.raise_for_status();(directory/f"treasury_{year}.xml").write_bytes(r.content)
        for row in ET.fromstring(r.content).findall(".//m:properties",ns):
            data={n.tag.split("}")[-1]:n.text for n in row};dt=data.get("NEW_DATE")
            if dt and date.fromisoformat(dt[:10])<=day:raw.append(data)
    if not raw:raise RuntimeError("Treasury curve unavailable")
    pd.DataFrame(raw).to_csv(directory/"treasury_curve_raw.csv",index=False)
    names={"1mo":"BC_1MONTH","1.5mo":"BC_1_5MONTH","2mo":"BC_2MONTH","3mo":"BC_3MONTH","4mo":"BC_4MONTH",
      "6mo":"BC_6MONTH","1y":"BC_1YEAR","2y":"BC_2YEAR"}
    curves={}
    for row in raw:
        v={k:number(row.get(c)) for k,c in names.items()}
        curves[row["NEW_DATE"][:10]]={k:x/100 for k,x in v.items() if x is not None}
    last=max(curves)
    return dict(source=TREASURY_SOURCE,source_url=TREASURY_URL,observed_date=last,collected_at_utc=iso(utc_now()),
      by_tenor=curves[last],curves=curves,basis="decimal annual Treasury constant maturity par yield (not zero rate)",
      exact_rate_timestamp_available=False)
def interpolate_rate(rates,days,spot_date=None):
    tenor={"1mo":30.4375,"1.5mo":45.65625,"2mo":60.875,"3mo":91.3125,"4mo":121.75,"6mo":182.625,"1y":365.25,"2y":730.5}
    curves=rates.get("curves",{});v=rates.get("by_tenor",{})
    if spot_date is not None and curves:
        allowed=[d for d in curves if d<=str(spot_date)]
        v=curves[max(allowed)] if allowed else {}
    pts=sorted((tenor[k],x) for k,x in v.items() if k in tenor and x is not None)
    return float(np.interp(days,[p[0] for p in pts],[p[1] for p in pts])) if pts else None
def fetch_prices(t,observed,directory):
    local=observed.astimezone(NY);day=local.date()
    end=day+timedelta(days=1) if local.hour>=17 else day
    start=end-timedelta(days=6*365+35)
    h=t.history(start=start.isoformat(),end=end.isoformat(),auto_adjust=False,actions=True,timeout=20)
    if h.empty:raise RuntimeError("empty price history")
    h.reset_index().to_csv(directory/"prices"/f"{t.ticker}_raw.csv",index=False)
    names={"Open":"open","High":"high","Low":"low","Close":"close","Adj Close":"adj_close","Dividends":"dividends",
      "Stock Splits":"stock_splits","Volume":"volume","Capital Gains":"capital_gains"}
    p=h.rename(columns=names).copy();p["date"]=[x.date().isoformat() for x in p.index]
    for k in PRICE_COLUMNS:
        if k not in p:p[k]=np.nan
    p=p[PRICE_COLUMNS+(["capital_gains"] if "capital_gains" in p else [])].reset_index(drop=True)
    p=p.sort_values("date").drop_duplicates("date",keep="last");p=p[p["date"]<end.isoformat()]
    p.to_csv(directory/"prices"/f"{t.ticker}.csv",index=False)
    return p
def price_metadata(p,observed):
    if p.empty:return {}
    last=p.iloc[-1]
    div=[{"date":x.date,"amount":float(x.dividends)} for x in p.itertuples() if pd.notna(x.dividends) and x.dividends>0]
    splits=[{"date":x.date,"ratio":float(x.stock_splits)} for x in p.itertuples() if pd.notna(x.stock_splits) and x.stock_splits>0]
    trailing=sum(x["amount"] for x in div if date.fromisoformat(x["date"])>=date.fromisoformat(last.date)-timedelta(days=365))
    return dict(price_status="ok",price_observations=len(p),price_start=p.iloc[0].date,price_end=last.date,
      price_source=SOURCE,last_close=number(last.close),dividends=div,stock_splits=splits,
      trailing_dividends_365d=trailing,trailing_dividend_yield=trailing/last.close if last.close>0 else None,
      price_collected_at_utc=iso(observed))
def quality_flags(row,spot,asof):
    flags=[];bid=number(row.get("bid"));ask=number(row.get("ask"));strike=number(row.get("strike"))
    if strike is None or strike<=0:flags.append("INVALID_STRIKE")
    positive=bid is not None and ask is not None and bid>0 and ask>=bid
    if not positive:flags.append("INVALID_BID_ASK")
    mid=(bid+ask)/2 if positive else None;spread=(ask-bid)/mid if mid else None
    if spread is not None and spread>SPREAD_LIMIT:flags.append("WIDE_SPREAD")
    if row.get("contractSize")!="REGULAR":flags.append("NONREGULAR_CONTRACT")
    if row.get("currency")!="USD":flags.append("NON_USD")
    if spot is None or spot<=0:flags.append("MISSING_SPOT")
    flags.append("QUOTE_TIMESTAMP_UNAVAILABLE")
    trade=pd.to_datetime(row.get("lastTradeDate"),utc=True,errors="coerce")
    if pd.isna(trade):flags.append("LAST_TRADE_UNAVAILABLE")
    elif trade.date()<asof-timedelta(days=7):flags.append("LAST_TRADE_OLDER_THAN_7D")
    if number(row.get("openInterest")) is None:flags.append("OI_UNAVAILABLE")
    fatal={"INVALID_STRIKE","INVALID_BID_ASK","WIDE_SPREAD","NONREGULAR_CONTRACT","NON_USD","MISSING_SPOT"}
    return flags,not bool(fatal.intersection(flags)),mid,spread
def normalize_chain(raw,ticker,expiry,side,stamp,spot,spot_stamp,asof):
    rows=[]
    for r in raw.to_dict("records"):
        flags,valid,mid,spread=quality_flags(r,spot,asof);trade=pd.to_datetime(r.get("lastTradeDate"),utc=True,errors="coerce")
        k=number(r.get("strike"))
        rows.append(dict(ticker=ticker,source=SOURCE,observed_at_utc=iso(stamp),expiry=expiry["expiry"],
          calendar_days=expiry["calendar_days"],trading_days=expiry["trading_days"],target_trading_days=expiry["target_trading_days"],
          contract_symbol=r.get("contractSymbol"),strike=k,option_type=side,bid=number(r.get("bid")),ask=number(r.get("ask")),
          last=number(r.get("lastPrice")),volume=number(r.get("volume")),open_interest=number(r.get("openInterest")),
          implied_volatility=number(r.get("impliedVolatility")),last_trade_timestamp_utc=None if pd.isna(trade) else trade.isoformat(),
          quote_timestamp_utc=None,spot=spot,spot_timestamp_utc=spot_stamp,mid=mid,relative_spread=spread,
          moneyness=k/spot if k and spot and spot>0 else None,rate=expiry.get("rate"),
          quality_valid=valid,quality_flags=";".join(flags)))
    return pd.DataFrame(rows,columns=CHAIN_COLUMNS)
def expiry_quality(chain,symbol,expiry):
    n=len(chain);good=chain[chain["quality_valid"].astype(bool)]
    positive=chain["bid"].gt(0)&chain["ask"].ge(chain["bid"])
    put=good[(good["option_type"]=="put")&good["moneyness"].le(1)]
    call=good[(good["option_type"]=="call")&good["moneyness"].ge(1)]
    valid=len(good);np_=put["strike"].nunique();nc=call["strike"].nunique();m=int(positive.sum())
    recent=~chain["quality_flags"].str.contains("LAST_TRADE_OLDER_THAN_7D|LAST_TRADE_UNAVAILABLE",regex=True)
    candidate=bool(valid>=MIN_VALID and np_>=MIN_OTM and nc>=MIN_OTM)
    return dict(ticker=symbol,expiry=expiry["expiry"],target_trading_days=expiry["target_trading_days"],
      calendar_days=expiry["calendar_days"],trading_days=expiry["trading_days"],raw_count=n,valid_count=valid,
      valid_ratio=valid/n if n else 0,positive_bid_ask_count=m,positive_bid_ask_ratio=m/n if n else 0,
      median_relative_spread=float(chain["relative_spread"].median()) if m else None,
      total_volume=float(chain["volume"].sum(min_count=1)) if n else None,total_open_interest=float(chain["open_interest"].sum(min_count=1)) if n else None,
      otm_put_count=np_,otm_call_count=nc,otm_put_min_moneyness=float(put["moneyness"].min()) if np_ else None,
      otm_call_max_moneyness=float(call["moneyness"].max()) if nc else None,unique_strikes=good["strike"].nunique(),
      quote_timestamp_available=False,recent_trade_ratio=float(recent.mean()) if n else 0,calibration_candidate=candidate,
      quality_reason="eligible_with_unverified_quote_times" if candidate else "insufficient_valid_quotes_or_otm_coverage")
def collect_chains(t,observed,rates,directory):
    available=list(t.options)
    if not available:raise RuntimeError("no current expiries")
    first=t.option_chain(available[0]);u=first.underlying or {};spot=number(u.get("regularMarketPrice"));spot_stamp=ts_epoch(u.get("regularMarketTime"))
    if not spot or not spot_stamp:raise RuntimeError("underlying spot or provider timestamp unavailable")
    asof=ny_date(spot_stamp);unexpired=[x for x in available if date.fromisoformat(x)>=observed.astimezone(NY).date()]
    chosen=choose_expiries(unexpired,asof)
    if not chosen:raise RuntimeError("no unexpired target expiries")
    meta=dict(spot=spot,spot_timestamp_utc=spot_stamp,spot_source=SOURCE,quote_timestamp_available=False,
      option_quote_time_note="Provider lastTradeDate is NOT bid/ask quote timestamp; retrieval time is not quote time.",
      market_state=u.get("marketState"),spot_exchange=u.get("exchange"),exchange_data_delayed_by_minutes=u.get("exchangeDataDelayedBy"),
      spot_currency=u.get("currency"),spot_date=asof.isoformat(),available_expiries=available,
      trailing_annual_dividend_rate=number(u.get("trailingAnnualDividendRate")),dividend_yield=number(u.get("trailingAnnualDividendYield")),
      dividend_rate_provider=number(u.get("dividendRate")),dividend_yield_provider_raw=number(u.get("dividendYield")),
      dividend_date_provider=ts_epoch(u.get("dividendDate")),
      dividend_source="Yahoo trailingAnnualDividendYield (decimal); dividendDate is not verified scheduled ex-date",
      scheduled_dividends_verified=False,scheduled_dividends=[],expiries=chosen,target_expiries=expiry_map(unexpired,asof))
    results=[];qualities=[];failures=[];raw_frames=[]
    for exp in chosen:
        try:
            chain=first if exp["expiry"]==available[0] else t.option_chain(exp["expiry"]);stamp=utc_now()
            cu=chain.underlying or {};s=number(cu.get("regularMarketPrice")) or spot;st=ts_epoch(cu.get("regularMarketTime")) or spot_stamp
            asof_chain=ny_date(st);row_exp=dict(exp,calendar_days=(date.fromisoformat(exp["expiry"])-asof_chain).days,
              trading_days=trading_days(asof_chain,exp["expiry"]))
            row_exp["rate"]=interpolate_rate(rates,row_exp["calendar_days"],asof_chain)
            if row_exp["calendar_days"]<=0:raise RuntimeError("expiry is not after provider spot date")
            frames=[]
            for side,data in (("call",chain.calls),("put",chain.puts)):
                if data is None or data.empty:continue
                raw=data.copy()
                for j,(key,val) in enumerate(dict(ticker=t.ticker,expiry=exp["expiry"],option_type=side,observed_at_utc=iso(stamp),
                   source=SOURCE,spot=s,spot_timestamp_utc=st).items()):raw.insert(j,key,val)
                raw_frames.append(raw);frames.append(normalize_chain(data,t.ticker,row_exp,side,stamp,s,st,asof_chain))
            norm=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=CHAIN_COLUMNS)
            results.append(norm);q=expiry_quality(norm,t.ticker,row_exp);qualities.append(q)
            exp.update(row_exp,observed_at_utc=iso(stamp),spot=s,spot_timestamp_utc=st,raw_count=q["raw_count"],
                       valid_count=q["valid_count"],calibration_candidate=q["calibration_candidate"])
            print(t.ticker,exp["expiry"],"raw",q["raw_count"],"valid",q["valid_count"],flush=True)
        except Exception as e:
            failures.append(dict(expiry=exp["expiry"],error=f"{type(e).__name__}: {e}"));exp["error"]=failures[-1]["error"]
        time.sleep(.25)
    raw=pd.concat(raw_frames,ignore_index=True) if raw_frames else pd.DataFrame()
    raw.to_csv(directory/f"{t.ticker}_provider_raw.csv",index=False)
    norm=pd.concat(results,ignore_index=True) if results else pd.DataFrame(columns=CHAIN_COLUMNS)
    norm.to_csv(directory/f"{t.ticker}_chain.csv",index=False)
    norm[norm["quality_valid"].astype(bool)].to_csv(directory/f"{t.ticker}_chain_filtered.csv",index=False)
    meta.update(chain_status="ok" if not failures and len(norm) else ("partial" if len(norm) else "unavailable"),
      chain_failures=failures,raw_count=len(norm),valid_count=int(norm["quality_valid"].astype(bool).sum()))
    return meta,qualities
def price_correlations(directory):
    series={}
    for symbol in STOCKS:
        p=directory/"prices"/f"{symbol}.csv"
        if not p.is_file():continue
        d=pd.read_csv(p)
        if d.empty or "adj_close" not in d:continue
        series[symbol]=d.set_index("date")["adj_close"].dropna().sort_index()
    aligned=pd.DataFrame(series).dropna().tail(757)
    returns=aligned.pct_change().dropna()
    corr=returns.corr() if len(returns)>=2 else pd.DataFrame()
    corr.to_csv(directory/"price_return_correlation.csv",index=True)
    return corr,len(returns)

def universe_rows(meta,quality,corr=None,correlation_n=0):
    out=[]
    for symbol in STOCKS:
        p=meta.get("tickers",{}).get(symbol,{}).get("price_observations",0);q=[r for r in quality if r["ticker"]==symbol]
        main=next((r for r in q if r["target_trading_days"]==21),None)
        eligible=bool(main and main["calibration_candidate"] and p>=757)
        out.append(dict(ticker=symbol,asset_role="risk",industry=INDUSTRIES[symbol],selected=eligible,
          correlation_lookback_observations=correlation_n,max_pairwise_abs_correlation=float(corr[symbol].drop(symbol).abs().max()) if corr is not None and symbol in corr.columns and len(corr)>1 else None,
          reason="21d minimum quote/OTM and history checks; quote times unavailable" if eligible else "insufficient representative 21d quote coverage or history",
          price_observations=p,main_expiry=main["expiry"] if main else None,representative_valid_quotes=main["valid_count"] if main else 0,
          representative_valid_ratio=main["valid_ratio"] if main else 0,total_expiries=len(q),historical_option_available=False))
    for symbol in BENCHMARKS+(CASH,):
        p=meta.get("tickers",{}).get(symbol,{}).get("price_observations",0)
        out.append(dict(ticker=symbol,asset_role="cash" if symbol==CASH else "benchmark",selected=bool(p),
          reason="price only; no option signal" if symbol==CASH else "benchmark not equity selection",price_observations=p,historical_option_available=False))
    return out
def collect_snapshot(root=ROOT,symbols=TICKERS,now=None):
    observed=now or utc_now();sid=observed.strftime("%Y%m%dT%H%M%SZ");directory=Path(root)/"snapshots"/sid
    directory.mkdir(parents=True,exist_ok=False);(directory/"prices").mkdir()
    meta=dict(snapshot_id=sid,observed_at_utc=iso(observed),source=SOURCE,historical_option_data=False,
      data_scope="current options snapshot; historical daily underlying prices only",
      calendar_note="Scheduled NYSE trading days after provider spot date through expiry; no unscheduled closures",
      quote_timing="Bid/ask timestamps unavailable; no claim synchronized historical as-of quotes.",
      quality_rules=dict(max_relative_spread=SPREAD_LIMIT,min_valid_quotes=MIN_VALID,min_otm_each_side=MIN_OTM,
        positive_bid_required=True,regular_contract=True,currency="USD"),tickers={})
    try:meta["rates"]=fetch_rates(observed,directory)
    except Exception as e:meta["rates"]=dict(source=TREASURY_SOURCE,status="unavailable",error=f"{type(e).__name__}: {e}",by_tenor={})
    qualities=[]
    def write_meta():
        tmp=directory/"metadata.json.tmp";tmp.write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8");tmp.replace(directory/"metadata.json")
    for symbol in symbols:
        t=yf.Ticker(symbol);item={"price_status":"unavailable","chain_status":"not_requested" if symbol==CASH else "unavailable"};meta["tickers"][symbol]=item
        try:
            p=fetch_prices(t,observed,directory);item.update(price_metadata(p,utc_now()));print(symbol,"prices",len(p),flush=True)
        except Exception as e:
            item["price_error"]=f"{type(e).__name__}: {e}";pd.DataFrame(columns=PRICE_COLUMNS).to_csv(directory/"prices"/f"{symbol}.csv",index=False)
            print(symbol,"price unavailable",item["price_error"],flush=True)
        if symbol!=CASH:
            try:
                opt,q=collect_chains(t,observed,meta["rates"],directory);item.update(opt);qualities.extend(q)
            except Exception as e:
                item["chain_error"]=f"{type(e).__name__}: {e}"
                for suffix in ("chain","chain_filtered"):pd.DataFrame(columns=CHAIN_COLUMNS).to_csv(directory/f"{symbol}_{suffix}.csv",index=False)
                print(symbol,"option unavailable",item["chain_error"],flush=True)
        write_meta();time.sleep(.3)
    pd.DataFrame(qualities,columns=QUALITY_COLUMNS).to_csv(directory/"option_chain_quality.csv",index=False)
    corr,n=price_correlations(directory)
    pd.DataFrame(universe_rows(meta,qualities,corr,n)).to_csv(directory/"universe_selection.csv",index=False)
    meta["completed_at_utc"]=iso(utc_now());meta["counts"]={k:sum(int(x.get(k,0)) for x in meta["tickers"].values()) for k in ("raw_count","valid_count")}
    write_meta();print("snapshot",directory,"counts",meta["counts"],flush=True);return directory
def collect_european_snapshot(root=ROOT,now=None):
    observed=now or utc_now();sid=observed.strftime("%Y%m%dT%H%M%SZ");directory=Path(root)/"european_validation"/sid
    directory.mkdir(parents=True,exist_ok=False);(directory/"prices").mkdir()
    meta=dict(snapshot_id=sid,observed_at_utc=iso(observed),source=SOURCE,historical_option_data=False,
        purpose="European-style SPX validation only; excluded from asset universe and equity signal evaluation",
        exercise_style="European",contract_specification="https://www.cboe.com/tradable-products/sp-500/spx-options/spx-specifications/",
        settlement_note="SPX traditional is AM-settled; SPXW PM-settled. Never pool different settlements into one calibration. Quote time unavailable.",
        tickers={})
    try:meta["rates"]=fetch_rates(observed,directory)
    except Exception as e:meta["rates"]=dict(by_tenor={},status="unavailable",error=f"{type(e).__name__}: {e}")
    t=yf.Ticker("^SPX");item={"price_status":"unavailable","chain_status":"unavailable"};meta["tickers"]["^SPX"]=item
    try:item.update(price_metadata(fetch_prices(t,observed,directory),utc_now()))
    except Exception as e:item["price_error"]=f"{type(e).__name__}: {e}"
    try:
        opt,_=collect_chains(t,observed,meta["rates"],directory);item.update(opt)
        chain=pd.read_csv(directory/"^SPX_chain.csv")
        chain["exercise_style"]="European"
        chain["settlement"]=np.where(chain.contract_symbol.str.startswith("SPXW"),"PM",
          np.where(chain.contract_symbol.str.match(r"^SPX[0-9]"),"AM","unknown"))
        chain.to_csv(directory/"^SPX_chain.csv",index=False)
        chain[chain.quality_valid.astype(bool)&chain.settlement.ne("unknown")].to_csv(directory/"^SPX_chain_filtered.csv",index=False)
        q=[]
        for (exp,settle),group in chain.groupby(["expiry","settlement"]):
            row=group.iloc[0]
            rec=expiry_quality(group,"^SPX",row);rec["settlement"]=settle
            if settle=="unknown":rec["calibration_candidate"]=False
            q.append(rec)
        pd.DataFrame(q).to_csv(directory/"option_chain_quality.csv",index=False)
    except Exception as e:item["chain_error"]=f"{type(e).__name__}: {e}"
    meta["completed_at_utc"]=iso(utc_now())
    (directory/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
    print("European validation snapshot",directory,flush=True);return directory

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--symbols",nargs="+",choices=TICKERS,default=list(TICKERS));p.add_argument("--european",action="store_true");a=p.parse_args()
    if a.european:collect_european_snapshot(a.root)
    else:collect_snapshot(a.root,tuple(dict.fromkeys(a.symbols)))
if __name__=="__main__":main()
