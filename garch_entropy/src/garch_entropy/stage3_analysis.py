"""Stage 3 as-of analysis. No trading, no look-ahead, no synthetic market inputs.
The current chain is evidence at collection time, not a historical chain.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,math,traceback,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RISKY=["MSFT","JPM","XOM","KO","JNJ","CAT"]
COMPARE=["SPY","QQQ"]
CASH="SGOV"
THETA=.20
DEFAULT_CUTOFF=.001

def latest_snapshot(root):
    paths=[p.parent for p in (root/"snapshots").glob("*/metadata.json")]
    if not paths:raise FileNotFoundError("No actual data snapshot")
    paths=[p for p in paths if json.loads((p/"metadata.json").read_text(encoding="utf8")).get("completed_at_utc")]
    if not paths:raise RuntimeError("No completed snapshot")
    return max(paths,key=lambda p:p.name)

def parse_price(path,limit=None):
    df=pd.read_csv(path)
    df.columns=[str(c).strip().lower().replace(" ","_") for c in df.columns]
    df["date"]=pd.to_datetime(df["date"],utc=True).dt.tz_convert(None).dt.normalize()
    df=df.sort_values("date").drop_duplicates("date")
    if limit is not None:df=df[df.date<=pd.Timestamp(limit).tz_localize(None)]
    if "adj_close" not in df:raise ValueError("Adjusted close required for P")
    df["adj_close"]=pd.to_numeric(df.adj_close,errors="coerce")
    return df[df.adj_close>0].set_index("date")

def timestamp(v):
    return pd.to_datetime(v,utc=True,errors="coerce")

def market_asof(md,meta,prices):
    obs=timestamp(md["observed_at_utc"])
    ts=timestamp(meta.get("spot_timestamp_utc"))
    if pd.isna(ts):return prices.index[-1],obs,"daily_close_only"
    dt=ts.tz_convert("America/New_York").tz_localize(None).normalize()
    # The underlying may have an intraday spot; only prior complete price bars
    # may be used for P. Collector excludes incomplete daily bars.
    if ts>obs:raise ValueError("Spot observed after collector timestamp")
    return dt,obs,"provider_spot_timestamp"

def rate_at(md,T):
    data=md.get("rates",{})
    v=data.get("by_tenor",{})
    pairs=[]
    for k,x in v.items():
        try:
            txt=str(k).strip().lower().replace(" ","")
            if isinstance(x,dict): x=x.get("rate",x.get("yield",x.get("value")))
            if txt.endswith("mo"):days=float(txt[:-2])*365/12
            elif txt.endswith("m"):days=float(txt[:-1])*365/12
            elif txt.endswith("yr"):days=float(txt[:-2])*365
            elif txt.endswith("y"):days=float(txt[:-1])*365
            elif txt.endswith("d"):days=float(txt[:-1])
            elif txt.endswith("w"):days=float(txt[:-1])*7
            else:days=float(txt)
            x=float(x)
            if "percent" in str(data.get("units","")).lower() or x>1:x/=100.
            if np.isfinite(x) and -.2<x<.5:pairs.append((days,x))
        except (TypeError,ValueError):continue
    if pairs:
        pairs=sorted(pairs)
        y=float(np.interp(T*365,[j[0] for j in pairs],[j[1] for j in pairs]))
        return float(np.log1p(y)),"Treasury par-yield interpolated, cc approximation"
    return .04,"ASSUMED 4% cc sensitivity; no observed curve"

def dividend_inputs(meta,prices,asof,expiry,spot,T):
    # Only identified announced/scheduled future cash dividends; trailing
    # cash-yield approximation otherwise. Never insert realized future payouts.
    sched=[]
    for x in meta.get("scheduled_dividends",[]):
        try:
            dt=pd.Timestamp(x["date"]).tz_localize(None)
            if asof<dt<=expiry and x.get("status")=="announced":
                sched.append(((dt-asof).days/365,float(x["amount"])))
        except Exception:continue
    if sched:
        amount=sum(d for _,d in sched)
        return sched,0.,max(0.,-np.log(max(1e-8,1-amount/spot))),"announced future dividends"
    if "dividends" in prices:
        trailing=pd.to_numeric(prices.loc[prices.index>asof-pd.Timedelta(days=365),"dividends"],errors="coerce").fillna(0).sum()/spot
    else:trailing=0.
    try:dy=float(meta.get("dividend_yield",trailing))
    except (ValueError,TypeError):dy=trailing
    if not np.isfinite(dy) or dy<0 or dy>.2:dy=trailing
    # Trailing actual dividends are usually more interpretable than a vendor
    # forward-yield field with uncertain units.
    if trailing>0:dy=float(trailing)
    return [],dy,dy*T,"trailing dividend yield proxy (not announced schedule)"

def status_row(ticker,expiry,error):
    return dict(ticker=ticker,expiry=str(expiry),status="unavailable",error=str(error))

def safe_write(df,path):
    path.parent.mkdir(parents=True,exist_ok=True);df.to_csv(path,index=False)

def analyze(snapshot,root,quick=False):
    from .stage3_physical import physical_forecasts,joint_marginal_scenarios
    from .stage3_q import estimate_q
    from .stage3_fusion import fusion_grid,distribution_summary,geometric_fusion,arithmetic_fusion,macroscopic_fusion,dynamic_theta
    from .stage2_divergence import information
    from .pq_engine import discretize,project
    md=json.loads((snapshot/"metadata.json").read_text(encoding="utf8"))
    results=snapshot/"analysis";results.mkdir(exist_ok=True)
    if (results/"forecast_ledger.csv").exists():raise RuntimeError("Immutable prospective forecast already exists for snapshot; use a fresh actual snapshot")
    allp=[];allq=[];allk=[];allf=[];alld=[];allfit=[];statuses=[];ledger=[];sens=[]
    lookup={};close_hist={};margins={}
    quality_path=snapshot/"option_chain_quality.csv"
    quality=pd.read_csv(quality_path) if quality_path.exists() else pd.DataFrame()
    earlier=[]
    for f in (root/"snapshots").glob("*/analysis/divergence_timeseries.csv"):
        if f.parent.parent==snapshot:continue
        try:
            d=pd.read_csv(f)
            if "kl" in d:earlier.extend(d.to_dict("records"))
        except Exception:continue
    for ticker in RISKY+COMPARE:
        meta=md.get("tickers",{}).get(ticker,{})
        try:
            prices=parse_price(snapshot/"prices"/f"{ticker}.csv")
            asof,obs,spot_source=market_asof(md,meta,prices)
            prices=prices[prices.index<=asof]
            spot=float(meta.get("spot") or prices.close.iloc[-1])
            if spot<=0:raise ValueError("nonpositive spot")
            logs=np.diff(np.log(prices.adj_close.to_numpy()))
            if len(logs)<504:raise ValueError("insufficient daily history")
            close_hist[ticker]=np.log(prices.adj_close).diff().dropna()
            chain_path=snapshot/f"{ticker}_chain.csv"
            chain=pd.read_csv(chain_path) if chain_path.exists() else pd.DataFrame()
            if chain.empty:
                statuses.append(status_row(ticker,"","no usable actual option chain; P-only fallback available"))
                continue
        except Exception as exc:
            statuses.append(status_row(ticker,"",exc));continue
        for i,(expiry,ch) in enumerate(chain.groupby("expiry")):
            dt=pd.Timestamp(expiry).tz_localize(None)
            end=(dt+pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
            t0=timestamp(meta.get("spot_timestamp_utc"))
            if pd.isna(t0):t0=(asof+pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
            T=max((end-t0).total_seconds()/86400/365,1/365)
            if dt<=asof:continue
            D=int(ch.trading_days.iloc[0]) if "trading_days" in ch else len(pd.bdate_range(asof+pd.Timedelta(days=1),dt))
            D=max(D,1)
            targets=ch["target_trading_days"].iloc[0] if "target_trading_days" in ch else D
            rate,rsource=rate_at(md,T)
            if "rate" in ch and pd.notna(ch.rate.iloc[0]):rate=float(np.log1p(ch.rate.iloc[0]));rsource="Treasury latest per spot date; par yield cc proxy"
            divs,dy,adjust,divsource=dividend_inputs(meta,prices,asof,dt,spot,T)
            tag=dict(snapshot_id=snapshot.name,ticker=ticker,expiry=str(dt.date()),asof_date=str(asof.date()),
                observed_at_utc=md["observed_at_utc"],spot=spot,spot_timestamp_utc=str(meta.get("spot_timestamp_utc")),
                horizon_trading_days=D,target_trading_days=str(targets),calendar_years=T,rate_cc=rate,rate_source=rsource,
                dividend_yield_proxy=dy,dividend_source=divsource,quote_timestamp_available=bool(meta.get("quote_timestamp_available",False)),
                source=md.get("source","unknown"))
            try:
                fc=physical_forecasts(logs,horizon=D,seed=5100+i+100*len(lookup),window=756,
                    paths=16000 if quick else 40000,cutoff=DEFAULT_CUTOFF,n_states=401,
                    models=("StudentT_terminal",),log_dividend_adjustment=adjust)["StudentT_terminal"]
                if fc.get("error"):raise RuntimeError(fc["error"])
                s=np.asarray(fc["states"]);p=np.asarray(fc["p"]);sim=np.asarray(fc["logs"])
                # Common finite price grid. Ensure moderate observed strike range
                # and the forward lie inside it, without extrapolating infinite tails.
                rr=pd.to_numeric(ch.strike,errors="coerce").to_numpy()/spot
                rr=rr[(rr>.65)&(rr<1.4)]
                if len(rr):
                    lo=min(np.log(s[0]),np.log(rr.min()*.95));hi=max(np.log(s[-1]),np.log(rr.max()*1.05))
                    s,p,retained=discretize(sim,DEFAULT_CUTOFF,401,(lo,hi))
                else:retained=fc["retained_mass"]
                pkey=f"{ticker}_{dt.date()}"
                pfile=results/"distributions"/f"{pkey}.csv"
                frame=pd.DataFrame({"state":s,"P":p})
                safe_write(frame,pfile)
                ledger.append(dict(tag,distribution_file=str(pfile.resolve().relative_to(root.resolve())).replace("\\","/"),column="P",prediction_locked_utc=datetime.now(timezone.utc).isoformat(),quality="price-prior",research_only=True))
                allp.extend(dict(tag,state=float(v),physical_mass=float(m),retained_mass=retained) for v,m in zip(s,p))
                status=dict(tag,status="P_ok_Q_pending",retained_mass=retained,n_chain=len(ch))
                # Hard predeclared data-quality gate, before any Q fit.
                qrow=quality[(quality.ticker==ticker)&(quality.expiry.astype(str)==str(dt.date()))] if len(quality) else pd.DataFrame()
                candidate=len(qrow)>0 and str(qrow.calibration_candidate.iloc[0]).lower()=="true"
                if not candidate:
                    status.update(status="P_ok_Q_blocked",error="Insufficient actual valid OTM bid/ask coverage; Q not calibrated")
                    if len(qrow): status.update(valid_quotes=int(qrow.valid_count.iloc[0]),otm_put_count=int(qrow.otm_put_count.iloc[0]),otm_call_count=int(qrow.otm_call_count.iloc[0]))
                    statuses.append(status);print(ticker,dt.date(),"P ok; Q quality blocked",flush=True);continue
                if "quality_valid" in ch:ch=ch[ch.quality_valid.astype(str).str.lower().isin(["true","1"])]
                qres=estimate_q(s,p,ch.rename(columns={"option_type":"kind"}),spot,T,rate,dividends=divs,
                             dividend_yield=dy,method="tree",option_style="american",n_steps=100 if quick else 150,max_quotes=24)
                diag=qres.diagnostics
                # At each ~monthly chain, contrast simple OTM approximation.
                if abs(D-21)<=6:
                    try:
                        otm=estimate_q(s,p,ch.rename(columns={"option_type":"kind"}),spot,T,rate,dividends=divs,dividend_yield=dy,method="otm",option_style="american",max_quotes=24,compare_uniform=False)
                        statuses.append(dict(tag,status="OTM_approximation_comparison",**otm.diagnostics))
                    except Exception as ex:statuses.append(dict(tag,status="OTM_comparison_failed",error=repr(ex)))
                q=qres.q
                qok=q is not None
                status.update(diag,status="hard_Q_feasible" if qok else "Q_hard_infeasible",error=None)
                statuses.append(status)
                if qres.quotes is not None and len(qres.quotes):
                    qfit=qres.quotes.copy()
                    for k,v in tag.items():qfit[k]=v
                    allfit.append(qfit)
                if qres.q_uniform is not None:frame["Q_uniform"]=qres.q_uniform
                if qres.q_soft is not None:frame["Q_soft_diagnostic_only"]=qres.q_soft
                if qok:
                    frame["Q"]=q
                    inf=dict(qres.info or information(s,p,q))
                    inf.update(tag)
                    # Macro price-kernel bins remain supported by P prior.
                    bins=np.digitize(s-1,[-.15,-.05,.05,.15])
                    inf["macro_p"]=json.dumps([float(p[bins==j].sum()) for j in range(5)])
                    inf["macro_q"]=json.dumps([float(q[bins==j].sum()) for j in range(5)])
                    alld.append(inf)
                    allk.extend(dict(tag,state=float(v),pricing_kernel=float(np.exp(-rate*T)*a/b),density_ratio=float(a/b),
                                             low_prior_mass=bool(b<p.max()*1e-4)) for v,a,b in zip(s,q,p))
                    for (method,theta),mass in fusion_grid(s,p,q).items():
                        label=f"{method}_{theta:.2f}"
                        frame[label]=mass
                        for v,m in zip(s,mass):allf.append(dict(tag,method=method,theta=theta,state=float(v),mass=float(m)))
                    # Rival dynamic mappings use only prior snapshots matching ticker/horizon; neutral warmup is explicit.
                    current={"cg_quantile":float(inf.get("cg_kl_quantile",inf["cg_kl"])),"js":float(inf["js"]),"vol":float(inf["pred_vol"]),"as_of":tag["observed_at_utc"]}
                    past=[]
                    for r in earlier:
                        if r.get("ticker")==ticker and r.get("target_trading_days")==targets and r.get("observed_at_utc"):
                            past.append({"as_of":r["observed_at_utc"],"cg_quantile":r.get("cg_kl_quantile",r.get("cg_kl")),"js":r.get("js"),"vol":r.get("pred_vol")})
                    for signal in ["cg_quantile","js","vol"]:
                        for direction in ["increasing","decreasing"]:
                            try:
                                dynamic=dynamic_theta(current,past,tag["observed_at_utc"],signal,direction=direction)
                                theta=float(dynamic["theta"]);mass=geometric_fusion(p,q,theta);name=f"dynamic_{signal}_{direction}"
                                frame[name]=mass
                                inf[name+"_theta"]=theta;inf[name+"_past_n"]=dynamic.get("history_n",0)
                                for v,m in zip(s,mass):allf.append(dict(tag,method=name,theta=theta,state=float(v),mass=float(m)))
                            except Exception:pass
                    # Same constraints, same quotes, altered prior tail and grid:
                    # recover selected corrected European intervals for sensitivity.
                    try:
                        z=qres.quotes
                        if "selected" in z:z=z[z.selected.astype(bool)]
                        required={"strike_rel","euro_bid","euro_ask"}
                        if required.issubset(z.columns):
                            typ=z["kind"] if "kind" in z else z["type"] if "type" in z else z["option_type"]
                            fwd=float(diag.get("used_forward_rel",diag.get("forward_rel",np.exp((rate-dy)*T))))
                            if fwd>10:fwd/=spot
                            for cut in [.0005,.001,.005]:
                                sg,pg,rm=discretize(sim,cut,401)
                                if not sg.min()<fwd<sg.max():continue
                                alt=project(sg,pg,z.strike_rel,typ,z.euro_bid,z.euro_ask,fwd,np.exp(-rate*T))
                                rec=dict(tag,cutoff=cut,retained_mass=rm,**alt.diagnostics)
                                if alt.diagnostics["feasible"]:rec.update(information(sg,pg,alt.q))
                                sens.append(rec)
                    except Exception as ex:sens.append(dict(tag,cutoff=np.nan,error=str(ex)))
                # If hard fit unavailable save soft diagnostics but not fusion policies.
                allq.extend(dict(tag,state=float(row.state),q_hard=float(row.Q) if "Q" in frame else np.nan,
                    q_uniform=float(row.Q_uniform) if "Q_uniform" in frame else np.nan,
                    q_soft_diagnostic_only=float(row.Q_soft_diagnostic_only) if "Q_soft_diagnostic_only" in frame else np.nan,
                    hard_feasible=qok) for row in frame.itertuples())
                frame.to_csv(pfile,index=False) if pfile.parent.exists() else safe_write(frame,pfile)
                # Forecast ledger records only real-derived P and feasible Q-based
                # combinations locked at collection; future observation is missing.
                for col in frame:
                    if col in ("state","P","Q_soft_diagnostic_only","Q_uniform"):continue
                    ledger.append(dict(tag,distribution_file=str(pfile.resolve().relative_to(root.resolve())).replace("\\","/"),
                        column=col,prediction_locked_utc=datetime.now(timezone.utc).isoformat(),
                        quality="quote-time-unverified" if not tag["quote_timestamp_available"] else "quote-time-known",
                        research_only=True))
                lookup[(ticker,str(dt.date()))]=(s,p,frame,tag,qres)
                margins[(ticker,str(dt.date()))]=(s,p)
                print(ticker,dt.date(),"Q",qok,flush=True)
            except Exception as exc:
                statuses.append(dict(tag,status="analysis_failed",error=repr(exc)));print(ticker,dt.date(),repr(exc),flush=True)
    for rows,name in [(allp,"physical_distribution.csv"),(allq,"risk_neutral_distribution.csv"),
        (allk,"pricing_kernel.csv"),(alld,"divergence_timeseries.csv"),(allf,"fusion_distribution.csv"),
        (statuses,"calibration_status.csv"),(ledger,"forecast_ledger.csv"),(sens,"divergence_sensitivity.csv")]:
        if rows:safe_write(pd.DataFrame(rows),results/name)
        else:safe_write(pd.DataFrame(columns=["snapshot_id","ticker","expiry","status"]),results/name)
    if allfit:safe_write(pd.concat(allfit,ignore_index=True),results/"option_fit.csv")
    freeze_forecasts(root,results)
    # Plots compare nearest 21-trading-day expiry per ticker.
    for ticker in RISKY+COMPARE:
        items=[v for k,v in lookup.items() if k[0]==ticker]
        if not items:continue
        s,p,f,tag,qres=min(items,key=lambda v:abs(v[3]["horizon_trading_days"]-21))
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        axs[0].plot(s,p/np.gradient(s),label="P")
        if "Q" in f:
            axs[0].plot(s,f.Q/np.gradient(s),label="Hard Q")
            if "geometric_0.20" in f:axs[0].plot(s,f["geometric_0.20"]/np.gradient(s),label="Geometric theta=.2")
            mask=p>p.max()*1e-4
            axs[1].plot(s[mask],np.exp(-tag["rate_cc"]*tag["calendar_years"])*f.Q[mask]/p[mask]);axs[1].set(yscale="log",title="Pricing kernel, low P masked")
        elif "Q_soft_diagnostic_only" in f:axs[0].plot(s,f.Q_soft_diagnostic_only/np.gradient(s),label="Soft Q diagnostic only")
        axs[0].set(title=f"{ticker} {tag['expiry']}",xlabel="Terminal price / spot");axs[0].legend()
        fig.tight_layout();fig.savefig(results/f"{ticker}_density_kernel.png",dpi=150);plt.close(fig)
    # Common-maturity prospective portfolio; never combine different expiries.
    make_portfolio(snapshot,root,md,lookup,close_hist,physical_forecasts,joint_marginal_scenarios)
    make_portfolio(snapshot,root,md,lookup,close_hist,physical_forecasts,joint_marginal_scenarios,target_horizon=5)
    print("Snapshot analysis",results,"status rows",len(statuses),"hard Q",len(alld),flush=True)

def make_portfolio(snapshot,root,md,lookup,close_hist,physical_forecasts,joint_scenarios,target_horizon=21):
    from .stage3_portfolio import write_plan
    out=snapshot/"analysis"/("portfolio" if target_horizon==21 else "portfolio_weekly");out.mkdir(exist_ok=True)
    items=[t for t in RISKY if t in close_hist]
    # Selection is a liquidity/data-quality gate, never historical returns.
    universe=snapshot/"universe_selection.csv"
    if universe.exists():
        u=pd.read_csv(universe)
        if "selected" in u and "ticker" in u:
            eligible=set(u[u.selected.astype(str).str.lower().isin(["true","1"])].ticker)
            if len(set(items)&eligible)>=4: items=[t for t in items if t in eligible]
    try:
        cash_prices=parse_price(snapshot/"prices"/f"{CASH}.csv")
        close_hist[CASH]=np.log(cash_prices.adj_close).diff().dropna()
    except Exception as exc:
        (out/"status.md").write_text(f"# Portfolio blocked\nSGOV real price data unavailable: {exc}",encoding="utf8");return
    if len(items)<4:
        (out/"status.md").write_text("# Portfolio blocked\nInsufficient real risky asset histories for 30% cap.",encoding="utf8");return
    # Prefer common expiry covering all eligible assets with hard Q.
    common=set.intersection(*[{key[1] for key,v in lookup.items() if key[0]==t and v[4].q is not None} for t in items])
    if common:
        expiry=min(common,key=lambda v:abs(lookup[(items[0],v)][3]["horizon_trading_days"]-target_horizon))
        H=lookup[(items[0],expiry)][3]["horizon_trading_days"]
        same_h=all(lookup[(t,expiry)][3]["horizon_trading_days"]==H for t in items)
    else:expiry=None;same_h=False;H=target_horizon
    signals=[];fused_marg={k:[] for k in ["geometric","macro","arithmetic","dynamic"]};marg=[]
    asof=min(close_hist[t].index[-1] for t in items+[CASH])
    hist=pd.concat([close_hist[t].rename(t) for t in items+[CASH]],axis=1,join="inner").dropna().loc[:asof].tail(756)
    if len(hist)<504:
        (out/"status.md").write_text("# Portfolio blocked\nInsufficient aligned history.",encoding="utf8");return
    # P-only common 21-session horizon when complete same-expiry Q unavailable.
    for j,t in enumerate(items):
        if same_h:
            s,p,f,tag,qres=lookup[(t,expiry)]
            # Convert expiry price returns to a total-return approximation with
            # same dividend assumption as P price conversion; not a trade.
            dividend_factor=np.exp(tag["dividend_yield_proxy"]*tag["calendar_years"])
            gross=s*dividend_factor
            marg.append((gross,p))
            info=dict(qres.info)
            for key in ["macro_p","macro_q"]:
                if key not in info:
                    bins=np.digitize(s-1,[-.15,-.05,.05,.15]);a=p if key=="macro_p" else qres.q
                    info[key]=[float(a[bins==k].sum()) for k in range(5)]
            signals.append(info)
            for name,col in [("geometric","geometric_0.20"),("macro","macro_quantile_0.20"),("arithmetic","arithmetic_0.20")]:
                fused_marg[name].append((gross,f[col].to_numpy()))
            # A neutral theta=.2 fallback is not claimed dynamically informed.
            # M14 withheld until prior observed signal/matured score history exists.
        else:
            q=physical_forecasts(hist[t].to_numpy(),horizon=H,seed=7120+j,window=756,paths=20000,
                cutoff=.001,n_states=301,models=("StudentT_terminal",))["StudentT_terminal"]
            if q.get("error"):raise RuntimeError(q["error"])
            marg.append((np.asarray(q["states"]),np.asarray(q["p"])))
    # Empirical contiguous H-session adjusted SGOV returns, actual historical
    # data only, not deterministic cash-rate substitution.
    g=np.exp(hist[CASH].rolling(H).sum().dropna().to_numpy());g.sort()
    vals,counts=np.unique(g,return_counts=True);cashm=(vals,counts/counts.sum())
    marg.append(cashm)
    R,p,diag=joint_scenarios(marg,hist.to_numpy(),method="gaussian",horizon=H,paths=4096,seed=691)
    fjoin={}
    if same_h:
        for name in ["geometric","macro","arithmetic"]:
            rr,pp,_=joint_scenarios(fused_marg[name]+[cashm],hist.to_numpy(),method="gaussian",horizon=H,paths=4096,seed=691)
            fjoin[name]=(rr,pp)
    runmeta=dict(asof_date=str(asof.date()),target_expiry=expiry,horizon=H,complete_common_expiry_Q=same_h,assets=items+[CASH],
                 notes="Research-only hypothetical target; no realized performance or orders. P-only if complete Q unavailable.")
    (out/"plan_metadata.json").write_text(json.dumps(runmeta,indent=2),encoding="utf8")
    write_plan(out,R,p,tickers=items+[CASH],signals=signals if same_h else None,
        fused=fjoin if same_h else None,horizon=H,as_of=str(asof.date()),target_date=expiry)

def freeze_forecasts(root,results):
    f=results/"forecast_ledger.csv"
    if not f.exists():return
    led=pd.read_csv(f);files={}
    if "distribution_file" in led:
        for path in led.distribution_file.unique():
            pth=root/path;files[path]=hashlib.sha256(pth.read_bytes()).hexdigest()
    manifest=dict(ledger_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),files=files,frozen_at_utc=datetime.now(timezone.utc).isoformat())
    (results/"forecast_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,default=Path("research_results_stage3"));a.add_argument("--snapshot",type=Path);a.add_argument("--quick",action="store_true")
    x=a.parse_args();root=x.root
    analyze(x.snapshot or latest_snapshot(root),root,x.quick)
if __name__=="__main__":main()





