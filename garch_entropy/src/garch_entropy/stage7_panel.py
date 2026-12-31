"""Exp77-80 Stage7 risk-forecast residual panel; real cached Stage4 data only.

The predictor is the sum of *conditional log-return variances* V_P, not
terminal simple-price-return variance and not Stage6's root expected QV
(includes mu_daily squared). All outcome paths use exact observed expiry.
No external data, API, scheduler, or trading.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .pq_engine import fit_garch
from .stage2_divergence import information
from .stage5_budget import SIGNAL_METRICS,_signal_from_frame
from .stage6_predictive import annualized_qv,garch_path_vol,_p_es,weighted_spearman,_date_weights,_bootstrap_summary,holm

EPS=1e-12
EPS_GRID=(0.,1e-12,1e-8,1e-6)
FIXED=(.025,.05,.10,.15)
SD_MULT=(.5,1.,1.5,2.)
P_QUANTILES=(.05,.10,.20)
STAGE6_METRICS=("raw_kl",)+SIGNAL_METRICS
NEW_METRICS=("terminal_variance_gap","terminal_variance_ratio","lower_tail_premium","lower_tail_es_premium")
BOOT=4000
BLOCKS=(1,2,3,4)
OUT=Path("research_results_stage7")


def conditional_variance_sum(model,D):
    """V_P=sum E_t[h] in horizon squared daily total-return log units."""
    if D<1 or int(D)!=D or model.nu<=2:
        raise ValueError("invalid horizon or innovation variance")
    values=np.asarray([model.omega,model.alpha,model.beta,model.next_var],float)
    if np.any(~np.isfinite(values)) or np.any(values<0) or model.next_var<=0:
        raise ValueError("invalid GARCH model parameters")
    var=float(model.next_var);total=0.
    for _ in range(int(D)):
        total+=var
        var=model.omega+(model.alpha+model.beta)*var
    return float(total)


def variance_error(V_P,RV2,eps=EPS):
    v,r,e=map(float,(V_P,RV2,eps))
    if not all(np.isfinite([v,r,e])) or min(v,r,e)<0 or min(v+e,r+e)<=0:
        raise ValueError("undefined variance ratio")
    return float(np.log(r+e)-np.log(v+e))


def _normalized(a):
    a=np.asarray(a,float)
    if a.ndim!=1 or not np.isfinite(a).all() or np.min(a)<0 or not np.isclose(a.sum(),1.,atol=1e-8,rtol=0):
        raise ValueError("bad mass vector")
    return a/a.sum()


def _threshold_id(kind,k):
    return "down_diff_"+kind+"_"+str(k).replace(".","p")


def option_extensions(s,p,q):
    """New terminal price-return measures, separate from original Stage6 metrics.

    Terminal variance: variance of s-1 under each marginal law, gap=Q-P, ratio=Q/P.
    Lower-tail premium: difference Q-P in expected positive ATM downside loss,
    E[(1-s)^+]. ES premium: Q worst-5%-loss mean minus P counterpart. These are
    model-implied distribution gaps, not observed cash P&L or tradable premia.
    Thresholds are strictly R<cut: fixed negative return, -z*SD_P (not centered
    at mean), and discrete P quantile. Strict inequality matches Stage6; for
    quantile cuts the actual P event mass may differ from nominal due to atoms.
    """
    p=_normalized(p);q=_normalized(q);s=np.asarray(s,float);r=s-1
    if s.shape!=p.shape or p.shape!=q.shape or np.any(~np.isfinite(s)) or np.min(s)<=0 or np.any(np.diff(s)<=0):
        raise ValueError("same positive increasing terminal grid required")
    vp=float(p@((r-p@r)**2));vq=float(q@((r-q@r)**2));sd=np.sqrt(vp)
    if vp<=0:raise ValueError("zero P terminal variance")
    extra=dict(terminal_variance_gap=vq-vp,terminal_variance_ratio=vq/vp,
               lower_tail_premium=float((q-p)@np.maximum(-r,0.)),
               lower_tail_es_premium=_p_es(s,q)-_p_es(s,p),
               p_terminal_variance=vp,q_terminal_variance=vq)
    thresholds={}
    criteria=[("fixed",k,-k,1.-k) for k in FIXED]+[("psd",z,-z*sd,1.-z*sd) for z in SD_MULT]
    for a in P_QUANTILES:
        i=min(int(np.searchsorted(np.cumsum(p),a,side="left")),len(p)-1)
        criteria.append(("pquantile",a,float(r[i]),float(s[i])))
    for kind,k,cut,gross_cut in criteria:
        # Compare gross states exactly, preserving the Stage6 s<.95 convention.
        mask=s<gross_cut;pp=float(p[mask].sum());qq=float(q[mask].sum())
        label=_threshold_id(kind,k)
        extra[label]=qq-pp
        thresholds[label]=dict(threshold_type=kind,parameter=k,cut_simple_return=cut,p_event=pp,q_event=qq,signal=qq-pp)
    return extra,thresholds


def prior_error(panel,date,ticker):
    """Latest same ticker error whose full expiry is strictly earlier than date."""
    d=pd.Timestamp(date)
    h=panel[(panel.ticker==ticker)&(pd.to_datetime(panel.date)<d)&(pd.to_datetime(panel.expiry)<d)&panel.y.notna()]
    if not len(h):return np.nan,None,None
    v=h.sort_values(["expiry","date"]).iloc[-1]
    return float(v.y),str(v.date),str(v.expiry)


def build_panel(source=Path("research_results_stage4"),output=OUT):
    from .stage4_historical import load_prices
    source,output=Path(source),Path(output)
    if source.resolve()==output.resolve():raise ValueError("cannot write into Stage4")
    output.mkdir(parents=True,exist_ok=True)
    prices=load_prices()
    cal=pd.read_csv(source/"calibration.csv")
    old=pd.read_csv(source/"forecast_scores.csv")
    oldp=old[old.model=="P"].set_index(["date","ticker","expiry"])
    if not oldp.index.is_unique:raise ValueError("duplicate P scores")
    rows=[];threshold_rows=[];failures=[]
    for r in cal.sort_values(["date","ticker"]).itertuples(index=False):
        key=(r.date,r.ticker,r.expiry)
        accepted=str(r.status)=="hard_Q" and bool(r.wide_feasible)
        try:
            f=pd.read_csv(source/"distributions"/r.date/(r.ticker+".csv"))
            if ("Q" in f)!=accepted:raise ValueError("accepted Q disagrees with cached columns")
            s=f.state.to_numpy(float);p=_normalized(f.P)
            q=_normalized(f.Q) if accepted else None
            date,expiry=pd.Timestamp(r.date),pd.Timestamp(r.expiry)
            price=prices[r.ticker]
            if date not in price.index or expiry not in price.index:raise ValueError("missing exact close")
            qt=pd.Timestamp(r.quote_timestamp)
            if qt.tzinfo is None or qt.tz_convert("America/New_York").date()!=date.date():
                raise ValueError("quote timestamp/as-of mismatch")
            hist=np.diff(np.log(price.loc[:date,"adj_close"].to_numpy(float)))[-756:]
            if len(hist)!=756 or not np.isfinite(hist).all():raise ValueError("bad as-of training history")
            D=int(r.D);model=fit_garch(hist)
            V=conditional_variance_sum(model,D)
            terminal_sd=float(np.sqrt(p@((s-p@s)**2)))
            p_es=_p_es(s,p)
            trailing63=annualized_qv(hist[-63:]);trailing21=annualized_qv(hist[-21:])
            tslope=float(np.log(trailing21/trailing63))
            dd=annualized_qv(np.minimum(hist[-63:],0.))
            predictors=dict(date=r.date,ticker=r.ticker,expiry=r.expiry,D=D,horizon=D,
                q_available=accepted,quote_timestamp=r.quote_timestamp,spot=float(r.spot),
                V_P=V,garch_vol=float(np.sqrt(V*252/D)),garch_cvar=p_es,realized_vol=trailing63,
                recent_down_vol=dd,recent_downside_vol=dd,vol_change=tslope,volatility_change=tslope,
                garch_terminal_sd_price=terminal_sd,
                p_terminal_variance=terminal_sd**2,
                p_terminal_log_variance=float(p@((np.log(s)-p@np.log(s))**2)),
                garch_path_vol_ann=garch_path_vol(model,D),p_cvar05=p_es,
                trailing_rv63_ann=trailing63,trailing_rv21_ann=trailing21,
                mu_daily=model.mu,omega=model.omega,alpha=model.alpha,beta=model.beta,nu=model.nu,
                next_var=model.next_var)
            thresholds={}
            if accepted:
                disc=float(np.exp(-r.rate_cc*r.T))
                signal=_signal_from_frame(f,disc)
                signal["raw_kl"]=information(s,p,q)["kl"]
                predictors.update({k:float(signal[k]) for k in STAGE6_METRICS})
                extra,thresholds=option_extensions(s,p,q)
                predictors.update(extra)
            # Actual responses only after predictor construction; exact expiry and path D.
            path=price.loc[date:expiry]
            if len(path)-1!=D or (path.iloc[1:].stock_splits!=0).any():
                raise ValueError("expiry path horizon mismatch or split")
            vals=path.adj_close.to_numpy(float)
            if np.min(vals)<=0 or not np.isfinite(vals).all():raise ValueError("invalid adjusted close")
            daily=np.diff(np.log(vals));RV2=float(daily@daily)
            observed=annualized_qv(daily)
            actual=float(price.loc[expiry,"close"]/r.spot-1)
            if key not in oldp.index or not np.isclose(actual,float(oldp.loc[key,"actual"]),atol=1e-12,rtol=0):
                raise ValueError("cached actual price-return mismatch")
            row=dict(**predictors,RV2=RV2,y=variance_error(V,RV2),y_eps0=variance_error(V,RV2,0.),
                      y_eps1e8=variance_error(V,RV2,1e-8),y_eps1e6=variance_error(V,RV2,1e-6),
                      variance_ratio=RV2/V,vol_ratio=np.sqrt(RV2/V),
                      future_rv_ann=observed,future_rv_horizon=float(np.sqrt(RV2)),
                      stage7_rv_signed_error=observed-predictors["garch_vol"],
                      stage7_rv_abs_error=abs(observed-predictors["garch_vol"]),
                      garch_rv_signed_error=observed-predictors["garch_path_vol_ann"],
                      garch_rv_abs_error=abs(observed-predictors["garch_path_vol_ann"]),
                      actual_price_return=actual,actual_total_return=float(vals[-1]/vals[0]-1),
                      future_terminal_down_loss=max(0.,-actual),future_down5=int(actual<-.05),
                      future_path_downside_rv_ann=annualized_qv(np.minimum(daily,0.)),
                      future_path_max_drawdown=float((1-vals/np.maximum.accumulate(vals)).max()))
            rows.append(row)
            threshold_rows.extend(dict(date=r.date,ticker=r.ticker,expiry=r.expiry,metric=label,**v)
                                  for label,v in thresholds.items())
        except Exception as exc:
            failures.append(dict(date=r.date,ticker=r.ticker,expiry=r.expiry,reason=type(exc).__name__+": "+str(exc)))
    panel=pd.DataFrame(rows)
    if panel.empty:raise RuntimeError("no valid cached panel rows")
    # Add matured history control after constructing the complete outcome panel, with
    # strict date AND expiry masks. Outcomes not yet known can never enter the feature.
    hist=[prior_error(panel,r.date,r.ticker) for r in panel.itertuples(index=False)]
    panel["past_garch_error"]=[v[0] for v in hist]
    panel["past_garch_error_date"]=[v[1] for v in hist]
    panel["past_garch_error_expiry"]=[v[2] for v in hist]
    panel.to_csv(output/"garch_risk_forecast_errors.csv",index=False)
    pd.DataFrame(threshold_rows).to_csv(output/"downside_threshold_observations.csv",index=False)
    pd.DataFrame(failures,columns=["date","ticker","expiry","reason"]).to_csv(output/"risk_panel_missing.csv",index=False)
    print("Stage7 risk panel",len(panel),"hard Q",int(panel.q_available.sum()),"dates",panel.date.nunique(),
          "missing",len(failures),"matured prior error available",panel.past_garch_error.notna().sum(),flush=True)
    return panel


def rank_tests(panel,metrics,targets,blocks=BLOCKS,family="residual"):
    rows=[]
    for metric in metrics:
        for target in targets:
            g=panel[["date",metric,target]].replace([np.inf,-np.inf],np.nan).dropna()
            if len(g)<3 or g.date.nunique()<2:continue
            x=g[metric].to_numpy();y=g[target].to_numpy()
            obs=float(weighted_spearman(x,y,np.ones(len(g)))[0])
            date_vals=np.array(sorted(g.date.unique()))
            cross=[]
            for date in date_vals:
                a=g[g.date==date]
                cross.append(float(weighted_spearman(a[metric],a[target],np.ones(len(a)))[0]) if len(a)>=3 else np.nan)
            cross=np.asarray(cross);keep=np.isfinite(cross)
            dated=float(cross[keep].mean()) if keep.any() else np.nan
            for block in blocks:
                counts,idx,dates=_date_weights(g.date,n_boot=BOOT,block=block,seed=7079+block)
                boot=weighted_spearman(x,y,counts[:,idx])
                rows.append(dict(method="pooled_spearman",information_metric=metric,target=target,
                                 block_dates=block,n=len(g),dates=len(dates),estimate=obs,
                                 **_bootstrap_summary(obs,boot)))
                w=counts[:,keep];den=w.sum(axis=1)
                boot=np.divide(w@cross[keep],den,out=np.full(len(den),np.nan),where=den>0)
                rows.append(dict(method="mean_date_cross_sectional_spearman",information_metric=metric,target=target,
                                 block_dates=block,n=int(g[g.date.isin(dates[keep])].shape[0]),
                                 dates=int(keep.sum()),estimate=dated,**_bootstrap_summary(dated,boot)))
    f=pd.DataFrame(rows);f["hypothesis_family"]=family
    # Block length 3 is the preregistered comparison; each alternative length
    # separately Holm-adjusted as robustness check, not used for selecting a result.
    return holm(f,["hypothesis_family","block_dates"])


def reproduce_stage6(panel,source=Path("research_results_stage6"),output=OUT):
    from .stage6_predictive import correlations,rolling_predictions,summarize_incremental
    source,output=Path(source),Path(output)
    accepted=panel[panel.q_available].copy()
    old=pd.read_csv(source/"information_predictive_observations.csv")
    keys=["date","ticker","expiry"]
    merged=old.merge(accepted,on=keys,how="outer",indicator=True,suffixes=("_old","_new"),validate="one_to_one")
    rows=[]
    for c in old.select_dtypes("number").columns:
        if c not in accepted:continue
        x=merged[c+"_old"].to_numpy(float);y=merged[c+"_new"].to_numpy(float)
        d=np.abs(x-y);finite=np.isfinite(d)
        err=float(d[finite].max()) if finite.any() else 0.
        rows.append(dict(dataset="observations",column=c,n=len(merged),unmatched=int((merged._merge!="both").sum()),
                         nan_mismatch=int((np.isnan(x)!=np.isnan(y)).sum()),max_abs_difference=err,
                         reproduced=bool(err<1e-9 and (merged._merge=="both").all() and np.array_equal(np.isnan(x),np.isnan(y)))))
    old_scores=pd.read_csv(source/"information_predictive_scores.csv")
    p,_=rolling_predictions(accepted)
    fresh_scores=pd.concat([correlations(accepted),summarize_incremental(p)],ignore_index=True,sort=False)
    keys=["method","information_metric","target"]
    merged=old_scores.merge(fresh_scores,on=keys,how="outer",indicator=True,suffixes=("_old","_new"),validate="one_to_one")
    for c in old_scores.select_dtypes("number").columns:
        if c not in fresh_scores:continue
        x=merged[c+"_old"].to_numpy(float);y=merged[c+"_new"].to_numpy(float)
        d=np.abs(x-y);finite=np.isfinite(d)
        err=float(d[finite].max()) if finite.any() else 0.
        rows.append(dict(dataset="predictive_scores",column=c,n=len(merged),unmatched=int((merged._merge!="both").sum()),
                         nan_mismatch=int((np.isnan(x)!=np.isnan(y)).sum()),max_abs_difference=err,
                         reproduced=bool(err<1e-9 and (merged._merge=="both").all() and np.array_equal(np.isnan(x),np.isnan(y)))))
    out=pd.DataFrame(rows)
    # Distinct filename so parent can append portfolio audit without collision.
    out.to_csv(output/"stage6_predictive_reproduction_audit.csv",index=False)
    print("Stage6 predictive reproduction",len(out),"fields",int(out.reproduced.sum()),"pass",
          "maximum error",out.max_abs_difference.max(),flush=True)
    return out


def analyze(panel,output=OUT):
    output=Path(output)
    g=panel[panel.q_available].copy()
    corr=rank_tests(g,STAGE6_METRICS+NEW_METRICS,("y","future_rv_ann","stage7_rv_abs_error"),family="residual")
    corr.to_csv(output/"information_residual_correlations.csv",index=False)
    metric_cols=[c for c in panel if c.startswith("down_diff_")]
    thresholds=rank_tests(g,metric_cols,("y","future_rv_ann"),family="threshold")
    threshold_meta=pd.read_csv(output/"downside_threshold_observations.csv").groupby("metric").agg(
        threshold_type=("threshold_type","first"),parameter=("parameter","first"),
        mean_cut=("cut_simple_return","mean"),mean_p_event=("p_event","mean"),mean_q_event=("q_event","mean"))
    thresholds=thresholds.merge(threshold_meta,left_on="information_metric",right_index=True,how="left")
    thresholds.to_csv(output/"downside_threshold_sensitivity.csv",index=False)
    eps=[]
    for name,e in (("y_eps0",0.),("y",EPS),("y_eps1e8",1e-8),("y_eps1e6",1e-6)):
        z=panel[name].to_numpy(float)
        eps.append(dict(epsilon=e,n=len(z),mean_error=z.mean(),sd=z.std(),max_change_vs_base=float(np.max(abs(z-panel.y)))))
    pd.DataFrame(eps).to_csv(output/"variance_epsilon_sensitivity.csv",index=False)
    baseline=[]
    for sample,h in (("all66",panel),("hardQ44",g)):
        vr=h.RV2/h.V_P;rv=h.future_rv_ann;pred=h.garch_vol
        baseline.append(dict(sample=sample,n=len(h),mean_log_variance_error=h.y.mean(),
            log_variance_rmse=float(np.sqrt(np.mean(h.y**2))),variance_rmse=float(np.sqrt(np.mean((h.RV2-h.V_P)**2))),
            volatility_rmse_ann=float(np.sqrt(np.mean((rv-pred)**2))),qlike=float(np.mean(vr-np.log(vr)-1)),
            mean_variance_ratio=vr.mean(),mean_vol_ratio=np.mean(np.sqrt(vr)),mean_vol_bias=(pred-rv).mean(),
            min_VP=h.V_P.min(),min_RV2=h.RV2.min(),history_error_available=int(h.past_garch_error.notna().sum())))
    pd.DataFrame(baseline).to_csv(output/"garch_original_risk_diagnostics.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,5))
    for q,h in panel.groupby("q_available"):
        ax[0].scatter(100*h.garch_vol,100*h.future_rv_ann,alpha=.8,label="hard Q" if q else "Q missing")
    maxvol=float(100*max(panel.garch_vol.max(),panel.future_rv_ann.max()))
    ax[0].plot([0,maxvol],[0,maxvol],ls="--",c="grey")
    ax[0].set_xlabel("GARCH path annualized vol (%)");ax[0].set_ylabel("Exact expiry realized path vol (%)");ax[0].legend()
    for ticker,h in panel.groupby("ticker"):ax[1].scatter(h.garch_vol*100,h.y,label=ticker,alpha=.8)
    ax[1].axhline(0,ls="--",c="grey");ax[1].set_xlabel("GARCH path annualized vol (%)");ax[1].set_ylabel("log(RV2 / V_P)")
    ax[1].legend(fontsize=7,ncol=2)
    fig.suptitle("Exp78: GARCH path risk versus realized risk (66 cached observations)")
    fig.tight_layout();fig.savefig(output/"garch_risk_vs_realized.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for a,k in zip(ax.flat,("down_prob_diff","fusion_cvar_delta","raw_kl","terminal_variance_ratio")):
        for ticker,h in g.groupby("ticker"):a.scatter(h[k],h.y,alpha=.8,label=ticker,s=24)
        a.axhline(0,ls="--",c="grey");a.set_xlabel(k);a.set_ylabel("log variance ratio")
    ax[0,0].legend(fontsize=7,ncol=2);fig.suptitle("Exp79: option information and GARCH residual (44 hard Q)")
    fig.tight_layout();fig.savefig(output/"option_information_vs_risk_residual.png",dpi=150);plt.close(fig)
    z=thresholds[(thresholds.target=="y")&(thresholds.block_dates==3)&(thresholds.method=="pooled_spearman")]
    fig,ax=plt.subplots(figsize=(10,6))
    ax.barh(z.information_metric,z.estimate,color="#577c9d");ax.axvline(0,c="black",lw=.8)
    ax.set_xlabel("Pooled Spearman with log risk residual");ax.set_title("Exp80: threshold sensitivity (descriptive reused sample)")
    fig.tight_layout();fig.savefig(output/"downside_threshold_sensitivity.png",dpi=150);plt.close(fig)
    notes=(
        "# Exp77–80 GARCH risk panel and option information\n\n"
        "All 66 existing Stage4 cached observations, including 44 hard Q and explicit missing Q for the other 22. "
        "No synthetic values replace missing option signals. GARCH fit uses 756 adjusted-price daily log returns only through observation date. "
        "V_P=sum of expected conditional daily variance h (excludes drift squared); RV2=sum realized squared daily adjusted-price log returns from the same exact expiry. "
        "Stage6 garch_path_vol_ann instead includes daily mu^2 in expected QV and is reproduced separately. "
        "garch_vol=sqrt(252*V_P/D); realized future_rv_ann=sqrt(252*RV2/D); terminal simple price return/SD and CVaR separate. "
        "y=log((RV2+1e-12)/(V_P+1e-12)); sensitivity epsilon 0,1e-12,1e-8,1e-6. "
        "Non-option controls as-of: garch_vol, P 5% loss CVaR, trailing63 root realized QV, most recent strictly matured same-ticker prior log risk error "
        "(NaN during initial history, no imputation), trailing63 negative-log-return-root-QV, log trailing21/trailing63 RV. "
        "Existing Stage6 eight metrics definitions unchanged. New marginal terminal simple-return variance Q-P and Q/P, "
        "lower-tail premium E_Q[(1-s)+]-E_P[(1-s)+], lower-tail ES premium Q lower 5% loss ES minus P. "
        "These are model-implied differences, not realized risk premia or path variances. "
        "Downside threshold grid: fixed 2.5/5/10/15%, -0.5/-1/-1.5/-2 times P terminal SD, P discrete quantiles 5/10/20%. "
        "Strict R<cut; actual P quantile event masses reported. "
        "Pooled Spearman and equal-date mean cross-sectional Spearman (>=3 nonconstant assets), 4,000 circular date-block replicates; "
        "block length3 primary and 1/2/4 sensitivity, Holm families separately by block length for residual and threshold tests. "
        "Centered bootstrap p-values approximate, low power: reused small pilot not independent external validation. "
        "No prediction or portfolio choices selected by full-sample correlations.\n"
    )
    (output/"risk_residual_methodology.md").write_text(notes,encoding="utf-8")
    print(pd.DataFrame(baseline).to_string(index=False),flush=True)
    print(corr[(corr.block_dates==3)&(corr.target=="y")][["method","information_metric","estimate","ci_low","ci_high","p_holm"]].to_string(index=False),flush=True)
    return corr,thresholds


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,default=Path("research_results_stage4"))
    a.add_argument("--output",type=Path,default=OUT)
    a.add_argument("--panel-only",action="store_true")
    a.add_argument("--analyze-existing",action="store_true")
    args=a.parse_args()
    panel=pd.read_csv(args.output/"garch_risk_forecast_errors.csv") if args.analyze_existing else build_panel(args.source,args.output)
    if not args.panel_only:
        reproduce_stage6(panel,output=args.output)
        analyze(panel,args.output)

