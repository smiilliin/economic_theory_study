"""Exp73 / H31: retrospective option-information risk prediction, cached data only.

A finite-grid terminal-return SD is NOT annualized realized path volatility.
This module refits the same Stage4 Student-t GARCH on the last 756 as-of daily
adjusted-price log returns and forecasts expected horizon quadratic variation.
Exact future observed paths are used only for held-aside response variables.
No API, portfolio orders, scheduler, synthetic outcome, or independent holdout claim.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .pq_engine import fit_garch
from .stage2_divergence import information
from .stage5_budget import SIGNAL_METRICS, _signal_from_frame

METRICS=("raw_kl",)+SIGNAL_METRICS
OUTCOMES=("future_rv_ann","future_terminal_down_loss","garch_rv_signed_error","garch_rv_abs_error")
BASE_FEATURES=("garch_path_vol_ann","p_cvar05","trailing_rv63_ann")
MIN_TRAIN_DATES=3
MIN_TRAIN_ROWS=9
BOOT=3000
BLOCK=3
RIDGE=1.


def annualized_qv(log_returns):
    """Sqrt(252 * mean of daily squared total-return log returns)."""
    x=np.asarray(log_returns,dtype=float)
    if x.ndim!=1 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError("invalid observed daily path")
    return float(np.sqrt(252*np.mean(x*x)))


def garch_path_vol(model,horizon):
    """Root expected annualized quadratic variation, not E[sqrt(QV)].

    Student-t standardized innovations have variance 1 (nu>2), so
    E[h_{t+d+1}|t] = omega + (alpha+beta) E[h_{t+d}|t].
    Daily conditional mean contributes mu^2 to expected squared log returns.
    """
    if horizon<1 or int(horizon)!=horizon or model.nu<=2:
        raise ValueError("positive horizon and finite innovation variance required")
    values=np.asarray([model.mu,model.omega,model.alpha,model.beta,model.next_var])
    if not np.isfinite(values).all() or any(v<0 for v in values[1:]) or model.next_var<=0:
        raise ValueError("invalid GARCH parameters")
    a=float(model.alpha+model.beta)
    h=float(model.next_var)
    total=0.
    for _ in range(int(horizon)):
        total+=h+model.mu**2
        h=model.omega+a*h
    return float(np.sqrt(252*total/horizon))


def _p_es(s,p,alpha=.05):
    # Exact lower-tail probability integral on the sorted price-relative grid.
    w=np.minimum(p,np.maximum(0.,alpha-np.r_[0.,np.cumsum(p)[:-1]]))/alpha
    return float(w@(1-s))


def load_observations(source=Path("research_results_stage4")):
    """Construct predictor and outcome rows from the immutable Stage4 caches."""
    from .stage4_historical import load_prices
    source=Path(source)
    prices=load_prices()
    cal=pd.read_csv(source/"calibration.csv")
    old=pd.read_csv(source/"forecast_scores.csv")
    oldp=old[old.model=="P"].set_index(["date","ticker","expiry"])
    if not oldp.index.is_unique:raise ValueError("duplicate cached score")
    rows=[]; failures=[]
    for r in cal.sort_values(["date","ticker"]).itertuples(index=False):
        if str(r.status)!="hard_Q":
            continue
        key=(r.date,r.ticker,r.expiry)
        try:
            path=source/"distributions"/r.date/(r.ticker+".csv")
            f=pd.read_csv(path)
            if not {"state","P","Q"}<=set(f.columns) or not bool(r.wide_feasible):
                raise ValueError("inconsistent hard-Q calibration cache")
            s=f.state.to_numpy(float);p=f.P.to_numpy(float);q=f.Q.to_numpy(float)
            if np.any(~np.isfinite(p)) or np.any(~np.isfinite(q)) or min(p.min(),q.min())<0 or not np.isclose(p.sum(),1.) or not np.isclose(q.sum(),1.):
                raise ValueError("invalid probability masses")
            p=p/p.sum();q=q/q.sum()
            discount=float(np.exp(-float(r.rate_cc)*float(r.T)))
            signal=_signal_from_frame(f,discount)
            signal["raw_kl"]=information(s,p,q)["kl"]
            if not all(np.isfinite(signal[k]) for k in METRICS):
                raise ValueError("nonfinite accepted information metric")
            date,expiry=pd.Timestamp(r.date),pd.Timestamp(r.expiry)
            price=prices[r.ticker]
            if date not in price.index or expiry not in price.index:
                raise ValueError("missing exact forecast/expiry close")
            quote_time=pd.Timestamp(r.quote_timestamp)
            if quote_time.tzinfo is None or quote_time.tz_convert("America/New_York").date()!=date.date():
                raise ValueError("invalid as-of quote date")
            history=price.loc[:date,"adj_close"].to_numpy(float)
            hist=np.diff(np.log(history))[-756:]
            if len(hist)!=756 or not np.isfinite(hist).all():
                raise ValueError("missing 756 trailing log returns")
            D=int(r.D)
            model=fit_garch(hist)
            # Predictor extracted before any response path is read.
            pred=garch_path_vol(model,D)
            cached_P_terminal=float(np.sqrt(p@((s-p@s)**2)))
            predictors=dict(date=r.date,ticker=r.ticker,expiry=r.expiry,horizon=D,
                quote_timestamp=r.quote_timestamp,garch_path_vol_ann=pred,
                garch_terminal_sd_price=cached_P_terminal,p_cvar05=_p_es(s,p),
                trailing_rv63_ann=annualized_qv(hist[-63:]),
                trailing_rv21_ann=annualized_qv(hist[-21:]),mu_daily=model.mu,
                omega=model.omega,alpha=model.alpha,beta=model.beta,nu=model.nu)
            predictors.update({k:float(signal[k]) for k in METRICS})
            # Realized observation only at the exact expiry; no shifted substitute.
            future=price.loc[date:expiry]
            if len(future)-1!=D or (future.iloc[1:].stock_splits!=0).any():
                raise ValueError("observed path horizon mismatch or corporate split")
            values=future.adj_close.to_numpy(float)
            if np.any(values<=0):raise ValueError("nonpositive adjusted price")
            daily=np.diff(np.log(values))
            rv=annualized_qv(daily)
            actual=float(price.loc[expiry,"close"]/r.spot-1)
            if key not in oldp.index or not np.isclose(actual,float(oldp.loc[key,"actual"]),atol=1e-12,rtol=0):
                raise ValueError("cached expiry return provenance mismatch")
            rows.append(dict(**predictors,actual_price_return=actual,
                actual_total_return=float(values[-1]/values[0]-1),
                future_rv_ann=rv,future_rv_horizon=float(np.sqrt(np.sum(daily*daily))),
                future_terminal_down_loss=max(0.,-actual),
                future_down5=int(actual<-.05),
                future_path_downside_rv_ann=annualized_qv(np.minimum(daily,0.)),
                future_path_max_drawdown=float((1-values/np.maximum.accumulate(values)).max()),
                garch_rv_signed_error=rv-pred,garch_rv_abs_error=abs(rv-pred)))
        except Exception as exc:
            failures.append(dict(date=r.date,ticker=r.ticker,expiry=r.expiry,reason=type(exc).__name__+": "+str(exc)))
    return pd.DataFrame(rows),pd.DataFrame(failures,columns=["date","ticker","expiry","reason"])


def _date_weights(dates, n_boot=BOOT, block=BLOCK, seed=6073):
    """Circular moving blocks on whole dates, retaining their cross section."""
    values=np.asarray(sorted(set(dates)))
    L=len(values)
    if L<2:raise ValueError("need at least two dates")
    block=min(block,L)
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,L,size=(n_boot,int(np.ceil(L/block))))
    indices=((starts[:,:,None]+np.arange(block))%L).reshape(n_boot,-1)[:,:L]
    counts=np.eye(L,dtype=np.int16)[indices].sum(axis=1)
    lookup={d:j for j,d in enumerate(values)}
    return counts,np.array([lookup[d] for d in dates]),values


def _weighted_rank(x,weights):
    """Midranks as if each row were repeated its nonnegative integer weight."""
    x=np.asarray(x,float)
    _,codes=np.unique(x,return_inverse=True)
    one=np.eye(codes.max()+1,dtype=float)[codes]
    group=weights@one
    cumulative=np.cumsum(group,axis=1)
    group_rank=cumulative-.5*group+.5
    return group_rank[:,codes]


def weighted_spearman(x,y,weights):
    weights=np.asarray(weights,float)
    if weights.ndim==1:weights=weights.reshape(1,-1)
    if len(x)!=weights.shape[1] or len(y)!=weights.shape[1] or np.min(weights)<0:
        raise ValueError("invalid weights")
    a=_weighted_rank(x,weights);b=_weighted_rank(y,weights)
    n=weights.sum(axis=1)
    ma=np.divide((a*weights).sum(axis=1),n,out=np.zeros_like(n),where=n>0)
    mb=np.divide((b*weights).sum(axis=1),n,out=np.zeros_like(n),where=n>0)
    a=a-ma[:,None];b=b-mb[:,None]
    cov=np.sum(weights*a*b,axis=1)
    den=np.sqrt(np.sum(weights*a*a,axis=1)*np.sum(weights*b*b,axis=1))
    return np.divide(cov,den,out=np.full_like(cov,np.nan),where=den>0)


def _bootstrap_summary(obs,boot):
    boot=np.asarray(boot,float);boot=boot[np.isfinite(boot)]
    if not np.isfinite(obs) or not len(boot):
        return dict(ci_low=np.nan,ci_high=np.nan,p_boot_centered=np.nan,valid_boot=0)
    return dict(ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
        p_boot_centered=float((1+np.count_nonzero(np.abs(boot-obs)>=abs(obs)))/(len(boot)+1)),
        valid_boot=len(boot))


def holm(df,groups):
    df=df.copy();df["p_holm"]=np.nan
    for _,g in df.groupby(groups,dropna=False):
        valid=g[g.p_boot_centered.notna()].p_boot_centered.sort_values()
        if not len(valid):continue
        adjusted=np.minimum(1.,np.maximum.accumulate((len(valid)-np.arange(len(valid)))*valid.to_numpy()))
        df.loc[valid.index,"p_holm"]=adjusted
    return df


def correlations(panel):
    rows=[]
    for metric in METRICS:
        for target in OUTCOMES:
            g=panel[["date",metric,target]].replace([np.inf,-np.inf],np.nan).dropna()
            x=g[metric].to_numpy();y=g[target].to_numpy()
            counts,idx,dates=_date_weights(g.date)
            boot_weights=counts[:,idx]
            rho=float(weighted_spearman(x,y,np.ones(len(g)))[0])
            boot=weighted_spearman(x,y,boot_weights)
            rows.append(dict(method="pooled_spearman",information_metric=metric,target=target,
                             n=len(g),dates=len(dates),estimate=rho,**_bootstrap_summary(rho,boot)))
            # Equal-weight average daily cross-sectional Spearman, excluding days
            # with fewer than 3 valid assets or zero signal/outcome variation.
            by=[]
            for date in dates:
                a=g[g.date==date]
                rr=float(weighted_spearman(a[metric],a[target],np.ones(len(a)))[0]) if len(a)>=3 else np.nan
                by.append(rr)
            by=np.array(by);keep=np.isfinite(by)
            mean=float(by[keep].mean()) if keep.any() else np.nan
            w=counts[:,keep];den=w.sum(axis=1)
            boot=np.divide(w@by[keep],den,out=np.full(len(den),np.nan),where=den>0)
            rows.append(dict(method="mean_date_cross_sectional_spearman",information_metric=metric,target=target,
                             n=int(g[g.date.isin(dates[keep])].shape[0]),dates=int(keep.sum()),estimate=mean,
                             **_bootstrap_summary(mean,boot)))
    # One Holm family across the eight signals, outcomes and pooled/cross-sectional analyses.
    f=pd.DataFrame(rows);f["hypothesis_family"]="all_correlation_tests"
    return holm(f,["hypothesis_family"])


def ridge_train_predict(X,y,x,alpha=RIDGE):
    """Training-only centering/scaling, unpenalized intercept, fixed ridge."""
    X=np.asarray(X,float);y=np.asarray(y,float);x=np.asarray(x,float)
    if not np.isfinite(alpha) or alpha<=0:raise ValueError("ridge alpha must be positive")
    if X.ndim!=2 or x.ndim!=2 or X.shape[1]!=x.shape[1] or len(y)!=len(X):
        raise ValueError("shape mismatch")
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("nonfinite model input")
    mean=X.mean(axis=0);sd=X.std(axis=0);sd=np.where(sd>1e-12,sd,1.)
    Z=(X-mean)/sd;center=y.mean()
    coef=np.linalg.solve(Z.T@Z+alpha*np.eye(Z.shape[1]), Z.T@(y-center))
    return center+(x-mean)/sd@coef


def prior_matured(panel,test_date):
    d=pd.Timestamp(test_date)
    # Strict inequality is conservative even when prior expiry == current close.
    return panel[(pd.to_datetime(panel.date)<d)&(pd.to_datetime(panel.expiry)<d)].copy()


def rolling_predictions(panel,min_dates=MIN_TRAIN_DATES,min_rows=MIN_TRAIN_ROWS):
    rows=[]; skips=[]
    for date,current in panel.groupby("date",sort=True):
        prior=prior_matured(panel,date)
        for metric in METRICS:
            features=list(BASE_FEATURES)+[metric]
            for target in OUTCOMES:
                train=prior.replace([np.inf,-np.inf],np.nan).dropna(subset=features+[target])
                test=current.replace([np.inf,-np.inf],np.nan).dropna(subset=features+[target])
                nd=train.date.nunique()
                if nd<min_dates or len(train)<min_rows or not len(test):
                    skips.append(dict(date=date,information_metric=metric,target=target,train_rows=len(train),
                         train_dates=nd,reason="insufficient_strictly_matured_history"))
                    continue
                yy=train[target].to_numpy()
                base=ridge_train_predict(train[list(BASE_FEATURES)],yy,test[list(BASE_FEATURES)])
                plus=ridge_train_predict(train[features],yy,test[features])
                individual=np.column_stack([ridge_train_predict(train[[k]],yy,test[[k]]) for k in BASE_FEATURES])
                if target!="garch_rv_signed_error":
                    base=np.maximum(0.,base);plus=np.maximum(0.,plus);individual=np.maximum(0.,individual)
                for a,b,c,u in zip(test.itertuples(index=False),base,plus,individual):
                    actual=float(getattr(a,target))
                    direct=(a.garch_path_vol_ann if target=="future_rv_ann" else
                            0. if target in ("garch_rv_signed_error","garch_rv_abs_error") else np.nan)
                    rows.append(dict(date=date,ticker=a.ticker,expiry=a.expiry,information_metric=metric,target=target,
                        train_rows=len(train),train_dates=nd,train_last_expiry=str(train.expiry.max()),
                        actual=actual,base_prediction=b,augmented_prediction=c,direct_reference=direct,
                        garch_only_prediction=u[0],cvar_only_prediction=u[1],trailing_only_prediction=u[2],
                        direct_trailing_reference=a.trailing_rv63_ann if target=="future_rv_ann" else np.nan,
                        base_squared_error=(b-actual)**2,augmented_squared_error=(c-actual)**2,
                        base_abs_error=abs(b-actual),augmented_abs_error=abs(c-actual)))
    return pd.DataFrame(rows),pd.DataFrame(skips)


def summarize_incremental(predictions):
    rows=[]
    if not predictions.empty:
        for (metric,target),g in predictions.groupby(["information_metric","target"]):
            # Paired MSE difference, lower is better; date-block retains all tickers.
            delta=g.augmented_squared_error-g.base_squared_error
            d=pd.DataFrame({"date":g.date,"delta":delta}).groupby("date").delta.agg(["sum","size"])
            L=len(d); estimate=float(delta.mean())
            if L>=2:
                counts,_,_=_date_weights(d.index)
                boot=counts@d["sum"].to_numpy()/(counts@d["size"].to_numpy())
                ci=_bootstrap_summary(estimate,boot)
            else:
                ci=_bootstrap_summary(estimate,[])
            base_rmse=float(np.sqrt(g.base_squared_error.mean()))
            aug_rmse=float(np.sqrt(g.augmented_squared_error.mean()))
            direct=(g.direct_reference-g.actual)**2
            rows.append(dict(method="strictly_matured_rolling_ridge",information_metric=metric,target=target,
                n=len(g),dates=L,estimate=estimate,base_rmse=base_rmse,augmented_rmse=aug_rmse,
                delta_rmse=aug_rmse-base_rmse,direct_rmse=float(np.sqrt(direct.mean())) if direct.notna().any() else np.nan,
                base_mae=float(g.base_abs_error.mean()),augmented_mae=float(g.augmented_abs_error.mean()),
                garch_only_rmse=float(np.sqrt(np.mean((g.garch_only_prediction-g.actual)**2))),
                cvar_only_rmse=float(np.sqrt(np.mean((g.cvar_only_prediction-g.actual)**2))),
                trailing_only_rmse=float(np.sqrt(np.mean((g.trailing_only_prediction-g.actual)**2))),
                direct_trailing_rmse=float(np.sqrt(((g.direct_trailing_reference-g.actual)**2).mean())),
                **ci))
    f=pd.DataFrame(rows)
    if f.empty:return f
    f["hypothesis_family"]="all_incremental_MSE_tests"
    return holm(f,["hypothesis_family"])


def main(source=Path("research_results_stage4"),destination=Path("research_results_stage6")):
    source,destination=Path(source),Path(destination)
    if source.resolve()==destination.resolve():raise ValueError("output must be a separate stage")
    destination.mkdir(parents=True,exist_ok=True)
    panel,failures=load_observations(source)
    panel.to_csv(destination/"information_predictive_observations.csv",index=False)
    failures.to_csv(destination/"information_predictive_missing.csv",index=False)
    if panel.empty:raise RuntimeError("no verified observations")
    corr=correlations(panel)
    pred,skips=rolling_predictions(panel)
    inc=summarize_incremental(pred)
    pred.to_csv(destination/"information_predictive_walkforward_detail.csv",index=False)
    skips.to_csv(destination/"information_predictive_warmup.csv",index=False)
    scores=pd.concat([corr,inc],ignore_index=True,sort=False)
    scores.to_csv(destination/"information_predictive_scores.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    for a,x,y in [(ax[0,0],"cg_kl_quantile","future_rv_ann"),
                  (ax[0,1],"macro_kernel_down","future_terminal_down_loss"),
                  (ax[1,0],"cg_kl_quantile","garch_rv_abs_error"),
                  (ax[1,1],"macro_kernel_down","garch_rv_abs_error")]:
        for ticker,g in panel.groupby("ticker"):
            a.scatter(g[x],100*g[y],s=25,alpha=.8,label=ticker)
        a.set_xlabel(x);a.set_ylabel("Percent "+y)
    ax[0,0].legend(fontsize=7,ncol=2)
    fig.suptitle("Exp73: option information versus realized risk (reused historical pilot)")
    fig.tight_layout();fig.savefig(destination/"information_vs_future_risk.png",dpi=150);plt.close(fig)
    notes=(
        "# Exp73: information versus future risk\n\n"
        "All observations are accepted hard-Q Stage4 cached rows, exact expiry path; no ineligible Q imputation. "
        "Realized path volatility is annualized root quadratic variation of total-return adjusted-close daily log returns "
        "(sqrt(252/D sum r²)); GARCH predicts root expected QV from the same trailing-756-day Student-t model, "
        "summing E[h]+mu² over the horizon. Cached terminal simple-price-return SD is reported separately, never substituted "
        "for realized path volatility. Terminal downside loss=max(0,-exact expiry raw price return), "
        "signed RV error=realized-predicted, absolute error=abs(signed). "
        "P CVaR is loss of worst 5% marginal price-return states, used as a predictive feature (not a forecast of unconditional loss). "
        "Seven Stage5 information metrics reused exactly; raw KL=KL(Q||P). "
        "Correlations: pooled Spearman and mean within-date Spearman (>=3 and nonconstant); "
        "moving circular blocks of 3 entire dates, 3000 resamples, centered-bootstrap approximate p and Holm family across 64 correlations. "
        "Incremental rolling ridge: base predictors GARCH path vol/P CVaR/trailing 63d annualized realized vol, "
        "plus one information signal; train only prior observations with expiry strictly before test date, minimum 3 dates/9 rows. "
         "Scaler estimated only on training rows; ridge penalty 1, fixed intercept, matched train/test samples, "
         "nonnegative forecasts clipped to zero except signed errors; no hyperparameter tuning. Single-feature GARCH, CVaR and trailing-RV controls fitted on identical cohorts, plus direct path-vol/trailing-RV forecasts where meaningful. "
        "Paired date-block MSE differences and separate Holm family across 32 incremental hypotheses. "
        "No unseen holdout: all dates reused exploratory pilot. Small time clusters, concurrent assets, "
        "dependence, American correction uncertainty, and selected Q coverage limit generalization. "
        "Intervals/p-values exploratory not definitive statistical evidence. Association is not causation, forecast improvement is not portfolio alpha.\n\n"
        f"Verified hard-Q observations {len(panel)}, dates {panel.date.nunique()}, failures {len(failures)}. "
        f"Rolling predictions {len(pred)} model-outcome-observation rows, warmup skip rows {len(skips)}.\n"
    )
    (destination/"information_predictive_notes.md").write_text(notes,encoding="utf-8")
    print("Verified hard Q:",len(panel),"dates",panel.date.nunique(),"missing",len(failures),flush=True)
    print("Path RV RMSE",float(np.sqrt(np.mean(panel.garch_rv_signed_error**2))),"trailing 63d",
          float(np.sqrt(np.mean((panel.future_rv_ann-panel.trailing_rv63_ann)**2))),flush=True)
    print(corr[corr.method.eq("pooled_spearman")][["information_metric","target","estimate","ci_low","ci_high","p_holm"]].to_string(index=False),flush=True)
    print(inc[["information_metric","target","n","dates","base_rmse","augmented_rmse","p_holm"]].to_string(index=False),flush=True)
    return panel,scores


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,default=Path("research_results_stage4"))
    a.add_argument("--destination",type=Path,default=Path("research_results_stage6"))
    args=a.parse_args();main(args.source,args.destination)

