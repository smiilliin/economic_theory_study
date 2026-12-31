"""Stage8 Exp102/110: frozen risk forecast validation on existing historical data.

This program does not optimize new parameters or select models. The frozen
manifest defines the eight reported models; Stage7's R6_qlike is evaluated only
as a dependency. All scores remain retrospective on the reused pilot.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .stage7_calibration import (model_specs,build_predictions,_samples,_subset,
    paired_loss_bootstrap,holm)

OUT=Path("research_results_stage8")
OLD=Path("research_results_stage7")
SAMPLE_NAMES=("all66","hardQ44","common33")
PRIMARY="R3_down_qlike"
LOSSES=("qlike","ann_vol_sq_error","variance_sq_error","log_variance_sq_error")
INCREMENTAL=(
    ("R3_down_qlike","R1_qlike","common_scalar_unmatched_train"),
    ("R3_down_qlike","R1_matched_qlike","common_scalar_matched_train"),
    ("R7_qlike","R6_matched_qlike","nested_matched_nonoption"),
    ("R3_down_qlike","R6_matched_qlike","different_feature_nonoption_control"),
)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen(out=OUT,old=OLD):
    out,old=Path(out),Path(old)
    m=json.loads((out/"frozen_model_manifest.json").read_text(encoding="utf8"))
    hpath=out/m["input_hash_file"]
    if _hash(hpath)!=m["input_hash_manifest_sha256"]:raise ValueError("frozen hash manifest changed")
    h=pd.read_csv(hpath).set_index("path")
    for path in (old/"garch_risk_forecast_errors.csv",old/"variance_calibration_history.csv",
                 old/"realized_path_covariance_scores.csv",old/"covariance_calibration_matrices.csv",
                 Path("src/garch_entropy/stage7_calibration.py")):
        key=path.as_posix()
        if key not in h.index or _hash(path)!=h.loc[key,"sha256"]:
            raise ValueError("frozen input mismatch: "+key)
    if not m["validation_plan"]["no_param_tuning"]:raise ValueError("manifest not frozen")
    return m


def frozen_predictions(panel,manifest):
    ids=tuple(manifest["risk_forecast_baselines"])
    frozen={s["model"]:s for s in manifest["calibration_specs"]}
    live={s["model"]:s for s in model_specs(panel,include_intercept_matched=True)}
    if set(ids)!=set(frozen) or not all(json.dumps(live[k],sort_keys=True)==json.dumps(frozen[k],sort_keys=True) for k in ids):
        raise ValueError("Stage7 specs differ from frozen definitions")
    pred,coef=build_predictions(panel,include_variants=False,return_coefficients=True,model_ids=ids)
    pred=pred[pred.model.isin(ids)].copy()
    coef=coef[coef.model.isin(ids)].copy()
    pred["date"]=pd.to_datetime(pred.date)
    if not (pd.to_datetime(pred.max_train_expiry).fillna(pd.Timestamp("1900-01-01"))<pred.date).all():
        raise ValueError("maturity leakage")
    return pred,coef


def cohorts(pred,old_history):
    bas=pred[pred.model=="R0"]
    q=bas[bas.q_available]
    keys=set(zip(q.date,q.ticker))
    for m in ("R3_down_qlike","R1_matched_qlike","R6_matched_qlike","R7_qlike"):
        z=pred[(pred.model==m)&pred.learned_ready&pred.q_available]
        keys&=set(zip(z.date,z.ticker))
    old=old_history.copy();old.date=pd.to_datetime(old.date)
    old_keys=_samples(old)["common_learned"]
    if keys!=old_keys:raise ValueError("frozen common learned cohort changed")
    out=dict(all66=set(zip(bas.date,bas.ticker)),hardQ44=set(zip(q.date,q.ticker)),common33=keys)
    if tuple(map(len,out.values()))!=(66,44,33):raise ValueError("frozen sample count changed")
    return out


def marginal_audit(pred,old):
    old=old.copy();old.date=pd.to_datetime(old.date)
    rows=[]
    numeric=("V_P","RV2","multiplier","V_tilde","raw_log","baseline_log","option_increment","qlike","ann_vol_sq_error","n_train","n_train_dates")
    for model,g in pred.groupby("model"):
        ref=old[old.model==model]
        if not len(ref):
            rows.append(dict(dataset="marginal_factors",model=model,column="all",
                status="manifest_frozen_supplemental_control_not_in_stage7_cache",n=len(g),
                unmatched=np.nan,max_abs_error=np.nan,reproduced=np.nan))
            continue
        a=g.merge(ref,on=["date","ticker"],how="outer",indicator=True,suffixes=("_new","_old"),validate="one_to_one")
        gone=int((a._merge!="both").sum())
        for k in numeric:
            x,y=a[k+"_new"].to_numpy(float),a[k+"_old"].to_numpy(float)
            finite=np.isfinite(x)&np.isfinite(y)
            dx=float(np.max(abs(x[finite]-y[finite]))) if finite.any() else 0.
            ok=gone==0 and np.array_equal(np.isnan(x),np.isnan(y)) and dx<1e-9
            rows.append(dict(dataset="marginal_factors",model=model,column=k,status="compared",
                n=len(a),unmatched=gone,max_abs_error=dx,reproduced=ok))
        for k in ("fallback","learned_ready","model_ready","max_train_expiry"):
            x,y=a[k+"_new"],a[k+"_old"]
            if k=="max_train_expiry":x,y=pd.to_datetime(x).fillna(pd.Timestamp("1900-01-01")),pd.to_datetime(y).fillna(pd.Timestamp("1900-01-01"))
            else:x,y=x.astype(str).str.lower(),y.astype(str).str.lower()
            ok=gone==0 and (x==y).all()
            rows.append(dict(dataset="marginal_factors",model=model,column=k,status="compared",
                n=len(a),unmatched=gone,max_abs_error=float((x!=y).sum()),reproduced=bool(ok)))
    audit=pd.DataFrame(rows)
    if not audit.loc[audit.status=="compared","reproduced"].all():
        raise RuntimeError("frozen multiplier reproduction failed")
    return audit


def covariance_scores(pred,keys,old=OLD):
    """Same Stage7 terminal-correlation proxy for GARCH path covariance.

    For all66, replay full 6x6 exact same-expiry X'X matrices. For hardQ44 and
    common33, restrict *identical* matrices/assets per date for each model;
    these vary in dimension so report Stein/dimension alongside raw Stein.
    """
    from .stage4_historical import load_prices,SYMS
    prices=load_prices()
    close=pd.concat({t:prices[t].adj_close for t in SYMS+["SGOV"]},axis=1).dropna()
    matrices=pd.read_csv(Path(old)/"covariance_calibration_matrices.csv")
    matrices=matrices[(matrices.model=="R0")&(matrices.corr_shrink==0)]
    rows=[]
    for date,g in pred.groupby("date",sort=True):
        ds=str(date.date())
        baseline=g[g.model=="R0"].set_index("ticker").loc[SYMS]
        if baseline.expiry.nunique()!=1 or baseline.D.nunique()!=1:
            raise ValueError("noncommon expiry")
        expiry=pd.Timestamp(baseline.expiry.iloc[0])
        X=np.log(close.loc[date:expiry,SYMS]).diff().dropna().to_numpy()
        realized=X.T@X;D=len(X)
        diag_error=float(np.max(abs(np.diag(realized)-baseline.RV2.to_numpy())))
        if D!=int(baseline.D.iloc[0]) or diag_error>=1e-9:raise ValueError("realized path mismatch")
        mat=matrices[matrices.date==ds].pivot(index="asset_i",columns="asset_j",values="original").loc[SYMS,SYMS].to_numpy()
        sd=np.sqrt(np.diag(mat));C=mat/np.outer(sd,sd)
        if np.linalg.eigvalsh(C).min()<=0:raise ValueError("invalid frozen covariance proxy")
        for sample,kset in keys.items():
            names=[t for t in SYMS if (date,t) in kset]
            if not names:continue
            ind=[SYMS.index(t) for t in names]
            actual=realized[np.ix_(ind,ind)]
            corr=C[np.ix_(ind,ind)]
            lr=np.linalg.slogdet(actual)
            for m,h in g.groupby("model"):
                h=h.set_index("ticker").loc[names]
                st=np.sqrt(h.V_tilde.to_numpy());f=corr*np.outer(st,st)
                eig=np.linalg.eigvalsh(f);ld=np.linalg.slogdet(f)
                dim=len(names)
                loss=np.nan if ld[0]<=0 or lr[0]<=0 else float(np.trace(np.linalg.solve(f,actual))-lr[1]+ld[1]-dim)
                relative=float(np.linalg.norm(f-actual)/np.linalg.norm(actual))
                rows.append(dict(sample=sample,date=date,expiry=expiry,D=D,model=m,ticker="__matrix__",
                    n_assets=dim,tickers="|".join(names),stein_loss=loss,stein_per_asset=loss/dim,
                    relative_frobenius=relative,path_vol_rmse_ann=float(np.sqrt(np.mean((st-np.sqrt(np.diag(actual)))**2)*252/D)),
                    min_eig=float(eig.min()),condition=float(eig.max()/eig.min()),realized_diag_error=diag_error,
                    correlation_source="P joint terminal correlation proxy (frozen Stage7)"))
    return pd.DataFrame(rows)


def covariance_audit(cov,old=OLD):
    reference=pd.read_csv(Path(old)/"realized_path_covariance_scores.csv")
    reference=reference[reference.corr_shrink==0].copy();reference.date=pd.to_datetime(reference.date)
    rows=[]
    for model,g in cov[cov["sample"]=="all66"].groupby("model"):
        ref=reference[reference.model==model]
        if not len(ref):
            rows.append(dict(dataset="path_covariance",model=model,column="all",
                status="manifest_frozen_supplemental_control_not_in_stage7_cache",n=len(g),
                unmatched=np.nan,max_abs_error=np.nan,reproduced=np.nan))
            continue
        merged=g.merge(ref,on=["date","model"],how="outer",indicator=True,suffixes=("_new","_old"),validate="one_to_one")
        unmatched=int((merged._merge!="both").sum())
        for c in ("stein_loss","relative_frobenius","path_vol_rmse_ann","min_eig","condition","realized_diag_error"):
            a,b=merged[c+"_new"].to_numpy(float),merged[c+"_old"].to_numpy(float)
            valid=np.isfinite(a)&np.isfinite(b)
            err=float(np.max(abs(a[valid]-b[valid]))) if valid.any() else 0.
            ok=bool(unmatched==0 and np.array_equal(np.isnan(a),np.isnan(b)) and err<1e-8)
            rows.append(dict(dataset="path_covariance",model=model,column=c,status="compared",
                n=len(merged),unmatched=unmatched,max_abs_error=err,reproduced=ok))
    audit=pd.DataFrame(rows)
    if not audit.loc[audit.status=="compared","reproduced"].all():raise RuntimeError("Stage7 covariance cached reproduction mismatch")
    return audit


def risk_summary(pred,keys,cov):
    rows=[]
    for sample,key in keys.items():
        s=_subset(pred,key)
        for model,g in s.groupby("model"):
            c=cov[(cov["sample"]==sample)&(cov.model==model)]
            if len(g)!=len(key):raise ValueError("unmatched sample prediction")
            rows.append(dict(sample=sample,model=model,n=len(g),dates=g.date.nunique(),q_count=int(g.q_available.sum()),
                fallback_count=int(g.fallback.sum()),active_estimates=int(g.learned_ready.sum()),
                mean_multiplier=float(g.multiplier.mean()),QLIKE=float(g.qlike.mean()),
                annualized_volatility_RMSE=float(np.sqrt(g.ann_vol_sq_error.mean())),
                volatility_RMSE=float(np.sqrt(g.vol_sq_error.mean())),
                variance_RMSE=float(np.sqrt(g.variance_sq_error.mean())),
                log_variance_RMSE=float(np.sqrt(g.log_variance_sq_error.mean())),
                variance_MAE=float(g.variance_abs_error.mean()),mean_variance_bias=float(g.variance_bias.mean()),
                mean_ann_vol_bias=float(np.mean((np.sqrt(g.V_tilde)-np.sqrt(g.RV2))*np.sqrt(252/g.D))),
                mean_realized_forecast_ratio=float(g.realized_forecast_ratio.mean()),covariance_dates=len(c),
                covariance_dim_min=int(c.n_assets.min()),covariance_dim_max=int(c.n_assets.max()),
                stein_loss=float(c.stein_loss.mean()),stein_per_asset=float(c.stein_per_asset.mean()),
                relative_frobenius=float(c.relative_frobenius.mean())))
    return pd.DataFrame(rows)


def train_match(a,b):
    c=a[["date","ticker","n_train","n_train_dates","max_train_expiry"]].merge(
        b[["date","ticker","n_train","n_train_dates","max_train_expiry"]],on=["date","ticker"],suffixes=("_a","_b"),validate="one_to_one")
    if len(c)!=len(a) or len(c)!=len(b):raise ValueError("unmatched training audit sample")
    x,y=pd.to_datetime(c.max_train_expiry_a).fillna(pd.Timestamp("1900-01-01")),pd.to_datetime(c.max_train_expiry_b).fillna(pd.Timestamp("1900-01-01"))
    return bool((c.n_train_a==c.n_train_b).all() and (c.n_train_dates_a==c.n_train_dates_b).all() and (x==y).all())


def paired_tables(pred,keys,cov,manifest):
    """Date-level paired comparisons with frozen seed and separate Holm families."""
    stats=manifest["stats"]
    seed=int(stats["bootstrap_seed"]);nboot=int(stats["replicates"]);blocks=stats["block_dates"]
    rows=[]
    for sample,key in keys.items():
        sub=_subset(pred,key)
        models={m:g for m,g in sub.groupby("model")}
        C={m:g for m,g in cov[cov["sample"]==sample].groupby("model")}
        comparisons=[(m,"R0","frozen_vs_original", "original") for m in models if m!="R0"]
        comparisons += [(m,r,"frozen_incremental",typ) for m,r,typ in INCREMENTAL]
        for model,ref,family,kind in comparisons:
            a,b=models[model],models[ref]
            same=train_match(a,b)
            if sample=="common33" and kind in ("common_scalar_matched_train","nested_matched_nonoption") and not same:
                raise ValueError("common learned training counts/dates changed")
            for loss in LOSSES:
                for block in blocks:
                    boot=paired_loss_bootstrap(a,b,loss,block=block,n_boot=nboot,seed=seed)
                    rows.append(dict(sample=sample,model=model,reference=ref,comparison=kind,
                        family="marginal_"+family,loss=loss,block=block,replicates=nboot,seed=seed,
                        same_training_counts_dates=same,mean_model_loss=float(a[loss].mean()),
                        mean_reference_loss=float(b[loss].mean()),**boot))
            aa,bb=C[model],C[ref]
            if set(aa.date)!=set(bb.date) or not (aa.sort_values("date").tickers.to_numpy()==bb.sort_values("date").tickers.to_numpy()).all():
                raise ValueError("unmatched covariance sample")
            for loss in ("stein_loss","stein_per_asset","relative_frobenius"):
                for block in blocks:
                    boot=paired_loss_bootstrap(aa,bb,loss,block=block,n_boot=nboot,seed=seed)
                    rows.append(dict(sample=sample,model=model,reference=ref,comparison=kind,
                        family="covariance_"+family,loss=loss,block=block,replicates=nboot,seed=seed,
                        same_training_counts_dates=same,mean_model_loss=float(aa[loss].mean()),
                        mean_reference_loss=float(bb[loss].mean()),**boot))
    d=pd.DataFrame(rows)
    # Families are predeclared marginal/covariance, original/incremental,
    # evaluation cohort, loss and block length; block3 is primary, no retuning.
    return holm(d,["family","sample","loss","block"])


def run(out=OUT,old=OLD):
    out,old=Path(out),Path(old)
    manifest=verify_frozen(out,old)
    panel=pd.read_csv(old/"garch_risk_forecast_errors.csv")
    previous=pd.read_csv(old/"variance_calibration_history.csv",low_memory=False)
    pred,coef=frozen_predictions(panel,manifest)
    keys=cohorts(pred,previous)
    audit=marginal_audit(pred,previous)
    cov=covariance_scores(pred,keys,old)
    audit=pd.concat([audit,covariance_audit(cov,old)],ignore_index=True)
    summary=risk_summary(pred,keys,cov)
    paired=paired_tables(pred,keys,cov,manifest)
    inc=paired[paired.family.str.endswith("frozen_incremental")].copy()
    pred.to_csv(out/"forecast_prediction_history.csv",index=False)
    coef.to_csv(out/"forecast_coefficients_history.csv",index=False)
    audit.to_csv(out/"forecast_reproduction_audit.csv",index=False)
    cov.to_csv(out/"forecast_path_covariance_validation.csv",index=False)
    summary.to_csv(out/"risk_forecast_validation.csv",index=False)
    paired.to_csv(out/"forecast_paired_bootstrap.csv",index=False)
    inc.to_csv(out/"forecast_incremental_validation.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=list(manifest["risk_forecast_baselines"])
    fig,ax=plt.subplots(2,3,figsize=(16,9))
    for j,sample in enumerate(SAMPLE_NAMES):
        g=summary[summary["sample"]==sample].set_index("model").reindex(labels)
        ax[0,j].barh(labels,g.QLIKE,color="#547aa5");ax[0,j].invert_yaxis();ax[0,j].set_title(sample+" QLIKE")
        ax[1,j].barh(labels,100*g.annualized_volatility_RMSE,color="#c09257");ax[1,j].invert_yaxis();ax[1,j].set_title(sample+" annualized vol RMSE (pp)")
    fig.suptitle("Exp102: frozen risk forecast validation (reused historical sample)")
    fig.tight_layout();fig.savefig(out/"risk_forecast_loss_comparison.png",dpi=150);plt.close(fig)
    d=inc[(inc["sample"]=="common33")&(inc.block==3)&(inc.loss=="qlike")]
    fig,ax=plt.subplots(figsize=(10,5))
    labels=[f"{m} − {r}" for m,r in zip(d.model,d.reference)]
    y=np.arange(len(d))
    ax.errorbar(d.delta,y,xerr=np.vstack([d.delta-d.ci_low,d.ci_high-d.delta]),marker="o",ls="none",capsize=4)
    ax.axvline(0,ls="--",c="grey");ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel("QLIKE paired mean difference (lower favors first model)")
    ax.set_title("Exp110: common33 paired date-block estimates, exploratory")
    fig.tight_layout();fig.savefig(out/"forecast_incremental_qlike.png",dpi=150);plt.close(fig)
    notes=(
        "# Exp102/110: frozen risk forecast validation\n\n"
        "Only the eight manifest-defined calibration models. Stage7 code and cached inputs hash-verified; "
        "same walk-forward fitting, maturity < observation date, fixed warmup, feature scaling, fallback and ridge. "
        "R1_matched and R1_matched_qlike are manifest-frozen supplemental controls on the hard-Q training mask; "
        "not previously emitted in Stage7. They have no option feature; missing-Q fallback is the original nonmatched scalar. "
        "R6_qlike is the existing required dependency for R7/R6_matched fallback, not a newly selected evaluation model. "
        "Actual losses scored after predictions using Stage7 same-expiry path variance and epsilon 1e-12. "
        "all66 and hardQ44 include exact frozen missingness/warmup fallback; common33 is exact prior Stage7 common learned cohort, "
        "all required models active, same matched outcomes. Variance bias uses predicted-realized. "
        "Matched intercept and R3 train-mask counts and expiry verified on common sample; R7 and matched non-option controls same training count/dates. "
        "Covariance evaluation uses same Stage7 terminal-correlation proxy with path marginal V_tilde and exact expiry X'X. "
        "Full six-asset all66 reproduces Stage7 cached Stein/Frobenius scores. hardQ44/common33 are identical variable-dimensional "
        "submatrices for all models per date; report per-asset Stein alongside raw Stein (raw means not comparable across sample dimension). "
        "No correlation retuning, alternative covariance estimates, or parameter optimization. "
        "4000 paired circular date blocks, frozen seed, lengths 1/2/3/4 with 3 primary. Holm families marginal/covariance × "
        "original/incremental × sample × loss × block, centered bootstrap approximate p-values. "
        "Reused small sample, no independent validation, no extrapolation or significance claims from a favorable subset. "
        "Forecast accuracy independently reported from portfolio performance.\n"
    )
    (out/"forecast_validation_methodology.md").write_text(notes,encoding="utf8")
    print("Forecast audit",len(audit[audit.status=="compared"]),"comparisons",int(audit.loc[audit.status=="compared","reproduced"].sum()),"pass",flush=True)
    print(summary[["sample","model","n","QLIKE","annualized_volatility_RMSE","stein_loss","relative_frobenius"]].to_string(index=False),flush=True)
    print(inc[(inc.block==3)&(inc.loss=="qlike")][["sample","model","reference","n","delta","ci_low","ci_high","p_holm","same_training_counts_dates"]].to_string(index=False),flush=True)
    return summary,inc,audit


if __name__=="__main__":run()

