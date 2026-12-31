"""Immutable research forecast/cohort ledger and evaluation of matured observations.
No orders; 'committed' means an ex-ante hypothetical allocation saved to disk.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json
import numpy as np
import pandas as pd
from .stage3_analysis import parse_price
from .stage3_data import BDAY
from .stage3_fusion import score_matured_forecast
from .stage3_portfolio import evaluate_prospective,summarize_matured

def completed_snapshots(root):
    snapshots=[]
    for f in (root/"snapshots").glob("*/metadata.json"):
        try:
            md=json.loads(f.read_text(encoding="utf8"))
            if md.get("completed_at_utc"):snapshots.append((f.parent,md))
        except (ValueError,OSError):continue
    return sorted(snapshots,key=lambda x:x[0].name)

def forecast_eval(root):
    snapshots=completed_snapshots(root)
    rows=[]
    latest={}
    for snap,md in snapshots:
        for f in (snap/"prices").glob("*.csv"):
            if f.stem.endswith("_raw"):continue
            try:
                d=parse_price(f);latest[f.stem]=(d,md["completed_at_utc"])
            except Exception:continue
    for snap,md in snapshots:
        f=snap/"analysis"/"forecast_ledger.csv"
        if not f.exists():continue
        manifest_path=f.parent/"forecast_manifest.json"
        manifest=json.loads(manifest_path.read_text(encoding="utf8")) if manifest_path.exists() else {}
        if manifest.get("ledger_sha256")!=hashlib.sha256(f.read_bytes()).hexdigest():continue
        for _,r in pd.read_csv(f).iterrows():
            obj=dict(snapshot_id=snap.name,ticker=r.ticker,expiry=r.expiry,forecast=r.column,
                     observed_at_utc=r.observed_at_utc,prediction_locked_utc=r.prediction_locked_utc)
            try:
                pth=(root/r.distribution_file).resolve()
                if not pth.is_relative_to(root.resolve()):raise ValueError("Outside research directory")
                if manifest["files"].get(r.distribution_file)!=hashlib.sha256(pth.read_bytes()).hexdigest():raise ValueError("Frozen distribution hash mismatch")
                if r.ticker not in latest:raise ValueError("No later price observation")
                prices,observed=latest[r.ticker]
                end=pd.Timestamp(r.expiry);start=pd.Timestamp(r.asof_date)
                endts=(end+pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
                cutoff=pd.Timestamp(observed)
                if end not in prices.index or cutoff<endts:
                    obj["status"]="pending_future_expiry";rows.append(obj);continue
                # Exclude standard-contract price scoring through splits rather
                # than mix pre/post corporate-action units for option price forecasts.
                interval=prices[(prices.index>start)&(prices.index<=end)]
                if "stock_splits" in interval and (pd.to_numeric(interval.stock_splits,errors="coerce").fillna(0)!=0).any():
                    obj["status"]="blocked_corporate_action";rows.append(obj);continue
                actual=float(prices.loc[end,"close"])/float(r.spot)-1
                dist=pd.read_csv(pth);s=dist.state.to_numpy();mass=dist[r.column].to_numpy()
                lg=np.log(s);edges=np.exp(np.r_[lg[0]-(lg[1]-lg[0])/2,(lg[:-1]+lg[1:])/2,lg[-1]+(lg[-1]-lg[-2])/2])-1
                # PIT randomized deterministically by forecast identifier;
                # observed return comes only from later actual price source.
                seed=int(hashlib.sha256(f"{snap.name}/{r.ticker}/{r.expiry}/{r.column}".encode()).hexdigest()[:8],16)
                scores=score_matured_forecast(s-1,mass,actual,forecast_at=r.prediction_locked_utc,
                     maturity_at=endts,observed_at=observed,as_of=observed,
                     pit_u=np.random.default_rng(seed).random(),bin_edges=edges)
                obj.update(scores,status="matured",actual_return=actual,realized_price_date=str(end.date()))
            except Exception as exc:obj.update(status="blocked",reason=str(exc))
            rows.append(obj)
    out=pd.DataFrame(rows) if rows else pd.DataFrame(columns=["snapshot_id","ticker","expiry","forecast","status"])
    out.to_csv(root/"forecast_evaluation.csv",index=False)
    return out

def lock_cohort(snapshot,root):
    """Freeze an unexecuted virtual plan before its next eligible close.
    One independent cohort per horizon until its target date, no overlapping
    repeated compounding. Initial SGOV resets mean wealth linkage is withheld.
    """
    folder=root/"prospective_ledger";folder.mkdir(exist_ok=True)
    now=pd.Timestamp.now(tz="UTC");local=now.tz_convert("America/New_York")
    date=local.tz_localize(None).normalize()
    meta=json.loads((snapshot/"metadata.json").read_text(encoding="utf8"))
    # Conservatively choose the next scheduled session if after 13 ET (handles
    # common early-close dates without assuming same-day 16:00 availability).
    exec_date=date if BDAY.is_on_offset(date) and local.hour<13 else date+BDAY
    for kind,src,H in [("monthly",snapshot/"analysis"/"portfolio",21),("weekly",snapshot/"analysis"/"portfolio_weekly",5)]:
        path=src/"portfolio_policy_summary.csv"
        if not path.exists():continue
        dest=folder/f"{snapshot.name}_v2_{kind}.csv"
        if dest.exists():continue
        previous=sorted(folder.glob(f"*_{kind}.csv"))
        invalid=[]
        valid=[]
        for old in previous:
            last=pd.read_csv(old)
            if len(last) and pd.Timestamp(last.as_of.iloc[0]).tzinfo is None:
                invalid.append(old)
            else:valid.append(old)
        if valid:
            last=pd.read_csv(valid[-1])
            if len(last) and exec_date<pd.Timestamp(last.target_date.iloc[0]):continue
        table=pd.read_csv(path)
        if table.empty:continue
        target=exec_date+H*BDAY
        # Use common actual option expiry if valid after execution; else P-only
        # cohort horizon. The ledger records exact planned dates.
        t=table.target_date.dropna() if "target_date" in table else pd.Series(dtype=object)
        if len(t):
            q=pd.Timestamp(t.iloc[0])
            if q>exec_date:target=q
        table["execution_date"]=str(exec_date.date());table["target_date"]=str(target.date())
        table["price_asof_date"]=table["as_of"];table["as_of"]=meta["completed_at_utc"]
        table["recorded_at"]=now.isoformat();table["committed"]=True
        table["hypothetical"]=True;table["cohort_kind"]=kind
        table.to_csv(dest,index=False)
        manifest=dict(snapshot_id=snapshot.name,cohort=kind,recorded_at=now.isoformat(),
                      sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                      interpretation="hypothetical locked target; no execution or broker connectivity")
        dest.with_suffix(".json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        for old in invalid:
            side=old.with_suffix(".json")
            if side.exists():
                prior=json.loads(side.read_text(encoding="utf8"));prior["superseded_by"]=dest.name;prior["reason"]="date-only observation field; corrected before execution close"
                side.write_text(json.dumps(prior,indent=2),encoding="utf8")

def portfolio_eval(root):
    snapshots=completed_snapshots(root);folder=root/"prospective_ledger"
    rows=[]
    if snapshots and folder.exists():
        snap,md=snapshots[-1];prices={}
        for f in (snap/"prices").glob("*.csv"):
            if f.stem.endswith("_raw"):continue
            try:prices[f.stem]=parse_price(f).adj_close
            except Exception:continue
        if prices:
            panel=pd.concat(prices,axis=1)
            for f in folder.glob("*.csv"):
                side=f.with_suffix(".json")
                if not side.exists():continue
                manifest=json.loads(side.read_text(encoding="utf8"))
                if manifest.get("superseded_by") or hashlib.sha256(f.read_bytes()).hexdigest()!=manifest.get("sha256"):continue
                l=pd.read_csv(f)
                outcome=evaluate_prospective(l,panel,as_of=pd.Timestamp.now(tz="UTC"))
                outcome["cohort_file"]=f.name
                rows.append(outcome)
    merged=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame([dict(status="blocked_no_committed_cohorts")])
    merged.to_csv(root/"portfolio_observations.csv",index=False)
    perf=summarize_matured(merged)
    perf.to_csv(root/"portfolio_realized_summary.csv",index=False)
    return merged

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,default=Path("research_results_stage3"));a.add_argument("--lock-snapshot",type=Path)
    o=a.parse_args()
    if o.lock_snapshot:lock_cohort(o.lock_snapshot,o.root)
    f=forecast_eval(o.root);p=portfolio_eval(o.root)
    print("Forecast statuses",f.status.value_counts().to_dict(),"Portfolio statuses",p.status.value_counts().to_dict())
if __name__=="__main__":main()




