"""Daily current-chain collection + research analysis, no brokerage.
Default scheduler guard: regular NYSE trading session, one snapshot/session.
Never recreates a missed observation from later quotes.
"""
from pathlib import Path
import argparse
from datetime import datetime,timezone
import pandas as pd
from .stage3_data import BDAY,collect_snapshot
from .stage3_analysis import analyze
from .stage3_prospective import completed_snapshots,lock_cohort,forecast_eval,portfolio_eval

def guard(root,now):
    local=pd.Timestamp(now).tz_convert("America/New_York");day=local.tz_localize(None).normalize()
    if not BDAY.is_on_offset(day):return "market_holiday_or_weekend"
    if (local.hour*60+local.minute)<9*60+45 or (local.hour*60+local.minute)>15*60+45:return "outside_collection_window"
    for _,md in completed_snapshots(root):
        t=pd.Timestamp(md["observed_at_utc"]).tz_convert("America/New_York")
        if t.date()==day.date() and 9*60+45<=t.hour*60+t.minute<=15*60+45:
            return "already_captured_session"
    return "capture"

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,default=Path("research_results_stage3"));a.add_argument("--dry-run",action="store_true");a.add_argument("--force",action="store_true")
    x=a.parse_args();now=datetime.now(timezone.utc)
    mode=guard(x.root,now)
    print(now.isoformat(),"guard",mode,flush=True)
    if x.dry_run:return
    if mode!="capture" and not x.force:return
    snap=collect_snapshot(x.root)
    analyze(snap,x.root)
    lock_cohort(snap,x.root)
    forecast_eval(x.root);portfolio_eval(x.root)
if __name__=="__main__":main()

