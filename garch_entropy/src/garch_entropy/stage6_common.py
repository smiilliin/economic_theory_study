"""Immutable local Stage4/5 inputs, exact P scenario reconstruction."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .stage4_historical import ROOT,OUT as STAGE4,PRICE,HIST,SYMS,load_prices,scheduled_prices
from .stage5_common import hash_inputs as old_hash_inputs,ASSETS
from .stage3_physical import joint_marginal_scenarios
OUT=Path('research_results_stage6')
OLD5=Path('research_results_stage5')
def setup():
    OUT.mkdir(exist_ok=True);(OUT/'.gitignore').write_text('*\n!.gitignore\n')
def manifest():
    prior=old_hash_inputs()
    files=list(OLD5.rglob('*'))+list(Path('src/garch_entropy').glob('stage5*.py'))+list(Path('tests').glob('test_stage5*.py'))+[Path('STAGE5_README.md')]
    rows=[]
    for x in sorted(set(files)):
        if x.is_file():
            rows.append(dict(path=x.as_posix(),bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()))
    return pd.concat([prior,pd.DataFrame(rows)],ignore_index=True).sort_values('path').reset_index(drop=True)
def load_contexts():
    prices=load_prices();d=pd.read_csv(STAGE4/'calibration.csv');dates=scheduled_prices(prices)
    close=pd.concat({t:prices[t].adj_close for t in ASSETS},axis=1).dropna()[ASSETS]
    contexts=[]
    for i,date in enumerate(dates[:-1]):
        dt=str(date.date());g=d[d.date==dt].set_index('ticker')
        if not set(SYMS)<=set(g.index):raise ValueError('missing planned cohort')
        D=int(g.D.iloc[0]); h=np.log(close.loc[:date,SYMS]).diff().dropna().tail(756).to_numpy()
        cash=float(np.expm1(np.log(close.loc[:date,'SGOV']).diff().dropna().tail(63).mean()*D))
        folder=STAGE4/'distributions'/dt
        fs=[pd.read_csv(folder/f'{t}.csv') for t in SYMS]
        factors=[np.exp(float(g.loc[t,'dividend_yield_proxy'])*float(g.loc[t,'T'])) for t in SYMS]
        m=[(f.state.to_numpy()*a,f.P.to_numpy()) for f,a in zip(fs,factors)]
        R,p,_=joint_marginal_scenarios(m,h,horizon=D,paths=4096,seed=702,cash_return=cash)
        X=R[:,:6];xc=X-p@X;S=(xc*p[:,None]).T@xc
        assert np.linalg.eigvalsh(S).min()>-1e-12
        contexts.append(dict(date=date,execution=close.index[close.index>date][0],end=close.index[close.index>dates[i+1]][0],D=D,folder=folder,R=R,p=p,Sigma=S,h=h,coverage=sum('Q' in f for f in fs),frames=fs,scenarios={'P':(R,p)}))
    return close,contexts
if __name__=='__main__':
    setup();manifest().to_csv(OUT/'input_manifest.csv',index=False)
    close,c=load_contexts();print('dates',len(c),'Q coverage',sum(x['coverage'] for x in c),'days',sum(len(close.loc[x['execution']:x['end']])-1 for x in c))
