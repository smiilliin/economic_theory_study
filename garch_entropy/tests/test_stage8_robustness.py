import numpy as np
import pandas as pd
from garch_entropy.stage8_robustness import (
    OLD7,OLD4,load_contexts,build_signal_data,date_inputs,signal_inputs,signals_shock,
    variance_shock,correlation_shock,mc_shock,frozen_ratios,solve,EQ
)

def inputs():
    close,ctx=load_contexts()
    data=build_signal_data(ctx)
    coef=pd.read_csv(OLD7/"calibration_coefficients_history.csv")
    coef=coef[coef.model.eq("R3_down_qlike")]
    hist=pd.read_csv(OLD7/"variance_calibration_history.csv")
    hist=hist[hist.model.eq("R3_down_qlike")]
    return ctx,data,coef,hist

def test_frozen_ratios_and_missing():
    ctx,data,coef,hist=inputs()
    for c in ctx:
        date=str(c["date"].date());b,m=date_inputs(data,date,coef,hist)
        assert np.isclose(b.sum(),1) and np.all(m>0)
        valid=[i for i,r in enumerate(data[date]) if r["q_available"]]
        if not valid:continue
        j=valid[0];d=signals_shock(data,date,drop=j)
        bb,mm=signal_inputs(d,date,coef,hist)
        expected=hist[(hist.date==date)&(hist.ticker==data[date][j]["ticker"])].baseline_log.iloc[0]
        assert np.isclose(mm[j],np.exp(expected))
        np.testing.assert_allclose(np.delete(mm,j),np.delete(m,j))
        assert data[date][j]["q_available"] and not d[date][j]["q_available"]

def test_psd_preserve_means_and_scale():
    _,ctx=load_contexts()
    c=ctx[0];p=c["p"];mu=p@c["R"]
    for size in (-.2,.2):
        k=variance_shock(c,size)
        np.testing.assert_allclose(k["Sigma"],(1+size)*c["Sigma"],atol=1e-12)
        np.testing.assert_allclose(p@k["R"],mu,atol=1e-12)
    k=correlation_shock(c,.3)
    np.testing.assert_allclose(k["Sigma"],.7*c["Sigma"]+.3*np.diag(np.diag(c["Sigma"])),atol=1e-12)
    np.testing.assert_allclose(p@k["R"],mu,atol=1e-12)
    assert np.linalg.eigvalsh(k["Sigma"]).min()>0

def test_fixed_vs_native_common_variance():
    _,ctx=load_contexts();c=ctx[0];x=variance_shock(c,.2)
    cur=np.r_[np.zeros(6),1.]
    for model,ex in [("B1","fixed67"),("B2","fixed67"),("M1","fixed67"),("M1","vol8")]:
        a=solve(c,model,ex,EQ,np.ones(6),cur)
        b=solve(x,model,ex,EQ,np.ones(6),cur)
        assert a[0] is not None and b[0] is not None
        if ex=="fixed67":np.testing.assert_allclose(a[0],b[0],atol=1e-6)
        else:assert np.abs(a[0]-b[0]).sum()>1e-3
