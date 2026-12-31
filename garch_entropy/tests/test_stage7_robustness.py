import numpy as np
from garch_entropy.stage7_robustness import panel,standardize,shock,fit_predict,loss_metrics
from garch_entropy.stage7_allocate import allocate,covariance_calibrate
from garch_entropy.stage6_sensitivity import contexts,covariance,safe,EW

def test_actual_panel_and_masks():
    df=panel();raw=df.down_prob_diff.to_numpy(float);d=df.date.to_numpy();t=df.ticker.to_numpy()
    z=standardize(raw,d,df.expiry.to_numpy())
    assert len(df)==66 and df.hard_q.sum()==44 and np.isfinite(z).sum()>0
    for k in ("permutation","matched_noise","past_random"):
        x=shock(raw,d,t,k,9700);y=shock(raw,d,t,k,9700)
        np.testing.assert_array_equal(x,y)
        expected=np.isfinite(raw)
        if k=="past_random":expected=expected&(d>d.min())
        np.testing.assert_array_equal(np.isfinite(x),expected)
        if k!="past_random":
            for date in set(d):
                a=raw[(d==date)&np.isfinite(raw)];b=x[(d==date)&np.isfinite(x)]
                np.testing.assert_allclose([a.mean(),a.std()],[b.mean(),b.std()],atol=1e-12)

def test_mature_training_guard():
    df=panel();raw=df.down_prob_diff.to_numpy(float);d=df.date.to_numpy();e=df.expiry.to_numpy()
    test=d[33];a=fit_predict(df,raw,"R3_learned")[0]
    changed=df.copy();changed.loc[e>=test,"rv"]*=100
    b=fit_predict(changed,raw,"R3_learned")[0]
    np.testing.assert_allclose(a[d<=test],b[d<=test],atol=1e-12)
    raw2=raw.copy();raw2[d>test]+=.2
    c=fit_predict(df,raw2,"R2_fixed")[0]
    np.testing.assert_allclose(c[d<=test],fit_predict(df,raw,"R2_fixed")[0][d<=test],atol=1e-12)

def test_shared_allocation_parity_and_scale():
    date,H,R,_,_,_,_=next(contexts())
    m=np.array([.8,1.2,.9,1.5,.7,1.1]);p=np.full(len(R),1/len(R))
    C=covariance(R);CC=covariance_calibrate(C,m)
    assert np.linalg.eigvalsh(CC).min()>=0
    a=6/7;current=np.r_[a*EW,1-a]
    for op,kind in [("MinVar","A2"),("UniformRP","A4")]:
        w,_,err=safe(CC,EW,op,a,current)
        assert w is not None,err
        w1,_=allocate(R,p,m,kind,exposure=a,horizon=H)
        w2,_=allocate(R,p,m*1.2,kind,exposure=a,horizon=H)
        np.testing.assert_allclose(w,w1,atol=1e-6)
        np.testing.assert_allclose(w1,w2,atol=1e-6)
