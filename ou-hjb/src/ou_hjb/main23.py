"""Offline shadow-account tracking for the KMI Main9 snapshot. No broker interface."""
from dataclasses import fields, replace
from itertools import product
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from . import main9 as old, main15 as prev

BASE = prev.BASE
OUT = BASE.parent/"main23_shadow_tracking"
ASSETS = ["V","KO","LIN","KMI","TMO","BOXX"]
BANDS = [0., .1, .25, .5, 1., 2.]  # percentage points
SIZES = [1000,10000]
MINS = [0,1,5]
COSTS = [0,10]
LIMITS = dict(te=.0025, weight_rms=.005)


def sources():
    files = ["config.json","adjusted_prices.csv","value_network.pt","market_scenarios.csv",
             "daily_portfolio.csv","weekly_allocations.csv","backtest_summary.json",
             "monthly_bayesian_garch.csv"]
    return {file:hashlib.sha256((BASE/file).read_bytes()).hexdigest() for file in files}


def load():
    raw = json.loads((BASE/"config.json").read_text())
    ck = torch.load(BASE/"value_network.pt",map_location="cpu",weights_only=True)
    if json.loads(json.dumps(ck["config"])) != raw:
        raise ValueError("Main9 metadata mismatch")
    if raw["tickers"] != ASSETS[:-1] or raw["initial_weights"] != [.16]*5:
        raise ValueError("Expected KMI basket")
    cfg = old.Main9Config(**{f.name:raw[f.name] for f in fields(old.Main9Config)
                            if f.init and f.name in raw})
    cfg = replace(cfg,output_dir=OUT)
    old._validate_config(cfg)
    assert cfg.effective_cash_return == .03 and cfg.weekly_interval_days == 5
    torch.set_num_threads(cfg.torch_threads)
    net = old.engine.BoxxValueNetwork(cfg,ck["center"],ck["scale"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    px = prev.read("adjusted_prices.csv").set_index("date")
    assert list(px.columns)==ASSETS[:-1] and px.index.is_unique and px.index.is_monotonic_increasing
    r = px.pct_change(fill_method=None).dropna()
    m = prev.read("market_scenarios.csv")
    diag = prev.read("monthly_bayesian_garch.csv")
    # Verify the 252-day history ends strictly before each estimate and matches
    # saved historical means, correlations, posterior means and GARCH forecasts.
    prev.states(r,m,diag,cfg)
    tr = m[(m.date>=cfg.train_start)&(m.date<cfg.train_end)]
    mu,c = old.engine._market_arrays(tr,cfg)
    x = np.column_stack([mu,np.stack([old.engine._cov_features_np(a) for a in c])])
    np.testing.assert_array_equal(net.center.numpy(),x.mean(0).astype("float32"))
    np.testing.assert_array_equal(net.scale.numpy(),
        np.maximum(x.std(0),cfg.market_input_scale_floor).astype("float32"))
    return raw,cfg,net,r,m


def shadow(net,r,markets,cfg,split):
    if split=="validation":
        cfg = replace(cfg,backtest_start=cfg.train_end)
        r = r[r.index<cfg.validation_end]
        markets = markets[markets.date<cfg.validation_end]
    result = old._backtest(net,r,markets,cfg)
    d,w = result["daily"],result["weekly"]
    calendar(d.date,w.date)
    assert np.allclose(d.filter(regex="^weight_").sum(axis=1),1,atol=1e-12,rtol=0)
    if split=="test":
        ref = prev.read("daily_portfolio.csv")
        weekly = prev.read("weekly_allocations.csv")
        for col in d.columns:
            np.testing.assert_array_equal(d[col],ref[col])
        for col in w.columns:
            np.testing.assert_array_equal(w[col],weekly[col])
        assert len(w)==446 and len(d)==2007
    else:
        assert set(d.date.dt.year)=={2018}
    d.to_csv(OUT/f"{split}_shadow.csv",index=False)
    w.to_csv(OUT/f"{split}_decisions.csv",index=False)
    return d,w


def calendar(dates,decisions):
    dates,decisions = pd.DatetimeIndex(dates),pd.DatetimeIndex(decisions)
    if not dates.is_unique or not dates.is_monotonic_increasing or not decisions.is_unique:
        raise ValueError("Duplicate or unordered session")
    due = dates[pd.Series(dates).groupby(dates.to_period("M")).cumcount().values%5==0]
    if not due.equals(decisions):
        raise ValueError("Unexpected review schedule")


def settle(positions,targets,band,minimum,rate):
    """Rows are separate USD ledgers. Columns are six securities then free cash.
    Inputs band, minimum and rate have shape (accounts,1). No pending signals.
    """
    nav = positions.sum(1,keepdims=True)
    held = positions[:,:-1]
    delta = targets*nav-held
    # Strict outside-band, ignoring round-off dust below 1e-12 of NAV.
    eligible = (abs(delta)>(band+1e-12)*nav) & (abs(delta)>=minimum)
    sell = np.where(eligible,np.minimum(held,(-delta).clip(min=0)),0.)
    funds = positions[:, -1:]+sell.sum(1,keepdims=True)*(1-rate)
    requested = np.where(eligible,delta.clip(min=0),0.)
    factor = np.minimum(1.,funds/((1+rate)*requested.sum(1,keepdims=True)).clip(min=1e-30))
    buy = requested*factor
    # Reject subminimum fills after scaling. Keep any released funds in cash.
    buy = np.where((buy>=minimum)&(buy>nav*1e-12),buy,0.)
    cash = funds-buy.sum(1,keepdims=True)*(1+rate)
    trades = buy-sell
    fees = abs(trades).sum(1,keepdims=True)*rate
    post = np.column_stack([held+trades,cash.clip(min=0)])
    if cash.min() < -1e-8 or post.min() < -1e-9 or abs(post.sum(1,keepdims=True)+fees-nav).max()>1e-7:
        raise ArithmeticError("Settlement is not self financing")
    return post,trades,fees[:,0]


def scenarios():
    cases = list(product(["track","direct"],SIZES,MINS,COSTS,BANDS))
    cases.extend(("hold",size,0,bp,0.) for size,bp in product(SIZES,COSTS))
    return pd.DataFrame(cases,columns=["method","size","minimum","bp","band_pp"])


def direct(net,weights,t,market,cfg):
    count = len(weights)
    mu,c = market
    dt = cfg.weekly_interval_days/252
    ctrl = net.policy(torch.full((count,),float(t),dtype=torch.float32),
        torch.tensor(weights,dtype=torch.float32),
        torch.tensor(mu,dtype=torch.float32).expand(count,-1),
        torch.tensor(c,dtype=torch.float32).expand(count,-1,-1),cfg).numpy()
    y = np.stack([old._simplex_projection(a) for a in weights+dt*ctrl.astype(float)])
    return np.column_stack([y,(1-y.sum(1)).clip(min=0)])


def simulate(net,cfg,markets,d,w,split):
    cases = scenarios()
    size = cases["size"].values
    band = cases[["band_pp"]].values/100
    minimum = cases[["minimum"]].values
    rate = cases[["bp"]].values/10000
    direct_ix = cases.method.values=="direct"
    hold = cases.method.values=="hold"
    positions = size[:,None]*np.array([.16]*5+[.2,0.])
    weights = np.empty((len(d),len(cases),7))
    nav = np.empty((len(d),len(cases)))
    fees = np.zeros_like(nav)
    turns = np.zeros_like(nav)
    risky = np.zeros_like(nav)
    trades = np.zeros((len(w),len(cases),6))
    ref = d[["weight_"+s for s in ASSETS]].values
    multipliers = 1+d[["return_"+s for s in ASSETS]].values
    mu,cov = old.engine._market_arrays(markets,cfg)
    by_month = dict(zip(markets.date.dt.to_period("M"),zip(mu,cov)))
    j = 0
    for i,date in enumerate(d.date):
        positions[:,:6] *= multipliers[i]
        if d.weekly_policy_applied.iat[i]:
            assert w.date.iat[j]==date
            wealth = positions.sum(1,keepdims=True)
            tgt = np.tile(ref[i],(len(cases),1))
            tgt[direct_ix] = direct(net,(positions/wealth)[direct_ix,:5],w.policy_time.iat[j],
                                    by_month[date.to_period("M")],cfg)
            tgt[hold] = (positions/wealth)[hold,:6]
            positions,trades[j],fees[i] = settle(positions,tgt,band,minimum,rate)
            turns[i] = abs(trades[j]).sum(1)/wealth[:,0]
            risky[i] = abs(trades[j,:,:5]).sum(1)/wealth[:,0]
            j += 1
        nav[i] = positions.sum(1)
        weights[i] = positions/nav[i,:,None]
    assert j==len(w) and abs(weights.sum(2)-1).max()<1e-12
    track0 = (cases.method=="track")&(cases.bp==0)&(cases.minimum==0)&(cases.band_pp==0)
    reference = d.wealth.values/cfg.initial_wealth
    np.testing.assert_allclose(nav[:,track0]/size[track0],np.tile(reference[:,None],(1,2)),
                               rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(weights[:,track0,:6],np.repeat(ref[:,None,:],2,axis=1),
                               rtol=0,atol=1e-11)
    np.testing.assert_allclose(nav[:,hold]/size[hold],
        np.repeat((d.benchmark_wealth.values/cfg.initial_wealth)[:,None],hold.sum(),axis=1),rtol=1e-11)
    rets = nav/np.vstack([size,nav[:-1]])-1
    diff = weights-np.column_stack([ref,np.zeros(len(d))])[:,None,:]
    worst = abs(diff).max(axis=2)
    order_count = (abs(trades)>0).sum(2)
    for label,values in dict(orders=order_count.sum(0),days=(order_count>0).sum(0),
        fee=fees.sum(0),turnover=turns.sum(0),risky_L1=risky.sum(0),
        te=(rets-d.portfolio_return.values[:,None]).std(0,ddof=1)*np.sqrt(252),
        weight_rms=np.sqrt((worst**2).mean(0)),peak_gap=worst.max(0),
        mean_half_L1=abs(diff).sum(2).mean(0)/2,avg_idle=weights[:,:,6].mean(0),
        avg_boxx=weights[:,:,5].mean(0),final=nav[-1],
        relative_wealth=nav[-1]/size/reference[-1]-1).items():
        cases[label]=values
    for i in cases.index:
        perf = old._performance_metrics(pd.Series(rets[:,i]),size[i],nav[-1,i],cfg.effective_cash_return)
        for name in ("cagr","sharpe_ratio","maximum_drawdown","annualized_volatility"):
            cases.loc[i,name]=perf[name]
    cases.to_csv(OUT/f"{split}_metrics.csv",index_label="case")
    np.savez_compressed(OUT/f"{split}_ledgers.npz",nav=nav,weights=weights,fees=fees,
                        trades=trades,dates=d.date.values,decisions=w.date.values)
    return cases,(nav,weights,fees,trades,worst)


def select(valid):
    primary = valid[(valid.method=="track")&(valid.minimum==1)&(valid.bp==10)]
    summary = primary.groupby("band_pp").agg(te=("te","max"),weight_rms=("weight_rms","max"),
        orders=("orders","sum"),turnover=("turnover","sum"),accounts=("size","nunique"))
    ok = summary[(summary.te<=LIMITS["te"])&(summary.weight_rms<=LIMITS["weight_rms"])&
                 (summary.accounts==2)]
    return (None if ok.empty else float(ok.sort_values(["orders","turnover","weight_rms"]).index[0])),summary


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    hashes = sources()
    raw,cfg,net,r,m = load()
    config = dict(main9=raw,inputs=hashes,assets=ASSETS+["USD"],bands_pp=BANDS,minimum_usd=MINS,
                  sizes=SIZES,costs_bp=COSTS,limits=LIMITS,selection_min=1,selection_bp=10,
                  returns_first=str(r.index[0]),returns_last=str(r.index[-1]))
    (OUT/"config.json").write_text(json.dumps(config,indent=2))
    vd,vw = shadow(net,r,m,cfg,"validation")
    valid,_ = simulate(net,cfg,m[m.date<cfg.validation_end],vd,vw,"validation")
    selected,summary = select(valid)
    summary.to_csv(OUT/"selection.csv")
    (OUT/"selection.json").write_text(json.dumps(dict(band_pp=selected,limits=LIMITS)))
    print("2018",summary.to_string(),selected,flush=True)
    d,w = shadow(net,r,m,cfg,"test")
    test,(nav,weights,fees,trades,worst) = simulate(net,cfg,m,d,w,"test")
    band = selected if selected is not None else 0.
    focus = test[(test.band_pp==band)&(test.method!="hold")]
    focus.to_csv(OUT/"selected_sensitivity.csv",index_label="case")
    primary = test[(test.minimum==1)&(test.bp==10)]
    fig,axes = plt.subplots(2,2,figsize=(11,7))
    for row,size in enumerate(SIZES):
        for method in ("track","direct"):
            sub = primary[(primary["size"]==size)&(primary.method==method)]
            axes[row,0].plot(sub.band_pp,sub.orders,"o-",label=method)
            axes[row,1].plot(sub.band_pp,sub.weight_rms*100,"o-",label=method)
            idx = int(sub[sub.band_pp==band].index[0])
            ledger = pd.DataFrame(weights[:,idx],columns=ASSETS+["USD"])
            ledger.insert(0,"date",d.date)
            ledger["nav"]=nav[:,idx]
            ledger["fee"]=fees[:,idx]
            ledger["max_gap"]=worst[:,idx]
            ledger.to_csv(OUT/f"{method}_{size}_daily.csv",index=False)
            orders = pd.DataFrame(trades[:,idx],columns=ASSETS)
            orders.insert(0,"date",w.date)
            orders.to_csv(OUT/f"{method}_{size}_orders.csv",index=False)
        for ax,unit in zip(axes[row],("Orders","RMS max gap (pp)")):
            ax.set_title(f"USD {size} | {unit}")
            ax.set_xlabel("Band (pp)")
            ax.axvline(band,color="grey",ls="--")
            ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"bands.png",dpi=160)
    plt.close(fig)
    cols = "method size minimum bp band_pp cagr sharpe_ratio maximum_drawdown orders days turnover fee te weight_rms peak_gap avg_idle final".split()
    def block(frame):
        return "\n```\n"+frame.to_string(index=False,float_format=lambda x:f"{x:.6f}")+"\n```\n"
    exact = test[(test.method=="track")&(test.minimum==0)&(test.bp==0)&(test.band_pp==0)]
    assert hashes==sources()
    report = f"""# Main23 | A안 가상계좌 주문밴드 모의 검증

2018년 선택값은 {selected}%p다. None이면 허용 기준을 충족하지 못했으며
0%p는 비교용으로만 표시한다. 최소 1달러, 거래대금 10bp에서 두 규모 모두
연환산 일별 수익률 차이 표준편차 0.25% 이하, 매일 마감 후 7개 비중 중
최대 절대차의 RMS 0.5%p 이하로 제한했다. 주문 수 합, 누적 회전율 합,
최대 RMS 순으로 최소화했다. 수익률은 선택에 사용하지 않았다.
2018년은 신경망 선택에 이미 쓰였고 2019~26년은 반복 관찰한 구간이다.

## 2018년 판정
{block(summary.reset_index())}
## 평가 구간 전체 밴드와 보유 대조군
{block(pd.concat([primary,test[(test.method=="hold")&(test.bp==10)]])[cols])}
## 선택 밴드의 계좌 크기, 최소 금액과 비용 민감도
{block(focus[focus.method=="track"][cols])}
## 0비용·0최소·0밴드 검산
{block(exact[cols])}

## 회계 및 재현
V·KO·LIN·KMI·TMO 각각 16%, 가상 BOXX 20%에서 두 계좌를 시작한다.
공통 조정주가는 2011-02-11부터다. Main9의 252거래일 과거 표본과 월초 추정,
월초 정책 시계 재시작, 월중 5거래일 간격, 수익률 반영 후 거래 순서를 따른다.
가상 경로와 저장된 모든 일별·주별 열의 일치 여부를 검사했다. 평가 결정일
{len(w)}회, 위험자산 L1 평균 {w.turnover.mean():.6%}, 최대 {w.turnover.max():.6%}다.
초기 BOXX 비중은 하한이 아니다. 검증과 평가를 각각 초기 비중에서 시작한다.

track은 독립된 무비용 가상 목표를 추적한다. direct는 드리프트한 모의계좌 비중에서
Main9을 다시 계산한다. hold는 주식 수를 유지한다. 계좌별 종목별 비중 차이가
밴드보다 클 때만 해당 차액 전체를 요청한다. 별도 미체결 신호를 더하지 않는다.
정책의 거래속도 한도는 가상 신호에 적용되며 누적 차액을 따라가는 주문에는
재적용하지 않는다. BOXX도 주문·비용·최소액이 있는 여섯 번째 증권으로 계산한다.
매도는 보유 한도 내에서 먼저 체결하고 수수료를 뺀 현금으로 매수한다. 비례 축소 후
최소액 미만이면 제외하며 남은 현금은 무이자다. 매매는 달러 단위 소수점 전량 체결,
즉시 재사용, 같은 종가를 가정한다. 0밴드도 순자산의 1e-12 이하 수치 잡음은 무시한다.

orders는 6종목의 비영 체결 건수, days는 체결일, turnover는 양방향 체결금액을
해당 거래 전 자산으로 나눈 누적합, fee는 누적 USD다. te는 연율 추적오차,
weight_rms와 peak_gap은 각각 최대 비중 차이의 RMS와 기간 중 최댓값이다.
수익률과 비중은 소수다. npz 축은 거래일 또는 결정일, metrics의 case, 자산 순이다.
orders.csv는 양수가 매수, 음수가 매도인 모의 금액이다.

비용과 최소액은 시나리오 가정이다. 실제 증권사의 소수점 거래, 최소액, 결제 지연,
환전, 세금, 미체결, 가격 차이 및 BOXX 수익률은 검증하지 않았다. 운영 코드나
계좌에 접근하지 않았다. 같은 Main9 스냅샷에서 uv run main23으로 재현한다.
"""
    (OUT/"report.md").write_text(report,encoding="utf8")
    print(primary[cols].to_string(index=False))


if __name__ == "__main__":
    main()

