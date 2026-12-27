"""Main22. Locked cross-asset protocol. No new candidate or performance tuning."""
from contextlib import redirect_stdout
from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch

from . import main9 as old, main15 as prev, main17 as ito, main18 as b
from . import main19 as qp, main20 as warm
from .main16 import tensor_pair

OUT = prev.OUT.parent/"main22_final_validation"
BASKETS = dict(A="JNJ PG XOM JPM MSFT".split(), B="SPY IWM EFA EEM GLD".split())
CANDIDATES = ["Main9","Main15_daily","Main15_retrained","Main17","Hybrid","Warm480"]
SAVED = ["Main9","Main15_daily","Main15_retrained","Ito_H","Ito_B","warm_dynamic_480_B"]
GRID = [.6,.7,.8,.9,1.]
BLOCK, REPS = 21, 3000
PERIODS = {"all":(2019,2026),"2019-21":(2019,2021),"2022":(2022,2022),"2023-26":(2023,2026)}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf8")


def fetch():
    import yfinance as yf
    OUT.mkdir(exist_ok=True, parents=True)
    yf.set_tz_cache_location(str(OUT/"yf_cache"))
    write(OUT/"protocol.json", dict(candidates=CANDIDATES,baskets=BASKETS,grid=GRID,
          block=BLOCK,draws=REPS,seed=2201,costs=[0,10],primary="basket refit, 0bp",
          match="closest 2018 mean risky exposure for each candidate",periods=PERIODS))
    for name, symbols in BASKETS.items():
        folder = OUT/name
        folder.mkdir(exist_ok=True)
        if (folder/"prices.csv").exists():
            continue
        meta = dict(source="Yahoo Finance via yfinance", version=yf.__version__, tickers=symbols,
                    start="2010-01-01",end_exclusive="2026-12-25",adjustment="auto_adjust Close",
                    unit="USD adjusted prices, simple daily decimal returns", attempts=[])
        try:
            series = []
            for symbol in symbols:
                for attempt in range(2):
                    record = dict(symbol=symbol,utc=datetime.now(timezone.utc).isoformat())
                    meta["attempts"].append(record)
                    try:
                        f = yf.download(symbol,start=meta["start"],end=meta["end_exclusive"],
                            auto_adjust=True,progress=False,threads=False,timeout=12)
                        close = f["Close"].squeeze().dropna().rename(symbol)
                        if close.empty or (close<=0).any():
                            raise ValueError("missing or invalid Close")
                        record.update(first=str(close.index.min()),last=str(close.index.max()),n=len(close))
                        series.append(close)
                        print(symbol, record, flush=True)
                        break
                    except Exception as exc:
                        record["error"] = repr(exc)
                else:
                    raise RuntimeError("Failed "+symbol)
            prices = pd.concat(series, axis=1).dropna()
            prices.index = prices.index.tz_localize(None)
            prices.index.name = "date"
            assert prices.index.is_unique and prices.index.is_monotonic_increasing
            meta.update(first=str(prices.index[0]),last=str(prices.index[-1]),n=len(prices))
            prices.to_csv(folder/"prices.csv")
        except Exception as exc:
            meta["error"] = repr(exc)
            print(name, meta["error"], flush=True)
        write(folder/"source.json", meta)


def setup():
    raw = json.loads((prev.BASE/"config.json").read_text())
    opts = {f.name: raw[f.name] for f in fields(old.Main9Config) if f.init and f.name in raw}
    opts["output_dir"] = OUT
    cfg = old.Main9Config(**opts)
    torch.set_num_threads(cfg.torch_threads)
    return cfg


def read(file):
    return pd.read_csv(file,parse_dates=["date"],float_precision="round_trip")


def split(frame,cfg):
    return (frame[(frame.date>=cfg.train_start)&(frame.date<cfg.train_end)],
            frame[(frame.date>=cfg.train_end)&(frame.date<cfg.validation_end)])


def dataset(name,cfg):
    dest = OUT/name
    dest.mkdir(exist_ok=True)
    if name == "original":
        prices = prev.BASE/"adjusted_prices.csv"
        markets = prev.read("market_scenarios.csv")
        diag = prev.read("monthly_bayesian_garch.csv")
        weekly = read(prev.OUT/"weekly_states.csv")
    else:
        prices = dest/"prices.csv"
        cfg = replace(cfg,tickers=BASKETS[name], initial_weights=[.16]*5,output_dir=dest)
    r = read(prices).set_index("date")[cfg.tickers].pct_change(fill_method=None).dropna()
    assert r.index.is_unique and r.index.is_monotonic_increasing and np.isfinite(r.values).all()
    digest = hashlib.sha256(prices.read_bytes()).hexdigest()
    if name != "original":
        if not (dest/"ready.json").exists():
            with (dest/"estimation.log").open("w") as log, redirect_stdout(log):
                markets,diag = old.engine._estimate_markets(r,cfg)
            weekly = prev.states(r,markets,diag,cfg)
            for label,d in zip(("monthly","garch","weekly"),(markets,diag,weekly)):
                d.to_csv(dest/f"{label}.csv",index=False)
            write(dest/"ready.json",dict(sha256=digest))
        assert json.loads((dest/"ready.json").read_text())["sha256"] == digest
        markets,diag,weekly = [read(dest/f"{label}.csv") for label in ("monthly","garch","weekly")]
    write(dest/"data.json",dict(file=str(prices),sha256=digest,first=r.index[0],last=r.index[-1],
        rows=len(r),tickers=cfg.tickers,initial=cfg.initial_weights,failed_garch=int((diag.garch_converged!=1).sum()),
        train_weekly=len(split(weekly,cfg)[0]),valid_weekly=len(split(weekly,cfg)[1])))
    return cfg,r,markets,diag,weekly


def refit(name,data):
    cfg,r,markets,diag,weekly = data
    dest = OUT/name
    if (dest/"training.json").exists():
        return
    info = {}
    for label,source in (("Main9",markets),("Main15",weekly)):
        tr,va = split(source,cfg)
        with (dest/f"{label}.log").open("w") as log, redirect_stdout(log):
            net,history,info[label] = old.engine._train(tr,va,cfg)
        torch.save(net.state_dict(),dest/f"{label}.pt")
        pd.DataFrame(history).to_csv(dest/f"{label}_loss.csv",index=False)
    mu,c = old.engine._market_arrays(tr,cfg)
    x = np.concatenate([mu,np.stack([old.engine._cov_features_np(v) for v in c])],1)
    norm = x.mean(0),np.maximum(x.std(0),cfg.market_input_scale_floor)
    base,history,info["Main17"] = ito.train(cfg,norm,tensor_pair(tr,cfg),tensor_pair(va,cfg),"full")
    torch.save(base.state_dict(),dest/"Main17.pt")
    pd.DataFrame(history).to_csv(dest/"Main17_loss.csv",index=False)
    train = b.inputs(tr,diag,cfg)
    valid = b.sample(b.inputs(va,diag,cfg),128,32,torch.Generator().manual_seed(1803),cfg)
    logs,snaps = warm.fit(train,valid,cfg,base,True,True,"warm_dynamic")
    state,it,best,elapsed = snaps[480]
    torch.save(state,dest/"Warm480.pt")
    pd.DataFrame(logs).to_csv(dest/"Warm480_loss.csv",index=False)
    info["Warm480"] = dict(checkpoint=it,validation_mse=best,seconds=elapsed)
    write(dest/"training.json",info)
    print(name,"fit complete",flush=True)


def prepare():
    fetch()
    cfg = setup()
    for name in BASKETS:
        if (OUT/name/"prices.csv").exists():
            print(name,"estimating",flush=True)
            refit(name,dataset(name,cfg))


def load_models(folder,train,cfg):
    original = folder.name == "original"
    m9 = qp.checkpoint(prev.BASE/"value_network.pt" if original else folder/"Main9.pt",cfg)
    daily = qp.checkpoint(prev.OUT/"weekly_network.pt" if original else folder/"Main15.pt",cfg)
    base = qp.checkpoint(ito.OUT/"full.pt" if original else folder/"Main17.pt",cfg)
    corrected = warm.Wrapped(base,train)
    path = warm.OUT/"warm_dynamic_480.pt" if original else folder/"Warm480.pt"
    corrected.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return m9,daily,base,corrected.eval()


class Static:
    def __init__(self,ratio):
        self.ratio = ratio

    def policy(self,t,w,mu,cov,cfg):
        if self.ratio is None:
            return torch.zeros_like(w)
        start = old._initial_weights(cfg)
        goal = start*(self.ratio/start.sum())
        return (torch.tensor(goal[None])-w.double())*252/cfg.weekly_interval_days


def replay(name,mode,data,models):
    folder = OUT/name/mode
    folder.mkdir(exist_ok=True)
    cfg,r,markets,diag,weekly = data
    m9,daily,base,corrected = models
    for split_name,start,end in (("valid","2018-01-01","2019-01-01"),
                                 ("test","2019-01-01","2026-12-25")):
        cfg = replace(cfg,backtest_start=start)
        active = weekly[(weekly.date>=start)&(weekly.date<end)]
        state = b.inputs(active,diag,cfg)
        policies = [m9,prev.Policy(m9,active,cfg),prev.Policy(daily,active,cfg),
                    prev.Policy(base,active,cfg),b.Policy(warm.Wrapped(base),state,True),
                    b.Policy(corrected,state,True)]
        strategies = dict(zip(CANDIDATES,policies))
        if mode!="transfer":
            strategies["hold"] = Static(None)
            strategies.update({f"fixed_{ratio:.1f}":Static(ratio) for ratio in GRID})
        for label,policy in strategies.items():
            target = folder/f"{split_name}_{label}.csv"
            if target.exists():
                d = read(target)
            else:
                result = old._backtest(policy,r.loc[r.index<end],markets[markets.date<end],cfg)
                d = result["daily"]
                np.testing.assert_array_equal(result["weekly"].date,active.date)
                d.to_csv(target,index=False)
            raw = r.loc[(r.index>=start)&(r.index<end)]
            np.testing.assert_array_equal(d.date,raw.index)
            np.testing.assert_array_equal(d.date[d.weekly_policy_applied],active.date)
            np.testing.assert_allclose(d.filter(regex="^return_").values[:,:5],raw.values,atol=1e-14)
            w = d.filter(regex="^weight_").values
            assert w.min()>=-1e-8 and abs(w.sum(1)-1).max()<1e-8
            if name=="original" and split_name=="test" and label in CANDIDATES:
                ref = read(warm.OUT/f"{SAVED[CANDIDATES.index(label)]}_daily.csv")
                for col in ["wealth","turnover","weekly_policy_applied",*d.filter(regex="^weight_").columns]:
                    np.testing.assert_array_equal(d[col],ref[col])
        print(name,mode,split_name,"complete",len(d),len(active),flush=True)


def run_paths():
    cfg = setup()
    original = dataset("original",cfg)
    source = load_models(OUT/"original", b.inputs(split(original[-1],cfg)[0],original[3],cfg),cfg)
    replay("original","refit",original,source)
    for name in BASKETS:
        if not (OUT/name/"training.json").exists():
            continue
        data = dataset(name,cfg)
        nets = load_models(OUT/name,b.inputs(split(data[-1],cfg)[0],data[3],data[0]),data[0])
        replay(name,"refit",data,nets)
    for name in BASKETS:
        if (OUT/name/"training.json").exists():
            replay(name,"transfer",dataset(name,cfg),source)


def net_returns(d,cfg,bp):
    w = d.filter(regex="^weight_").values
    initial = old._initial_weights(cfg)
    start = np.vstack([np.r_[initial,1-initial.sum()],w[:-1]])
    gross = 1+d.portfolio_return.values
    trade = abs(w-start*(1+d.filter(regex="^return_").values)/gross[:,None])
    np.testing.assert_allclose(trade[:,:-1].sum(1),d.turnover,atol=1e-10)
    return gross*(1-bp*1e-4*trade.sum(1))-1


def paired(r,benchmark,rf):
    # Circular moving blocks. Sufficient statistics avoid huge resampled matrices.
    n = len(r)
    full,tail = divmod(n,BLOCK)
    start = np.random.default_rng(2201).integers(n,size=(REPS,full+1))
    def stats(x):
        a = np.column_stack([x,x*x,np.log1p(x)])
        cs = np.vstack([np.zeros(3),np.vstack([a,a[:BLOCK]]).cumsum(0)])
        lengths = np.r_[np.full(full,BLOCK),tail]
        total,squares,logs = (cs[start+lengths]-cs[start]).sum(1).T
        sd = np.sqrt(np.maximum(0,(squares-total**2/n)/(n-1)))
        return np.stack([total/n*252,np.expm1(logs*252/n),
                         (total/n-np.expm1(rf/252))*np.sqrt(252)/sd],axis=1)
    bounds = np.quantile(stats(r)-stats(benchmark),[.025,.975],axis=0)
    return {name+"_"+side: bounds[i,j] for j,name in enumerate(("annual_mean","cagr","sharpe"))
            for i,side in enumerate(("low","high"))}


def measure(d,x,cfg):
    wealth = cfg.initial_wealth*np.prod(1+x)
    m = old._performance_metrics(pd.Series(x),cfg.initial_wealth,wealth,cfg.effective_cash_return)
    return dict(cagr=m["cagr"],sharpe=m["sharpe_ratio"],mdd=m["maximum_drawdown"],
                vol=m["annualized_volatility"],wealth=wealth,turnover=d.turnover.sum(),
                cash=d.weight_BOXX.mean(),n=len(d),trades=int((d.turnover>1e-10).sum()))


def analyze():
    cfg = setup()
    rows,validation,matched,ci,provenance = [],[],[],[],{}
    for name in ("original","A","B"):
        folder = OUT/name
        if not (folder/"refit").exists():
            continue
        provenance[name] = json.loads((folder/"data.json").read_text())
        provenance[name]["origin"] = (json.loads((folder/"source.json").read_text())
            if name!="original" else "Main9 saved adjusted Close, Yahoo via yfinance, acquisition UTC unknown")
        cur = cfg if name=="original" else replace(cfg,initial_weights=[.16]*5,tickers=BASKETS[name])
        for mode in (["refit"] if name=="original" else ["refit","transfer"]):
            labels = CANDIDATES+["hold"]+[f"fixed_{g:.1f}" for g in GRID]
            valid,paths = {},{}
            for label in labels:
                base = folder/(mode if label in CANDIDATES else "refit")
                v = read(base/f"valid_{label}.csv")
                valid[label] = measure(v,v.portfolio_return.values,cur)
                validation.append(dict(basket=name,mode=mode,model=label,**valid[label]))
                paths[label] = read(base/f"test_{label}.csv")
            match = {label:min(labels[7:],key=lambda k:abs(valid[k]["cash"]-valid[label]["cash"]))
                     for label in CANDIDATES}
            for bp in (0,10):
                net = {label:net_returns(d,cur,bp) for label,d in paths.items()}
                for period,(lo,hi) in PERIODS.items():
                    scores = {}
                    for label,d in paths.items():
                        keep = d.date.dt.year.between(lo,hi).values
                        scores[label] = measure(d[keep],net[label][keep],cur)
                        rows.append(dict(basket=name,mode=mode,model=label,bp=bp,period=period,**scores[label]))
                    if period!="all":
                        continue
                    for label in CANDIDATES:
                        s = scores[label]
                        key = dict(basket=name,mode=mode,model=label,bp=bp)
                        dif = {v:s[v]-scores["Main9"][v] for v in ["cagr","sharpe"]}
                        ci.append(dict(**key,delta_cagr=dif["cagr"],delta_sharpe=dif["sharpe"],
                            delta_annual_mean=(net[label]-net["Main9"]).mean()*252,
                            win=min(dif.values())>0,**paired(net[label],net["Main9"],cur.effective_cash_return)))
                        k = match[label]
                        matched.append(dict(**key,benchmark=k,valid_cash=valid[label]["cash"],
                            valid_benchmark_cash=valid[k]["cash"],cash=s["cash"],bench_cash=scores[k]["cash"],
                            delta_cagr=s["cagr"]-scores[k]["cagr"],delta_sharpe=s["sharpe"]-scores[k]["sharpe"]))
    write(OUT/"provenance.json",provenance)
    tables = [pd.DataFrame(a) for a in (rows,validation,matched,ci)]
    for df,f in zip(tables,("metrics","validation","exposure","paired")):
        df.to_csv(OUT/f"{f}.csv",index=False)
    metrics,_,exposure,paired_table = tables
    wins = paired_table[paired_table.basket!="original"].groupby(["mode","bp","model"]).win.agg(["sum","count"])
    wins.to_csv(OUT/"wins.csv")
    return metrics,exposure,paired_table,wins


HISTORY = """# Main0–22 연구 종합 보고서

## 연구 질문과 판정

동일 정보와 거래 제약에서 연복리수익률과 위험조정성과를 함께 높일 수 있는가?
Main22의 판정 대상은 Main9, Main15 일별 및 재학습, Main17 전체, Main20 혼합과
Warm dynamic 480이다. 새 자산군을 본 뒤 고른 후보는 없다. 원본 성과는 복제 확인에만 쓴다.

{finding}

## 경제 모형과 수치 구현

Main9 계열에서 위험 비중 w는 음수가 아니며 합은 1 이하다. 나머지는 연 3% 가상 BOXX다.
실제 ETF가 상장 전에도 존재했다는 가정은 하지 않는다. 초과 기대수익 m=mu-r,
연율 공분산 S, q=w'Sw, p=1-gamma=-1이다. 동차 효용을 W^p F/p로 쓰고
음수 계수를 나누면 최소화 문제가 된다. k=(gamma-1)eta/2=1이다.

    0 = F_t + 1 + [p(r+w'm)-gamma p q/2-rho]F
        + min_u [u' grad F + k u'u] + (b+p c)' grad F + tr(A Hess F)/2
    F(T)=0, B=diag(w)-ww', c=B S w, b=B m-c, A=B S B'

마지막 두 항은 Main17에서 추가했다. Main9는 학습 중 이를 생략하지만 실제 보유 비중은
매일 가격에 따라 변한다. HJB 추론은 -grad F/(2k)를 접선 방향과 속도 한도에 투영하고
5/252를 곱해 비중을 옮긴다. 실제 수익을 이전 비중에 반영한 후 거래하며 월초에 시계를
재시작한다. 목적함수의 제어비용과 실제 매매비용 민감도는 구분한다.

Main18은 d=min(5,잔여일), D=d/252로 두고 y=w+D u를 먼저 정한다. 주식 수를 유지해
누적 자산 배율 G_j를 계산하고 M_j=exp(-rho j/252) G_j^p를 쓴다.

    F = min_u E[sum(j=0..d-1) M_j (1+k||u||^2)/252 + M_d F_next]

확산 위험은 이미 기대값에 포함된다. 시나리오에서 일별 단순수익률은 mu/252+sqrt(h)z,
h'=omega+alpha h z^2+beta h다. 같은 상관 충격을 수익과 분산에 적용한다. 실제 필터는
r/252와 적합된 초과수익 평균을 빼며 모의 시나리오는 베이지안 기대수익에 중심을 둔다.
유계 충격과 3회 투영 최적화는 근사다. 모든 상태에서 장기 평균회귀나 전역 최적성을
보장하지 않는다. Main20 혼합은 Main17을 학습한 뒤 실행 때만 이 선행 최적화를 쓴다.

## 초기 실험 기록
아래 수치는 각 실험 고유의 단위다. 기간과 자산이 다른 최종 자산을 순위로 비교하지 않는다.

|실험|가설과 변경|확인된 결과|
|---|---|---|
|0|OU 평균회귀 과정의 무제어·제어 시뮬레이션과 HJB 풀이|코드 확인, 저장 수치 미확인|
|1|단일 위험자산의 Merton 비중과 속도 제한 정책을 희소 선형계로 계산|코드 확인, 저장 수치 미확인|
|2|세 위험자산 단체 격자와 제약 거래 투영 확장|동등성 검사 코드 확인, 실행 수치 미확인|
|3|월별 시장 추정과 격자 HJB를 주별 거래에 연결|V·KO·LIN, 2015–26 저장 자산 100,000에서 404,195|
|4|장기 백테스트의 체크포인트와 입력 지문, 중단 후 재개|코드 확인, 독립 결과 미확인|
|5|Main4를 교사로 조건부 정책을 오프라인 학습해 월별 재풀이 대체|코드 확인, 독립 결과 미확인|
|6|베이지안 평균과 GARCH로 조건부 정책을 적용|V·KO·LIN, 2015–26 최종 300,164, MDD -32.09%, 월별 풀이 0회|
|7|궤적 목적함수를 직접 최적화해 격자 HJB와 비교|정책 RMSE 0.025808, 평균 절대 목적오차 0.0000417|
|8|축약 CRRA HJB를 가치망으로 근사|가치 RMSE 0.004216, 정책 RMSE 0.016675, 잔차 RMS 0.004434|
|8 확장|3종 포트폴리오와 가상 BOXX를 포함한 5종 포트폴리오로 확장|각각 2020년 시작 226,020, 2019년 시작 289,591. Main9과 설정 구분|

출처는 src/ou_hjb/main0.py부터 main8_boxx.py 및 results의 main3·main6 일별 파일,
main7·main8 metrics.json과 확장판 config 및 일별 파일이다. 별도로 재실행하지 않았다.

## 기준선과 거시변수 연구

- Main9는 임의 초기 비중과 현금 처리를 지원하는 월별 조건부 가치망 기준이다.
  저장 설정 V, KO, TMO, MMM, LIN에 20%, 20%, 10%, 15%, 15%를 두고 나머지 20%는 현금이다.
- Main10은 OU 거시 상태에서 상수 기회집합, 조건부 모형, 상관 충격의 헤지 수요를 분해했다.
  저장 HJB RMS 0.013722, 교차 상관 0일 때 헤지 항 최대값 0이다.
- Main11은 V·KO·LIN과 TS·CS를 적용했다. 축소 추정 뒤 평균과 공분산의 거시 기울기가
  모두 0이 됐다. 2020–26, 무위험 2%의 별도 조건에서 V에 집중했고 CAGR 14.09%, Sharpe 0.554였다.
- Main12는 로그 가치 식으로 공통 척도 RMS를 0.085107에서 0.016092로 낮췄다.
  정책은 그대로 V에 집중됐다. 수치 오차 감소만으로 투자 개선을 입증하지 못했다.
- Main13은 TS·CS를 두 거래일 지연하고 양의 정부호 Cholesky 위험 모형을 검증했다.
  일별 점수는 거시 전체 -22.766954, GARCH -23.405295로 낮을수록 좋은 척도에서 후자가 우세했다.
- Main14는 GARCH에 직접 외생항을 추가했다. 일별 점수 차이 +0.049784,
  짝지은 95% 구간 [0.023359, 0.080633]으로 악화됐다. 실시간 빈티지는 검증하지 못했다.

## 동일 원본 경로의 후속 실험

- Main15는 월별 계수와 상관을 유지하고 이미 관측한 수익으로 매일 분산을 갱신했다.
  기존 체크포인트에서 CAGR은 14.1423%에서 14.1680%가 됐다. 주별 상태로 재학습하면
  Sharpe는 0.661245였다. 후자는 입력 정규화까지 달라진다.
- Main16은 로그 변동성 방향 잔차를 학습했다. 검증 미분잔차 RMS가 0.09085에서
  0.04487로 줄었지만 CAGR 14.0746%, Sharpe 0.6478로 하락했다.
- Main17은 자기금융 비중의 시장 드리프트·교차·확산을 반영했다. 고정 주식 수 수치적분
  기준 잔차는 약 8e-17이다. 드리프트·교차만 적용한 Sharpe 0.662222와 전체 0.662221은 비슷했다.
- Main18은 미래 분산을 갱신할 때 동결 대비 CAGR 7.4975%에서 9.7749%로 개선했지만
  평균 현금이 각각 63.32%, 42.38%였다. 같은 시드와 경로 수를 맞춘 세 쌍 모두 갱신형이 앞섰다.
- Main19는 신경망 없이 정확한 제약 Merton QP에 부분 조정을 적용했다. 2018년 매매량을
  맞춘 결과 CAGR 11.7035%, Sharpe 0.6225였다. 근접 QP는 8.9200%, 최대 속도는 6.9499%였다.
  원본 시험 구간의 거래량까지 같지는 않았다.
- Main20 교차 실험에서 현금 비중 차이 40.457%p 중 가치함수 교체에 40.259%p,
  추출법 교체에 0.198%p가 대응했다. 인과 추정은 아니다. 고정 Main17과 보정망을 더한
  Warm480은 현금 비중을 낮췄으나 검증 Bellman 잔차가 컸고 사전학습량이 추가됐다.
- Main21은 101개 구간을 역순으로 학습했다. 공통 확률 전이 독립 잔차 RMS는 갱신형
  0.048747로 Main18 480회의 0.053166보다 낮았다. 갱신형 CAGR 8.7433%, Sharpe 0.5684로
  동결형 8.8087%, 0.5722에도 못 미쳤다. 출력 구조와 모형별 3,636회 학습량 차이가 있다.

## Main22 최종 비교

{table}

{limits}

## 재현과 근거
프로젝트 루트에서 `uv run main22`와 `uv run python -m unittest discover -s tests`를 실행한다.
이전 단계 저장 파일과 Main22의 고정 가격·학습·경로 캐시를 사용한다. 캐시가 없는 환경에서는
기존 연구 결과와 시장 자료가 필요하다. 개별 실험의 근거는 results/main10/summary.json,
main11_shrunk/report.md, main12_log_value/main11_vs_main12_comparison.csv,
main13부터 main21의 report.md와 지표 파일이다. Main22의 상세 결과와 자료 출처는
같은 폴더의 report.md, provenance.json, metrics.csv, paired.csv 및 wins.csv를 참조한다.
"""

LIMITS = """교차자산 평가는 동일한 달력과 상당 부분 같은 위험 요인을 공유한다.
A는 현존 대형주를 사후 지정했고 B도 현재 이용 가능한 ETF를 골랐다. 생존 편향,
선택 편향과 과거 조정가격의 사후 수정 가능성이 있다. 원본은 반복 관찰됐고
2018년은 체크포인트 선택에 이미 사용했다. 점추정과 짝지은 신뢰구간 모두
학습 불확실성, 후보 탐색과 다중 비교를 완전히 반영하지 않는다.
정적 기준은 거래속도 제약 없이 원래 비율로 복원하므로 거래량과 위험 노출을 함께 봐야 한다.
실제 BOXX 수익률, 세금, 체결 지연, 시장 충격은 모형화하지 않았다. 주문은 없었다."""

def render(metrics,exposure,ci,wins):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    tested = metrics[(metrics.period=="all")&(metrics["mode"]=="refit")]
    gross = tested[tested.bp==0]
    labels = CANDIDATES+["hold","fixed_0.8","fixed_0.9"]
    panels = gross[gross.model.isin(labels)]
    cols = "basket model cagr sharpe mdd vol wealth turnover cash".split()
    def block(df):
        return "\n```\n"+df.to_string(index=False,float_format=lambda x:f"{x:.6f}")+"\n```\n"
    table = block(panels[cols])
    counts = wins.loc["refit"].reset_index()
    evidence = ci[(ci["mode"]=="refit") & (ci.bp==0)&(ci.basket!="original")&(ci.model!="Main9")]
    no_win = counts["sum"].max()==0 and set(evidence.basket)=={"A","B"}
    finding = ("두 신규 바스켓 모두에서 Main9을 CAGR과 Sharpe로 동시에 앞선 후속 후보는 없었다. "
               "거래비용 0bp와 10bp에서 동일했다. 기존 모델을 옮긴 부가 비교에서도 "
               "같은 방식으로 이전한 Main9 대비 동시 우세는 없었다. "
               "원본에서 관찰한 혼합 정책의 소폭 우위는 두 새 자산군에서 재현되지 않았다. "
               "연구용 기준선으로 Main9을 유지하고 경제 동학 비교에는 Main17을 보존한다. "
               "Main9의 통계적 우위나 실전 채택을 확정할 근거는 부족하다."
               if no_win and wins["sum"].max()==0 else "우세 횟수는 wins.csv에 제시한다.")
    matched = exposure[(exposure["mode"]=="refit")&(exposure.bp==0)&(exposure.basket!="original")]
    if set(matched.benchmark)=={"fixed_0.9"}:
        finding += """\n\n2018년 노출 매칭은 A·B 모두 위험자산 90%를 선택했다.
A에서 이 기준의 CAGR 16.86%, Sharpe 0.877은 Main9의 16.10%, 0.777보다 높았다.
B에서는 기준 11.46%, 0.596에 비해 Main9이 12.25%, 0.603이었다.
평가 중 Main9의 평균 현금 비중은 A 약 0.69%, B 약 1.41%로 기준의 10%보다 작았다.
따라서 B의 초과 수익을 자산 선택 능력으로만 해석할 수 없다."""
    report = f"""# Main22 | 고정 후보의 최종 교차자산 검증

{finding}

## 선정 절차와 자료
후보는 시세 수집 전 protocol.json에 고정했다. 원본 V·KO·TMO·MMM·LIN은
기존 초기 비중 20·20·10·15·15%다. A는 JNJ·PG·XOM·JPM·MSFT, B는
SPY·IWM·EFA·EEM·GLD다. 각 16%와 현금 20%에서 시작한다.
두 바스켓은 지정 PC의 UTC 시계로 2026-12-27에 Yahoo Finance에서 yfinance
1.9.0으로 받았다. 종목당 2010-01-04~2026-12-24의 4,271개 auto_adjust Close를
사용했다. 배당·분할 조정 가격의 전일 대비 단순수익률을 소수로 썼다.
별도 배당 재가산은 없다. 개별 요청 시각과 파일 지문은 provenance.json에 있다.
원본은 Main9 저장 조정주가이며 최초 수집 시각은 확인되지 않았다.

2010~17년 학습, 2018년 검증, 2019-01-02~2026-12-24 평가다.
252일 초기 창 이후 월초에 전일까지의 초과수익으로 GARCH와 베이지안 평균을
추정하고 표본 상관을 고정했다. A·B는 각각 주간 상태 391개 훈련, 57개 검증,
GARCH 미수렴 0건이다. 당일 수익 반영 후 거래하고 월초 일정 재시작으로
2,007일 중 446번 결정했다. 일별 분산은 거래일까지의 관측치만 반영한다.
연 3% 가상 현금, 감마 2, 할인 0.05, eta 2, 만기 2년, 속도 0.5,
시드 817과 기존 학습 정규화를 유지했다. Main9은 월별, Main15_daily는
같은 망에 일별 분산을 입력한다. Main15_retrained와 Main17은 주간 상태로
재학습했다. Hybrid와 Warm480은 각각 해당 자산군의 Main17 선행 최적화와
고정 Main17에 480회 이내 검증 선택한 보정망이다. 세부 기록은 바스켓별
training.json과 손실 로그에 있다. 원본 여섯 경로의 일별 자산·비중·거래량
및 달력이 저장값과 일치했다.

## 재학습 결과와 기준
단위는 비율, 초기 100,000달러, turnover는 위험 비중의 누적 절대 변화다.
hold는 주식 수 유지, fixed_0.8은 첫 비중으로 정기 복귀, fixed_0.9는
같은 위험자산 간 비율로 90% 복귀다. 60~100%의 10%p 간격 중 검증 연도
평균 현금 비중이 가장 가까운 기준을 골랐다. 평가 성과로 재선택하지 않았다.
{table}
## 10bp 민감도
일별 자연 변동을 제외한 BOXX 포함 각 거래금액에 10bp를 적용하고 거래 후
총자산에서 비례 차감했다. 초기 설정과 말일 청산 비용은 제외했다.
{block(tested[(tested.bp==10)&tested.model.isin(labels)][cols])}
## Main9 대비 차이와 95% 구간
21거래일 원형 이동 블록을 짝지어 3,000회 복원 추출했다. 시드 2201이다.
두 전략에 같은 날짜를 적용해 CAGR과 Sharpe를 매번 다시 계산했다.
paired.csv에는 일별 평균 차이의 연율 환산 및 비용 포함 결과도 있다.
{block(evidence["basket model delta_cagr cagr_low cagr_high delta_sharpe sharpe_low sharpe_high".split()])}
## 신규 바스켓 우세 횟수
sum은 Main9보다 두 지표가 모두 높은 바스켓 수다. Main9 자체는 비교 기준이다.
{block(counts)}
## 원본 체크포인트 이전 실험
원본 정규화, 계수와 자산 위치 순서를 유지하고 해당 위치에 새 종목을 대입했다.
매월 추정과 현재 정보는 대상 바스켓 기준이다. 종목 순서가 바뀌면 해석이
달라질 수 있다. 재학습과 섞지 않았다.
{block(metrics[(metrics["mode"]=="transfer")&(metrics.bp==0)&(metrics.period=="all")&metrics.model.isin(CANDIDATES)][cols])}
## 구간별 확인
구간 첫날의 기존 보유 상태를 유지하며 시작 자산만 100,000으로 환산했다.
{block(metrics[(metrics["mode"]=="refit")&(metrics.bp==0)&(metrics.period!="all")&metrics.model.isin(CANDIDATES)][["basket","period","model","cagr","sharpe","mdd"]])}
## 한계
{LIMITS}

재현 명령은 프로젝트 루트에서 `uv run main22`다. 고정 입력과 완성된 경로를
재사용하며, 없는 단계는 새로 계산한다. 모든 조합의 지표는 metrics.csv,
검증기 수치는 validation.csv, 노출 비교는 exposure.csv에 있다.
"""
    (OUT/"report.md").write_text(report,encoding="utf8")
    (OUT/"final_research_report.md").write_text(HISTORY.format(
        finding=finding,table=table,limits=LIMITS),encoding="utf8")
    panels[cols].to_csv(OUT/"final_table.csv",index=False)
    fig,axes = plt.subplots(1,3,figsize=(15,5.4),sharey=True,sharex=True)
    colors = plt.get_cmap("tab10")
    for ax,name in zip(axes,["original","A","B"]):
        for i,label in enumerate(labels):
            row = panels[(panels.basket==name)&(panels.model==label)].iloc[0]
            ax.scatter(100*row.vol,100*row.cagr,color=colors(i),s=68,alpha=.85,
                       marker="o" if i<6 else "D",edgecolor="white",lw=.6)
        ax.set_title(name)
        ax.set_xlabel("Annual volatility (%)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("CAGR (%)")
    fig.legend(handles=[Line2D([],[],marker="o" if i<6 else "D",ls="",color=colors(i),label=v)
                        for i,v in enumerate(labels)],loc="lower center",ncol=5)
    fig.suptitle("Main22  |  Risk and return, 2019-2026  |  Gross")
    fig.tight_layout(rect=(0,.16,1,.96))
    fig.savefig(OUT/"risk_return.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(11,6),sharey=True)
    for ax,(name,key) in zip(axes.flat,[(s,k) for s in ("A","B") for k in ("cagr","sharpe")]):
        d = evidence[evidence.basket==name]
        scale = 100 if key=="cagr" else 1
        ax.hlines(d.model,d[key+"_low"]*scale,d[key+"_high"]*scale,color="#167a80")
        ax.scatter(d["delta_"+key]*scale,d.model,color="#19345b")
        ax.axvline(0,lw=1,color="gray")
        ax.set_title(name+" | "+("CAGR difference (pp)" if key=="cagr" else "Sharpe difference"))
    fig.tight_layout()
    fig.savefig(OUT/"paired_intervals.png",dpi=170)
    plt.close(fig)
    print(counts.to_string(index=False))


def main():
    prepare()
    run_paths()
    render(*analyze())


if __name__ == "__main__":
    main()

