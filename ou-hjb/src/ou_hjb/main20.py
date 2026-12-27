"""Separate continuation-value and action-extraction effects in Main18."""
from copy import deepcopy
from dataclasses import fields
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import main9 as old, main15 as prev, main17 as ito, main18 as b, main19 as qp

OUT = prev.OUT.parent/"main20_bellman_warm_start"


def covariance(s):
    vol = (s[1]*252).sqrt()
    return vol[..., :, None]*s[2]*vol[..., None, :]


class Wrapped(nn.Module):
    """Frozen physical Main17 continuation plus optional zero-head correction."""
    def __init__(self, base, train=None):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.delta = None if train is None else b.Value(train)
        if self.delta is not None:
            nn.init.zeros_(self.delta.layers[-1].weight)
            nn.init.zeros_(self.delta.layers[-1].bias)

    def norm(self, s):
        return s[0], covariance(s), None if self.delta is None else self.delta.norm(s)

    def forward(self, tau, w, packed):
        mu, cov, x = packed
        value = self.base((self.base.horizon-tau).reshape(-1), w.reshape(-1, 5),
                          mu.reshape(-1, 5), cov.reshape(-1, 5, 5)).reshape_as(tau)
        if self.delta is not None:
            value = value+(self.delta(tau, w, x)-tau)
        return value


def gradient(net, left, w, s):
    w = w.detach().requires_grad_()
    value = net(left/252, w, net.norm(s))
    return value.detach(), torch.autograd.grad(value.sum(), w)[0]


def hjb(g, w, cfg):
    return old.engine._project_controls(-g/(2*cfg.control_cost), w, cfg)


def initial_check(base, warm, batch, cfg):
    left, w, s, _ = batch
    v, g = gradient(warm, left, w, s)
    w = w.detach().requires_grad_()
    ref = base(cfg.horizon-left/252, w, s[0], covariance(s))
    grad = torch.autograd.grad(ref.sum(), w)[0]
    torch.testing.assert_close(v, ref, rtol=0, atol=0)
    torch.testing.assert_close(g, grad, rtol=0, atol=0)
    return dict(value_max=(v-ref).abs().max().item(), grad_max=(g-grad).abs().max().item())


def fit(train, validation, cfg, base, warm, dynamic, name):
    torch.manual_seed(817)
    net = Wrapped(base, train) if warm else b.Value(train)
    params = list(net.delta.parameters() if warm else net.parameters())
    opt = torch.optim.Adam(params, lr=cfg.learning_rate)
    gen = torch.Generator().manual_seed(818)
    logs, snapshots = [], {}
    start = perf_counter()
    best = np.inf
    for i in range(1, 481):
        batch = b.sample(train, 64, 8, gen, cfg)
        loss = b.residual(net, batch, dynamic, cfg).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 10, error_if_nonfinite=True)
        opt.step()
        row = dict(model=name, step=i, train=loss.item(), parameter_grad=norm.item())
        if i == 1 or i % 10 == 0:
            r = b.residual(net, validation, dynamic, cfg).detach()
            v, g = gradient(net, *validation[:3])
            val = r.square().mean().item()
            row.update(validation=val, grad_l1=g.abs().sum(1).mean().item(),
                       cash_grad=-g.mean().item(), mean_value=v.mean().item(),
                       seconds=perf_counter()-start)
            for key, mask in (("near", validation[0] <= 126), ("far", validation[0] > 378)):
                row[key] = r[mask].square().mean().sqrt().item()
            if val < best:
                best, state, step = val, deepcopy(net.state_dict()), i
        logs.append(row)
        if i in (240, 480):
            snapshots[i] = (deepcopy(state), step, best, perf_counter()-start)
    return logs, snapshots


class Physical(nn.Module):
    """Main17 residual acts only on t,w. Market and transition parameters stay fixed."""
    def __init__(self, net, s, cfg):
        super().__init__()
        self.net, self.x, self.T = net, net.norm(s), cfg.horizon

    def forward(self, t, w, mu, cov):
        return self.net(self.T-t, w, self.x)


def audit(net, batch, cfg, name):
    left, w, s, z = batch
    dt = left.clamp_max(5)/252
    v, g = gradient(net, left, w, s)
    raw = hjb(g, w, cfg)
    # Finite-step feasibility for apples-to-apples one-step objective evaluation.
    y = torch.tensor(np.stack([old._simplex_projection(a) for a in
                               (w+dt[:, None]*raw).double().numpy()]), dtype=w.dtype)
    u = (y-w)/dt[:, None]
    t = cfg.horizon-left/252
    pde = ito.residual(Physical(net, s, cfg), (t, w, s[0], covariance(s)), cfg, "full", False)
    data = b.prepare(net, batch, True, cfg)
    action = b.solve(net, data, cfg)
    more = b.solve(net, data, cfg, 5, action)
    small = torch.cat((z[:, :32], -z[:, :32]), 1)
    low = b.solve(net, b.prepare(net, (left,w,s,small), True, cfg), cfg)
    q, qg, q8 = [b.objective(net, data, a, cfg).detach() for a in (action, u, more)]
    after = w+dt[:, None]*action
    assert after.min() > -1e-6 and after.sum(1).max() < 1+1e-6
    assert action.abs().max() <= cfg.u_max+1e-6
    rows = dict(model=name, state=np.arange(len(w)), left=left, value=v,
                grad_l1=g.abs().sum(1), cash_grad=-g.mean(1),
                h_cash=-(y-w).sum(1), b_cash=-(after-w).sum(1),
                policy_l1=(after-y).abs().sum(1), q_hjb=qg, q_bellman=q,
                improvement=qg-q, gap=(q-q8).abs(), mc_l1=(action-low).abs().sum(1)*dt,
                bellman=(v-q)/dt, pde=pde.detach(), h_speed=u.abs().amax(1),
                b_speed=action.abs().amax(1), min_weight=after.amin(1),
                max_budget=after.sum(1))
    for j, ticker in enumerate(cfg.tickers):
        rows["grad_"+ticker] = g[:, j]
        rows["h_"+ticker] = u[:, j]
        rows["b_"+ticker] = action[:, j]
    return pd.DataFrame(rows)


class GradientPolicy:
    def __init__(self, net, s):
        self.net, self.s, self.i = net, s, 0

    def policy(self, t, w, mu, cov, cfg):
        market = tuple(x[self.i:self.i+1] for x in self.s)
        self.i += 1
        left = ((cfg.horizon-t)*252).round().long()
        return hjb(gradient(self.net, left, w, market)[1], w, cfg)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    raw = json.loads((prev.BASE/"config.json").read_text())
    for path in (ito.OUT, b.OUT):
        assert json.loads((path/"config.json").read_text())["main9"] == raw
    opts = {f.name: raw[f.name] for f in fields(old.Main9Config) if f.init and f.name in raw}
    opts["output_dir"] = OUT
    cfg = old.Main9Config(**opts)
    torch.set_num_threads(cfg.torch_threads)
    frame = pd.read_csv(prev.OUT/"weekly_states.csv", parse_dates=["date"], float_precision="round_trip")
    diag = prev.read("monthly_bayesian_garch.csv")
    train = b.inputs(frame[(frame.date >= cfg.train_start) & (frame.date < cfg.train_end)], diag, cfg)
    valid = b.inputs(frame[(frame.date >= cfg.train_end) & (frame.date < cfg.validation_end)], diag, cfg)
    val = b.sample(valid, 128, 32, torch.Generator().manual_seed(1803), cfg)
    check = b.sample(valid, 256, 256, torch.Generator().manual_seed(2001), cfg)
    base = qp.checkpoint(ito.OUT/"full.pt", cfg)
    wrapper = Wrapped(base, train)
    initial = {key: initial_check(base, wrapper, b.sample(s, 512, 8,
               torch.Generator().manual_seed(2002), cfg), cfg) for key,s in
               (("train", train), ("validation", valid))}
    nets = {"Ito": Wrapped(base)}
    logs, timing = [], {}
    for warm in (False, True):
        for dynamic in (False, True):
            kind = "dynamic" if dynamic else "frozen"
            name = ("warm_" if warm else "")+kind
            history, snapshots = fit(train, val, cfg, base, warm, dynamic, name)
            logs.extend(history)
            for budget, (state, step, best, elapsed) in snapshots.items():
                label = name if budget == 240 else name+"_480"
                if not warm and budget == 240:
                    saved = torch.load(b.OUT/f"{kind}.pt", map_location="cpu", weights_only=True)
                    for k in saved:
                        torch.testing.assert_close(state[k], saved[k], rtol=0, atol=0)
                net = Wrapped(base, train) if warm else b.Value(train)
                net.load_state_dict(state)
                nets[label] = net.eval()
                timing[label] = dict(checkpoint=step, best=best, seconds=elapsed)
                torch.save(state, OUT/f"{label}.pt")
                print(label, timing[label], flush=True)
    pd.DataFrame(logs).to_csv(OUT/"training.csv", index=False)
    config = dict(main9=raw, initial=initial, timing=timing, paths=[8,32,64,256],
                  seed=817, audit_seed=2001, exact_scratch=True)
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    detail = pd.concat([audit(net, check, cfg, key) for key, net in nets.items()])
    detail.to_csv(OUT/"cross_states.csv", index=False)
    summary = detail.groupby("model")[["value","grad_l1","cash_grad","h_cash","b_cash",
        "policy_l1","improvement","mc_l1"]].mean()
    for col in ("pde", "bellman"):
        summary[col+"_rms"] = detail.groupby("model")[col].apply(lambda x: np.sqrt((x*x).mean()))
    summary["max_gap"] = detail.groupby("model").gap.max()
    summary["min_F"] = detail.groupby("model").value.min()
    summary.to_csv(OUT/"cross_summary.csv")
    print(summary.to_string(), flush=True)
    active = frame[frame.date >= cfg.backtest_start]
    market = b.inputs(active, diag, cfg)
    returns = prev.read("adjusted_prices.csv").set_index("date")[cfg.tickers].pct_change().dropna()
    markets = prev.read("market_scenarios.csv")
    paths = {label: pd.read_csv(file, parse_dates=["date"], float_precision="round_trip")
             for label, file in [("Main9",prev.BASE/"daily_portfolio.csv"),
                                 ("Main15_daily",prev.OUT/"daily_daily.csv"),
                                 ("Main15_retrained",prev.OUT/"retrained_daily.csv")]}
    # Native reference policies first, then change extraction at fixed F.
    jobs = [("Ito","H"), ("dynamic","B"), ("frozen","F"), ("Ito","B"),
            ("dynamic","H"), ("frozen","H"), ("frozen","B")]
    jobs += [(key, "F" if "frozen" in key else "B") for key in nets
             if key.startswith("warm") or key.endswith("480")]
    refs = {"Ito_H": ito.OUT/"full_daily.csv", "dynamic_B": b.OUT/"dynamic_daily.csv",
            "frozen_F": b.OUT/"frozen_daily.csv"}
    for key, method in jobs:
        label = key+"_"+method
        if method == "H":
            policy = prev.Policy(base, active, cfg) if key == "Ito" else GradientPolicy(nets[key], market)
        else:
            policy = b.Policy(nets[key], market, method == "B")
        result = old._backtest(policy, returns, markets, cfg)
        d = result["daily"]
        np.testing.assert_array_equal(result["weekly"].date.values, active.date.values)
        if label in refs:
            saved = pd.read_csv(refs[label], parse_dates=["date"], float_precision="round_trip")
            for col in ["wealth","turnover","weekly_policy_applied",*d.filter(regex="^weight_").columns]:
                np.testing.assert_array_equal(d[col], saved[col])
        result["weekly"].to_csv(OUT/f"{label}_weekly.csv", index=False)
        paths[label] = d
        print(label, d.wealth.iloc[-1], flush=True)
    rows = []
    fig, axes = plt.subplots(2, 1, figsize=(12,8), sharex=True)
    for label, d in paths.items():
        assert len(d) == 2007
        np.testing.assert_array_equal(d.date, paths["Main9"].date)
        np.testing.assert_array_equal(d.filter(regex="^return_"), paths["Main9"].filter(regex="^return_"))
        d.to_csv(OUT/f"{label}_daily.csv", index=False)
        rows.append(dict(model=label, **qp.performance(d, cfg, 0)))
        if label in ("Ito_H","Ito_B","dynamic_H","dynamic_B","warm_dynamic_B","warm_frozen_F"):
            axes[0].plot(d.date, d.wealth, label=label)
            axes[1].plot(d.date, d.weight_BOXX, label=label)
    axes[0].set_ylabel("Wealth USD")
    axes[1].set_ylabel("Cash weight")
    for ax in axes:
        ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUT/"paths.png")
    plt.close(fig)
    table = pd.DataFrame(rows).set_index("model")
    for ref in ("Main9", "Ito_H"):
        table["beats_"+ref] = (table.cagr > table.loc[ref,"cagr"]) & (
            table.sharpe_ratio > table.loc[ref,"sharpe_ratio"])
    table.to_csv(OUT/"metrics.csv")
    trace = pd.DataFrame(logs).dropna(subset=["validation"])
    fig, axes = plt.subplots(1, 2, figsize=(12,5))
    for ax, col in zip(axes, ["validation","cash_grad"]):
        trace.pivot(index="step", columns="model", values=col).plot(ax=ax, title=col)
    axes[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(OUT/"training.png")
    plt.close(fig)
    cols = "cagr sharpe_ratio maximum_drawdown annualized_volatility final L1 cash cash2020 beats_Main9 beats_Ito_H".split()
    cash = table.cash
    operator = .5*((cash.Ito_B-cash.Ito_H)+(cash.dynamic_B-cash.dynamic_H))
    value = .5*((cash.dynamic_H-cash.Ito_H)+(cash.dynamic_B-cash.Ito_B))
    report = f"""# Main20 | 가치함수와 정책 추출의 분리

Main17에서 Main18 갱신형으로 바꿀 때 평균 현금 비중 차이는
{100*(cash.dynamic_B-cash.Ito_H):.3f}%p다. 두 교체 순서를 평균한
가치함수 교체 기여는 {100*value:.3f}%p, 추출법 교체 기여는 {100*operator:.3f}%p다.
이는 각 전략의 누적 경로 차이를 분해한 수치다. 학습식, 입력, 출력 구조 및
초기화 중 어느 하나의 인과효과로 해석할 수 없다.

## 역사적 평가
H는 Main17 기울기 정책, B는 확률적 분산 전이 선행 최적화, F는 분산 동결
선행 최적화다. Ito는 Main17 전체 모형이며 dynamic과 frozen은 Main18이다.
480은 추가 예산 실험이다. 나머지는 240회다. cash2020은 2~4월 평균이다.
두 승리 열은 해당 비교군보다 CAGR과 Sharpe가 모두 높을 때만 참이다.

```
{table[cols].to_string()}
```

## 2018 검증 상태 256개
같은 시간, 비중, 평균, 일별 분산, 상관, 월별 GARCH 계수와 충격을 썼다.
cash_grad는 위험자산에서 같은 양씩 빼 현금으로 옮기는 방향의 미분이다.
h_cash와 b_cash는 각각 한 번의 실행으로 늘어난 현금 비중이며 음수는 매수다.
policy_l1은 실행 비중 변화 차이, improvement는 같은 연속가치에서 H의
조건부 목적값에서 B의 목적값을 뺀 값이다. 공통 확률 전이 256경로를 사용했다.
mc_l1은 64경로와 256경로의 실행 차이, max_gap은 3회와 8회 최적화 차이다.
전역 최적성은 보장하지 않는다. 미분식과 이산식 잔차는 같은 열 안에서만 비교한다.

```
{summary.to_string()}
```

## 모형과 검증
p=1-gamma=-1이므로 W^p/p로 나누면 최소화다. 비용 k=1은 거래속도
제곱에 곱하며 부에서 차감하지 않는다. H는 -grad F/(2k)에 접선 제약과
Main9의 최종 단체 투영을 적용한다. B와 F는 속도 상한 0.5와 유한기간
실행 가능성을 함께 투영한다. 경계 처리는 원본에 따라 다르다. 간격은 5/252,
만기 직전에는 단축한다. 월초에 정책 시계를 재설정한다.
Main17은 연율 공분산을 입력하며 F=잔여시간 곱하기 softplus다.
Main18은 로그 분산, 상관과 전이계수를 쓰며 F=tau+0.1 tau^2 N이다.
둘 모두 만기 0이다. Main18과 보정망의 양성은 구조적으로 보장되지 않는다.
선행 평가 시 시나리오별 분산으로 연율 공분산을 다시 구성한다.

warm은 고정 Main17에 출력층을 0으로 시작하는 Main18 보정항 0.1 tau^2 N을
더한다. 훈련 및 검증 각 512개에서 초기 F와 비중 미분 차이가 정확히 0이었다.
Main17 사전학습 240회와 별도 고정망이 추가되므로 순수 초기화 비교에는 한계가 있다.
같은 시드 817, Adam, 정규화 및 학습 충격을 사용했다. 2018년 검증 잔차로
각 예산 내 체크포인트를 선택했다. 480회는 240회 경로의 연장이다.
학습 로그 near와 far는 각각 잔여 126일 이하와 378일 초과의 잔차 RMS다.
반복 관찰한 2019~2026년 성과로 설정을 고르지 않았다. 세 원본의 일별
자산, 비중, 회전율 및 결정 일정을 정확히 재현했다.
"""
    (OUT/"report.md").write_text(report, encoding="utf-8")
    print(table[cols].to_string())


if __name__ == "__main__":
    main()

