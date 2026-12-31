"""Generate a reproducible private report for the real-history pilot."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .stage4_historical import ROOT, OUT, HIST, SYMS

def block_delta(score,nboot=4000):
    y=score.pivot(index=['date','ticker'],columns='model',values='crps')
    days=sorted(y.index.get_level_values('date').unique())
    rng=np.random.default_rng(4801); out=[]
    for model in y.columns:
        if model=='P':continue
        day=[(float((y.loc[d,model]-y.loc[d,'P']).sum()),int(y.loc[d,model].notna().sum())) for d in days]
        total=np.asarray(day,float); n=len(days)
        if n<3:continue
        ids=(rng.integers(0,n,size=(nboot,int(np.ceil(n/3)),1))+np.arange(3))%n
        ids=ids.reshape(nboot,-1)[:,:n]
        boot=total[ids].sum(axis=1);delta=boot[:,0]/boot[:,1]
        out.append(dict(model=model,n_pairs=int(total[:,1].sum()),date_clusters=n,delta_crps=total[:,0].sum()/total[:,1].sum(),low=np.quantile(delta,.025),high=np.quantile(delta,.975),block_length=3))
    return pd.DataFrame(out)
def table(d,cols=None,scale=4):
    d=d if cols is None else d[cols]
    h='| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |'
    return h+'\n'+'\n'.join('| '+' | '.join(f'{x:.{scale}f}' if isinstance(x,(float,np.floating)) else str(x) for x in r)+' |' for r in d.itertuples(index=False,name=None))
def main():
    d=pd.read_csv(OUT/'calibration.csv');s=pd.read_csv(OUT/'matched_scores.csv');f=pd.read_csv(OUT/'forecast_summary.csv');p=pd.read_csv(OUT/'portfolio_summary.csv');v=pd.read_csv(OUT/'portfolio_daily.csv');t=pd.read_csv(OUT/'portfolio_targets.csv');i=pd.read_csv(OUT/'intake.csv')
    b=block_delta(s);b.to_csv(OUT/'crps_paired_block_bootstrap.csv',index=False)
    counts=[]
    for date in i.loc[i.status=='selected','date']:
        for ticker in SYMS:
            c=pd.read_csv(HIST/date/ticker/'chain_normalized.csv')
            counts.append(dict(date=date,ticker=ticker,contracts=len(c),asof_valid=int(c.asof_valid.sum()),quality_valid=int(c.quality_valid.sum())))
    counts=pd.DataFrame(counts);counts.to_csv(OUT/'historical_data_quality.csv',index=False)
    by=d.groupby('ticker').agg(cohorts=('wide_feasible','size'),hard_Q=('wide_feasible','sum'),ordinary_Q=('ordinary_feasible',lambda x:(x==True).sum())).reset_index()
    q=d[d.wide_feasible]; p10=p[p.fee==.001].copy()
    p10['return_pct']=100*p10.period_return;p10['mdd_pct']=100*p10.mdd;p10['daily_CVaR_pct']=100*p10.cvar_95_daily
    m=t[t.policy.str.endswith('matchedEW')].copy();mf=m.groupby('policy').agg(matches=('vol_match_feasible','sum'),cohorts=('date','size'),mean_abs_error=('vol_match_error',lambda x:x.abs().mean())).reset_index()
    text=f"""# GARCH Entropy — 4차 실제 역사 옵션 파일럿

## 데이터와 실험 설계
- Market Data 인증 API, 2026-01-05부터 21거래일 간격 사전 고정 표본 12개 중 11개 수집(1–11월); 12월은 잔여 9크레딧에서 중단. 자동수집 예약, 유료 전환 및 실주문 없음.
- {len(counts)}개 종목-일자, 실제 계약 {counts.contracts.sum():,}개, 같은 세션 {counts.asof_valid.sum():,}개, 양의 정상 bid/ask 및 상대 스프레드 30% 이하 {counts.quality_valid.sum():,}개. 원자료는 로컬 비공개.
- 6종목 MSFT/JPM/XOM/KO/JNJ/CAT, SGOV 현금성 ETF. 756일 과거 수익률로 Student-t GARCH 추정, 24,000 경로. 같은 만기 중 21거래일에 가장 가까운 만기를 결과와 무관하게 선택. 과거 Treasury 곡선(전 거래일 또는 이전) 및 trailing dividend yield 근사만 사용. 미국식 옵션의 조기행사 프리미엄은 CRR 80-step/160-step 민감도로 조정하며 실제 유럽형 호가가 아니다.
- 정확한 수익률 계산은 만기의 실제 종가로 평가, 배당 전 종가 수익률. 포트폴리오는 다음 종가 실행, 다음 정기 관측 후 실행 종가까지 보유, 조정종가 총수익률과 SGOV 과거 수익률 기반 예측. 만기와 약 21일 보유기간은 근사적으로 일치. 사후 수집한 자료의 역사적 재연이며 당시 투자 판단의 실시간 기록은 아니다.
- 옵션 체인 후보: 최소 전체 10개, OTM 풋·콜 각각 3개, 미국형 조정 후 각각 3개. 16개 층화 OTM 후보, 부적격 체인은 P만 유지. 넓은 고정 지지집합 [0.60,1.55]를 기본으로 P 꼬리 및 행사가 범위로 확장, 행사가 노드 포함. 작은 양의 floor 1e-6. Q는 상대 엔트로피 최소화와 실제 조정 호가 제약, soft fit 사용 안 함.

## 실제 Q 적합
{table(by)}
- 보통 P 지지집합: {int((d.ordinary_feasible==True).sum())}/{len(d)}; 확장: {len(q)}/{len(d)}. 부적격은 대부분 양방향 OTM 부족.
- 확장 지지집합의 최대 정규화 forward 오차 {q.forward_error.abs().max():.3g}, 최대 가격구간 위반 {q.max_spread_violation.abs().max():.3g}. 평균 KL {q.kl.mean():.5f}; 보통 지지집합 외 Q 질량 평균 {q.q_outside_ordinary.mean():.2%}, 최대 {q.q_outside_ordinary.max():.2%}.
- Q는 위험중립 가격측도이지 미래 실제 확률이 아니다. 위 적합은 선택된 호가와 모델 의존적 조기행사 보정의 적합성이다.

## 실제 만기 종가에 대한 예측 점수
같은 Q 적격 종목-일자의 P와 Q/고정 theta=0.20 Fusion만 비교했다. CRPS/Brier/NLPD는 낮을수록 좋다.
{table(f)}

3개 날짜 단위 순환 블록 부트스트랩, 4,000회. 날짜 내 종목 상관을 보존한다. 11개 날짜에 불과하고 일부 만기는 겹치므로 추론은 탐색적이다.
{table(b)}
Q가 유리해도 정보 개선의 증거이지 Q가 P의 대체라는 결론은 아니다. theta, 지지집합, 자산에 대한 사후 튜닝 금지. 별도 holdout 필요.

## 가상 리밸런싱 (거래비용 10bp, 편도)
{table(p10,['policy','days','return_pct','mdd_pct','daily_excess_sharpe','sortino','daily_CVaR_pct','turnover'])}
- 0/5/10/30bp 결과는 portfolio_summary.csv. 1년 미만 기간 수익률이며 CAGR로 표기하지 않았다. Sharpe는 SGOV 대비 일별 초과수익률의 연율화 기술통계. 231일의 짧은 기간이라 지속성 판단 불가.
- Fusion는 Q 적격 종목에만 적용하고 나머지는 P 사용. 일자별 Q 적용 비중을 targets에 기록. 원래 M00–14 전 모델을 완전 검증한 것은 아님: 동적 P-Q 위험회피·커널·성과 적응형 theta는 일관된 충분한 Q 이력이 필요해 보류.
- 위험매칭 EW는 정확한 ex-ante P 변동성 매칭 여부를 함께 기록한다. 매칭 불가능한 행은 비교 대조군의 근사치다.
{table(mf)}
- 원래 연구의 P-Q 정보가 분포 예측을 개선하더라도 그것이 포트폴리오 수익률로 직결되는 것은 아니다. 이 파일럿은 모형 선택을 위한 탐색 관찰이며 독립 검증 없이 우월성을 전제하지 않는다.

## 재현
`uv run python -m garch_entropy.stage4_historical --workers 4`
`uv run python -m garch_entropy.stage4_report`

과거 옵션 CSV는 이미 수집한 로컬 데이터를 참조. 재실행은 API 요청이나 예약 작업을 발생시키지 않는다.
"""
    (OUT/'stage4_research_report.md').write_text(text,encoding='utf8')
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(f.model,f.CRPS,color='#267a90');ax.set_ylabel('Mean CRPS (lower is better)');ax.set_title('Paired retrospective expiry forecasts');ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(OUT/'forecast_crps.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5)); use=['EqualWeight','P_CRRA','FixedDRO','Geometric20_CRRA','Arithmetic20_CRRA','Macro20_CRRA']
    for name,g in v[(v.fee==.001)&v.policy.isin(use)].groupby('policy'):
        ax.plot(pd.to_datetime(g.date),g.nav,label=name)
    ax.legend();ax.set_ylabel('Research NAV');ax.set_title('Retrospective pilot / 10 bp per side');fig.tight_layout();fig.savefig(OUT/'portfolio_paths.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
