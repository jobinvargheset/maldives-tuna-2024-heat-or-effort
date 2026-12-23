"""Paper 93 revision checks (exploratory, added after Draft 1 review, 18 Dec 2026).
R1 H2 baseline sensitivity; R2 rolling one-month-ahead forecast test of lagged SST anomaly; R3 atoll change in trips vs change in SST anomaly.
Writes results/paper93/revision_checks.json."""
import os, json
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); D = os.path.join(R, 'data', 'processed'); RS = os.path.join(R, 'results', 'paper93')
T = pd.read_csv(os.path.join(D, 'paper93_monthly.csv')).sort_values(['year', 'month']).reset_index(drop=True)
T['tt'] = np.arange(len(T)); T['ly'] = np.log(T.t)
for k in (1, 2): T[f'ssta_l{k}'] = T.ssta.shift(k)
out = {}

# R1: share of 2024 shortfall explained, across baselines (point estimates)
te = T[T.year == 2024]; obs = te.t.sum()
def total(f, d):
    m = smf.ols(f, d).fit(); return float((np.exp(m.predict(te)) * np.mean(np.exp(m.resid))).sum())
base = {'linear trend, 2011-2023 (main)': ("C(month)+tt", T[T.year <= 2023]),
        'linear trend, 2016-2023': ("C(month)+tt", T[(T.year >= 2016) & (T.year <= 2023)]),
        'no trend, 2019-2023 level': ("C(month)", T[(T.year >= 2019) & (T.year <= 2023)])}
r1 = []
for nm, (f0, d) in base.items():
    m = smf.ols('ly~' + f0, d).fit(); t25 = T[T.year == 2025]
    p25 = float((np.exp(m.predict(t25)) * np.mean(np.exp(m.resid))).sum() / 1e3)
    for lab, add in [('lag 0', '+ssta+oni+dmi'), ('lag 1', '+ssta_l1+oni+dmi'), ('lag 0 + quadratic', '+ssta+I(ssta**2)+oni+dmi')]:
        dd_ = d.dropna(subset=['ssta_l1']) if lab == 'lag 1' else d  # same rows for M0 and M1
        p0 = total('ly~' + f0, dd_); p1 = total('ly~' + f0 + add, dd_)
        r1.append(dict(baseline=nm, ocean_terms=lab, pred_M0_kt=p0 / 1e3, pred_M1_kt=p1 / 1e3, obs_kt=obs / 1e3, share=(p0 - p1) / (p0 - obs), baseline_pred_2025_kt=p25))
out['R1_h2_baselines'] = r1; out['R1_obs_2025_kt'] = T[T.year == 2025].t.sum() / 1e3
out['R1_training_ssta_max'] = float(T[T.year <= 2023].ssta.max()); out['R1_months_2024_above'] = int((te.ssta > out['R1_training_ssta_max']).sum())

# R2: rolling-origin one-month-ahead forecasts, Jan 2016 - Dec 2025, expanding window
e0, e1, idx = [], [], []
for i in T.index[(T.year >= 2016)]:
    d = T.loc[2:i - 1]  # from first month with lag 2 available
    m0 = smf.ols('ly~C(month)+tt', d).fit(); m1 = smf.ols('ly~C(month)+tt+ssta_l1', d).fit()
    x = T.loc[[i]]; e0.append(float(x.ly.iloc[0] - m0.predict(x).iloc[0])); e1.append(float(x.ly.iloc[0] - m1.predict(x).iloc[0])); idx.append(i)
e0, e1 = np.array(e0), np.array(e1); dd = np.abs(e0) - np.abs(e1)  # positive = SST model better
md = smf.ols('dd~1', pd.DataFrame({'dd': dd})).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
yr = T.loc[idx, 'year'].values
out['R2_forecast'] = dict(n=len(dd), mae_base=float(np.mean(np.abs(e0))), mae_sst=float(np.mean(np.abs(e1))),
                          mae_gain=float(dd.mean()), dm_t=float(md.tvalues.iloc[0]), dm_p=float(md.pvalues.iloc[0]),
                          share_months_better=float((dd > 0).mean()),
                          excl2024=dict(mae_base=float(np.mean(np.abs(e0[yr != 2024]))), mae_sst=float(np.mean(np.abs(e1[yr != 2024])))),
                          y2024=dict(mae_base=float(np.mean(np.abs(e0[yr == 2024]))), mae_sst=float(np.mean(np.abs(e1[yr == 2024])))))
md2 = smf.ols('dd~1', pd.DataFrame({'dd': dd[yr != 2024]})).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
out['R2_forecast']['excl2024'].update(mae_gain=float(dd[yr != 2024].mean()), dm_p=float(md2.pvalues.iloc[0]))

# R3: atoll change in trips 2023->2024 vs change in SST anomaly
H = pd.read_csv(os.path.join(RS, 'T_H4_atolls.csv'), index_col=0)
col_t = [c for c in H.columns if 'trip' in c.lower() and 'log' in c.lower()]
A = pd.read_csv(os.path.join(D, 'paper93_atoll_year.csv')); A = A[A.atoll != "Male'"]
w = A[A.year.isin([2023, 2024])].pivot(index='atoll', columns='year', values=['trips', 'ssta_cell'])
dtr = np.log(w['trips'][2024] / w['trips'][2023]); dss = w['ssta_cell'][2024] - w['ssta_cell'][2023]
rho = stats.spearmanr(dtr, dss).statistic; rng = np.random.default_rng(93)
perm = np.array([stats.spearmanr(rng.permutation(dtr.values), dss.values).statistic for _ in range(10000)])
out['R3_atoll_trips_vs_dssta'] = dict(n=int(len(dtr)), rho=float(rho), p_perm=float(np.mean(np.abs(perm) >= abs(rho))))
# R4 (added for v3): residual moving-block bootstrap interval for the lag-1 share (same method as H2 in script 49)
def boot_share(train, f0, f1, nb=2000, seed=931):
    rg = np.random.default_rng(seed); te_ = T[T.year == 2024]; ob = te_.t.sum()
    def sh(d):
        a = smf.ols(f0, d).fit(); b = smf.ols(f1, d).fit()
        p0 = np.sum(np.exp(a.predict(te_)) * np.mean(np.exp(a.resid))); p1 = np.sum(np.exp(b.predict(te_)) * np.mean(np.exp(b.resid)))
        return (p0 - p1) / (p0 - ob), b
    s0, b = sh(train); fitted = b.fittedvalues.values; res = b.resid.values; nn = len(res); bs = []
    for _ in range(nb):
        st = rg.integers(0, nn - 12 + 1, size=int(np.ceil(nn / 12))); rr = np.concatenate([res[k:k + 12] for k in st])[:nn]
        tb = train.copy(); tb['ly'] = fitted + rr; bs.append(sh(tb)[0])
    return dict(share=float(s0), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
trl = T[(T.year <= 2023)].dropna(subset=['ssta_l1'])
out['R4_boot'] = {'linear trend 2011-2023, lag 1': boot_share(trl, 'ly~C(month)+tt', 'ly~C(month)+tt+ssta_l1+oni+dmi'),
                  'no trend 2019-2023, lag 1': boot_share(T[(T.year >= 2019) & (T.year <= 2023)], 'ly~C(month)', 'ly~C(month)+ssta_l1+oni+dmi'),
                  'no trend 2019-2023, lag 0': boot_share(T[(T.year >= 2019) & (T.year <= 2023)], 'ly~C(month)', 'ly~C(month)+ssta+oni+dmi')}
json.dump(out, open(os.path.join(RS, 'revision_checks.json'), 'w'), indent=1)
pd.DataFrame(r1).to_csv(os.path.join(RS, 'T_R1_h2_baselines.csv'), index=False)
print(pd.DataFrame(r1).round(3).to_string()); print(json.dumps({k: v for k, v in out.items() if k != 'R1_h2_baselines'}, indent=1))
