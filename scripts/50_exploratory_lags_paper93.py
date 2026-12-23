"""Paper 93, EXPLORATORY (not pre-specified): lagged-SSTA models without 2024, and share of the 2024 shortfall explained by lagged-SSTA models (fit 2011-2023)."""
import os, json, numpy as np, pandas as pd, statsmodels.formula.api as smf
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); P = os.path.join(R, 'data', 'processed')
T = pd.read_csv(os.path.join(P, 'paper93_monthly.csv')); O = pd.read_csv(os.path.join(P, 'paper93_ocean_monthly_1991_2025.csv'))
O['k'] = O.year * 12 + O.month - 1; T['k'] = T.year * 12 + T.month - 1
for L in (1, 2): T = T.merge(O[['k', 'ssta']].assign(k=O.k + L).rename(columns={'ssta': f'l{L}'}), on='k', how='left')
T['tt'] = (T.year - 2011) * 12 + T.month - 1; T['ly'] = np.log(T.t); out = {}
for x in ['l1', 'l2']:
    m = smf.ols(f'ly ~ C(month) + cr(tt, df=4) + {x} + oni + dmi', T[T.year != 2024]).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    out[f'{x}_excl2024'] = dict(beta=round(m.params[x], 4), p=round(m.pvalues[x], 5))
tr = T[T.year <= 2023]; te = T[T.year == 2024]; a = smf.ols('ly ~ C(month) + tt', tr).fit(); p0 = (np.exp(a.predict(te)) * np.mean(np.exp(a.resid))).sum()
for x in ['ssta', 'l1', 'l2', 'ssta + l1 + l2']:
    b = smf.ols(f'ly ~ C(month) + tt + {x} + oni + dmi', tr).fit(); p1 = (np.exp(b.predict(te)) * np.mean(np.exp(b.resid))).sum()
    out[f'share_2024_{x.replace(" ", "")}'] = dict(pred_M1_kt=round(p1 / 1e3, 1), share=round((p0 - p1) / (p0 - te.t.sum()), 3))
json.dump(out, open(os.path.join(R, 'results', 'paper93', 'exploratory_lags.json'), 'w'), indent=1); print(json.dumps(out, indent=1))
