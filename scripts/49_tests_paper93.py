"""Paper 93: pre-specified tests H1, H1b, H2, H3, H4 (design v1.0, frozen 18 Dec 2026). Run after script 48.
Outputs: results/paper93/summary_tests.json and T_*.csv."""
import os, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..')
P = os.path.join(R, 'data', 'processed'); RES = os.path.join(R, 'results', 'paper93')
rng = np.random.default_rng(93)
NB = 2000
S = {}

T = pd.read_csv(os.path.join(P, 'paper93_monthly.csv'))
O = pd.read_csv(os.path.join(P, 'paper93_ocean_monthly_1991_2025.csv'))
O['k'] = O.year * 12 + O.month - 1
for L in (1, 2):
    lag = O[['k', 'ssta']].copy(); lag['k'] += L
    T = T.merge(lag.rename(columns={'ssta': f'ssta_l{L}'}), left_on=T.year * 12 + T.month - 1, right_on='k', how='left').drop(columns=['k', 'key_0'], errors='ignore')
T['tt'] = (T.year - 2011) * 12 + T.month - 1
T['ly'] = np.log(T.t)

def fit(df, x='ssta', hac=12, spline=True):
    f = f'ly ~ C(month) + {"cr(tt, df=4)" if spline else "tt"} + {x} + oni + dmi'
    return smf.ols(f, df).fit(cov_type='HAC', cov_kwds={'maxlags': hac})

# ---------------- H1 ----------------
h1 = {}
for x in ['ssta', 'ssta_l1', 'ssta_l2']:
    m = fit(T, x); h1[x] = dict(beta=m.params[x], se=m.bse[x], p=m.pvalues[x], pct_per_C=100 * (np.exp(m.params[x]) - 1),
                                oni=m.params['oni'], p_oni=m.pvalues['oni'], dmi=m.params['dmi'], p_dmi=m.pvalues['dmi'], r2=m.rsquared, n=int(m.nobs))
ps = np.array([h1[x]['p'] for x in h1]); order = np.argsort(ps); holm = np.empty(3)
for r_, i in enumerate(order): holm[i] = min(1, max(ps[order[:r_ + 1]] * (3 - np.arange(r_ + 1))))
for i, x in enumerate(h1): h1[x]['p_holm'] = holm[i]
m0 = fit(T); T['res0'] = m0.resid
ex = T[T.year != 2024]; mx = fit(ex)
h1['ssta_excl2024'] = dict(beta=mx.params['ssta'], se=mx.bse['ssta'], p=mx.pvalues['ssta'], pct_per_C=100 * (np.exp(mx.params['ssta']) - 1), n=int(mx.nobs))
# moving-block bootstrap (rows, block 12) for beta
n = len(T); bs = []
for b in range(NB):
    st = rng.integers(0, n - 12 + 1, size=int(np.ceil(n / 12)))
    idx = np.concatenate([np.arange(s, s + 12) for s in st])[:n]
    try: bs.append(smf.ols('ly ~ C(month) + cr(tt, df=4) + ssta + oni + dmi', T.iloc[idx].reset_index(drop=True)).fit().params['ssta'])
    except Exception: pass
h1['ssta_block_boot_ci95'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; h1['n_boot_ok'] = len(bs)
# exploratory: CRW SSTA instead of OISST
mc = smf.ols('ly ~ C(month) + cr(tt, df=4) + crw_ssta + oni + dmi', T).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
h1['exploratory_crw_ssta'] = dict(beta=mc.params['crw_ssta'], p=mc.pvalues['crw_ssta'])
S['H1'] = h1

# ---------------- H1b: IOTC standardised index ----------------
I = pd.read_csv(os.path.join(P, 'paper93_iotc_quarterly.csv')); I['tt'] = (I.year - 1995) * 4 + I.quarter - 1
def fq(df): return smf.ols('mean ~ C(quarter) + cr(tt, df=4) + ssta + oni + dmi', df).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
mi = fq(I); mie = fq(I[I.year != 2024])
S['H1b'] = dict(beta=mi.params['ssta'], se=mi.bse['ssta'], p=mi.pvalues['ssta'], pct_per_C=100 * (np.exp(mi.params['ssta']) - 1),
               oni=mi.params['oni'], p_oni=mi.pvalues['oni'], dmi=mi.params['dmi'], p_dmi=mi.pvalues['dmi'], n=int(mi.nobs), r2=mi.rsquared,
               excl2024=dict(beta=mie.params['ssta'], p=mie.pvalues['ssta'], n=int(mie.nobs)),
               iotc_annual_mean_log=I.groupby('year')['mean'].mean().loc[2021:2025].round(3).to_dict())

# ---------------- H2: out-of-sample 2024 and 2025 ----------------
tr = T[T.year <= 2023].copy()
F0 = 'ly ~ C(month) + tt'; F1 = 'ly ~ C(month) + tt + ssta + oni + dmi'
def share(train, target_year):
    a = smf.ols(F0, train).fit(); b = smf.ols(F1, train).fit(); te = T[T.year == target_year]
    sm0 = np.mean(np.exp(a.resid)); sm1 = np.mean(np.exp(b.resid))
    p0 = float(np.sum(np.exp(a.predict(te)) * sm0)); p1 = float(np.sum(np.exp(b.predict(te)) * sm1)); ob = float(te.t.sum())
    return p0, p1, ob, (p0 - p1) / (p0 - ob) if p0 != ob else np.nan, a, b
h2 = {}
for yv in (2024, 2025):
    p0, p1, ob, sh, a, b = share(tr, yv)
    # residual moving-block bootstrap on M1 fit
    boots = []
    fitted = b.fittedvalues.values; res = b.resid.values; nn = len(res)
    for _ in range(NB):
        st = rng.integers(0, nn - 12 + 1, size=int(np.ceil(nn / 12)))
        rr = np.concatenate([res[s:s + 12] for s in st])[:nn]
        tb = tr.copy(); tb['ly'] = fitted + rr
        q0, q1, _, s2, _, _ = share(tb, yv)
        boots.append((q0, q1, s2))
    boots = np.array(boots)
    h2[str(yv)] = dict(observed_kt=ob / 1e3, pred_M0_kt=p0 / 1e3, pred_M1_kt=p1 / 1e3, shortfall_M0_kt=(p0 - ob) / 1e3,
                       share_explained=sh, share_ci95=[float(np.nanpercentile(boots[:, 2], 2.5)), float(np.nanpercentile(boots[:, 2], 97.5))],
                       M1_pred_ci95_kt=[float(np.percentile(boots[:, 1], 2.5) / 1e3), float(np.percentile(boots[:, 1], 97.5) / 1e3)],
                       M1_ssta_beta_train=b.params['ssta'], M1_ssta_p_train=b.pvalues['ssta'])
ann = O.groupby('year').agg(ssta=('ssta', 'mean'), dhw_max=('dhw_max', 'max')).reset_index()
ann['rank_ssta'] = ann.ssta.rank(ascending=False).astype(int)
h2['annual_ssta_rank_2024_of_1991_2025'] = int(ann.set_index('year').rank_ssta[2024]); h2['annual_ssta_top5'] = ann.nlargest(5, 'ssta')[['year', 'ssta']].round(3).values.tolist()
h2['dhw_max_by_year_2011_2025'] = ann[ann.year >= 2011].set_index('year').dhw_max.round(2).to_dict()
S['H2'] = h2
ann.to_csv(os.path.join(RES, 'T_ocean_annual.csv'), index=False)

# ---------------- H3: gear ----------------
G = pd.read_csv(os.path.join(P, 'paper93_gear_species.csv'))
pl = G[G.species == 'Skipjack'].set_index('year').pole_line; hl = G[G.species == 'Yellowfin tuna'].set_index('year').hand_line
plY = G[G.species == 'Yellowfin tuna'].set_index('year').pole_line
rows = []
for yv in range(2021, 2026):
    rows.append(dict(pair=f'{yv-1}-{yv}', dlog_PL_skj=np.log(pl[yv] / pl[yv - 1]), dlog_HL_yft=np.log(hl[yv] / hl[yv - 1]), dlog_PL_yft=np.log(plY[yv] / plY[yv - 1])))
G3 = pd.DataFrame(rows); G3['diff_PLskj_minus_HLyft'] = G3.dlog_PL_skj - G3.dlog_HL_yft
G3.to_csv(os.path.join(RES, 'T_H3_gear.csv'), index=False)
S['H3'] = dict(table=G3.round(3).to_dict('records'), rank_2024_diff_most_negative=int(G3.diff_PLskj_minus_HLyft.rank().iloc[3]), n_pairs=len(G3))

# ---------------- H4: atolls ----------------
A = pd.read_csv(os.path.join(P, 'paper93_atoll_year.csv'))
w = A[A.atoll != "Male'"].pivot(index='atoll', columns='year', values=['cpt', 'ssta_cell', 'trips', 'catch_t'])
d = pd.DataFrame({'dlog_cpt': np.log(w['cpt'][2024] / w['cpt'][2023]), 'dssta': w['ssta_cell'][2024] - w['ssta_cell'][2023],
                  'dlog_trips': np.log(w['trips'][2024] / w['trips'][2023]), 'dlog_catch': np.log(w['catch_t'][2024] / w['catch_t'][2023])}).dropna()
rho, _ = stats.spearmanr(d.dssta, d.dlog_cpt); perm = [stats.spearmanr(rng.permutation(d.dssta.values), d.dlog_cpt)[0] for _ in range(10000)]
pperm = float(np.mean(np.abs(perm) >= abs(rho)))
d['share_trips'] = d.dlog_trips / d.dlog_catch
d.round(4).to_csv(os.path.join(RES, 'T_H4_atolls.csv'))
nat = A[A.atoll != "Male'"].groupby('year')[['catch_t', 'trips']].sum()
S['H4'] = dict(n_atolls=int(len(d)), spearman_rho=float(rho), p_perm=pperm, dssta_range=[float(d.dssta.min()), float(d.dssta.max())],
               atolls_cpt_fell=int((d.dlog_cpt < 0).sum()), atolls_trips_fell=int((d.dlog_trips < 0).sum()),
               national_decomp_2023_2024=dict(dlog_catch=float(np.log(nat.catch_t[2024] / nat.catch_t[2023])),
                                              dlog_trips=float(np.log(nat.trips[2024] / nat.trips[2023])),
                                              dlog_cpt=float(np.log((nat.catch_t[2024] / nat.trips[2024]) / (nat.catch_t[2023] / nat.trips[2023])))))

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 5)
    if isinstance(o, np.integer): return int(o)
    return o
json.dump(clean(S), open(os.path.join(RES, 'summary_tests.json'), 'w'), indent=1)
print(json.dumps(clean(S), indent=1))
