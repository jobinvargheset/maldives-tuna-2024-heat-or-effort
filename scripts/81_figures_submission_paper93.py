"""Paper 93 figures for submission (layout and labels only; same data and models as script 51). Reads data/processed/paper93_* and results/paper93/*; writes Paper 93 folder figures/v1 (PNG 400 dpi + PDF)."""
import os, re, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.io import netcdf_file
import statsmodels.formula.api as smf

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..'); D = os.path.join(R, 'data', 'processed'); X = os.path.join(R, 'data', 'raw', 'paper93')
RS = os.path.join(R, 'results', 'paper93'); FG = os.path.join(R, 'figures'); os.makedirs(FG, exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'stixsans', 'font.size': 8.5, 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False})
RED, BLU, GRY, ORA, GRN = '#c0392b', '#2c6fbb', '#7f8c8d', '#e67e22', '#27ae60'
def save(f, n): f.savefig(os.path.join(FG, n + '.png'), dpi=600, bbox_inches='tight'); f.savefig(os.path.join(FG, n + '.pdf'), bbox_inches='tight'); plt.close(f)
S = json.load(open(os.path.join(RS, 'summary_tests.json')))
T = pd.read_csv(os.path.join(D, 'paper93_monthly.csv')); T['date'] = pd.to_datetime(dict(year=T.year, month=T.month, day=15)); T['tt'] = (T.year - 2011) * 12 + T.month - 1; T['ly'] = np.log(T.t)
O = pd.read_csv(os.path.join(D, 'paper93_ocean_monthly_1991_2025.csv')); O['date'] = pd.to_datetime(dict(year=O.year, month=O.month, day=15))
A = pd.read_csv(os.path.join(D, 'paper93_atoll_year.csv')); I = pd.read_csv(os.path.join(D, 'paper93_iotc_quarterly.csv')); G = pd.read_csv(os.path.join(D, 'paper93_gear_species.csv'))

# ---------- Fig 1: study design, plain journal style ----------
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
INK, G2, LN = '#1a1a1a', '#444444', '#3a3a3a'
f = plt.figure(figsize=(7.2, 4.5)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 63); ax.axis('off')
def box(x, y, w, h, t, ls, dash=False):
    st = (0, (3, 2)) if dash else '-'
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec=LN, lw=.7, ls=st)); ax.add_patch(Rectangle((x, y + h - 3.8), w, 3.8, fc='#f4f4f4' if dash else '#e3e8ef', ec=LN, lw=.7, ls=st))
    ax.text(x + w / 2, y + h - 1.9, t, ha='center', va='center', fontsize=7.6, fontweight='bold', color=INK); ax.text(x + w / 2, y + (h - 3.8) / 2, '\n'.join(ls), ha='center', va='center', fontsize=6.8, color=G2, linespacing=1.45)
def seg(x0, y0, x1, y1): ax.add_line(Line2D([x0, x1], [y0, y1], lw=.7, color=LN))
def arr(x, y0, y1): ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle='-|>', mutation_scale=7, lw=.7, color=LN, shrinkA=0, shrinkB=0))
for y, t in ((52.5, 'A   Data'), (33.5, 'B   Checks'), (10.5, 'C   Tests')): ax.text(1.4, y, t, rotation=90, ha='center', va='center', fontsize=8, fontweight='bold', color=INK)
w3 = 29.8; xs = [4.5 + i * (w3 + 2.3) for i in range(3)]
box(xs[0], 45.5, w3, 14.5, 'Catch and effort', ['National catch by month, 2011–2025', 'Catch by gear and species, 2020–2025', 'Catch and trips by atoll, 2017, 2020–2025'])
box(xs[1], 45.5, w3, 14.5, 'Ocean', ['Sea surface temperature (NOAA OISST)', 'Degree heating weeks (Coral Reef Watch)', 'ONI (El Niño) and DMI (Indian Ocean Dipole)'])
box(xs[2], 45.5, w3, 14.5, 'Catch rate', ['IOTC standardised logbook index', 'Pole-and-line skipjack', 'Quarterly, 1995–2025'])
cx = [x + w3 / 2 for x in xs]
for c in cx: seg(c, 45.5, c, 43)
seg(cx[0], 43, cx[2], 43); arr(cx[1], 43, 39.5)
box(19, 27.5, cx[1] * 2 - 38, 12, 'Data checks and frozen design', ['Eight Yearbook editions agree in all overlapping months; atolls add up to the national total', 'Tests frozen on 18 December 2026, before any model was fitted'])
seg(cx[1], 27.5, cx[1], 24)
T_ = [('H1  Monthly link', ['Log catch on SST,', 'ONI, DMI, season, trend', 'Lags 0–2, Holm'], 0), ('H1b  Catch rate', ['Same terms on the', 'quarterly logbook index', '1995–2025'], 0), ('H2  Prediction', ['Fit 2011–2023,', 'predict 2024 and 2025', 'Share of shortfall'], 0), ('H3  Gear', ['Pole-and-line skipjack', 'against handline', 'yellowfin'], 0), ('H4  Atolls', ['Trips and catch per trip', 'against local change', 'in SST anomaly'], 0), ('Exploratory', ['Other baselines and lags', 'Forecast test', 'Trips and local SST'], 1)]
w5 = (94 - 5 * 1.3) / 6; X5 = [4.5 + i * (w5 + 1.3) for i in range(6)]
seg(X5[0] + w5 / 2, 24, X5[5] + w5 / 2, 24)
for x, (t, l, d_) in zip(X5, T_): box(x, 3, w5, 15.5, t, l, bool(d_)); arr(x + w5 / 2, 24, 18.5)
for t_ in ax.texts:
    if t_.get_text() in [q[0] for q in T_]: t_.set_fontsize(6.9)
    if t_.get_text() in ['\n'.join(q[1]) for q in T_]: t_.set_fontsize(6.2)
f.savefig(os.path.join(FG, 'Fig1_design.png'), dpi=600); f.savefig(os.path.join(FG, 'Fig1_design.pdf')); plt.close(f)

# ---------- Fig 2: map ----------
nc = netcdf_file(os.path.join(X, 'oisst_mon_025.nc'), 'r', mmap=False); v = nc.variables['sst']; sst = v.data.astype(float)
if hasattr(v, 'scale_factor'): sst = sst * v.scale_factor
if hasattr(v, 'add_offset'): sst = sst + v.add_offset
sst[(sst < -5) | (sst > 40)] = np.nan; lat = nc.variables['lat'].data.copy(); lon = nc.variables['lon'].data.copy(); nc.close()
yr = O.year.values; mo = O.month.values
clim = np.stack([np.nanmean(sst[(mo == m) & (yr >= 1991) & (yr <= 2020)], axis=0) for m in range(1, 13)])
an24 = np.nanmean(np.stack([sst[i] - clim[mo[i] - 1] for i in np.where(yr == 2024)[0]]), axis=0)
cen = {'HA': (6.95, 72.95), 'HDh': (6.60, 73.05), 'Sh': (6.20, 73.20), 'N': (5.85, 73.35), 'R': (5.60, 72.95), 'B': (5.10, 73.05), 'Lh': (5.30, 73.50), 'K': (4.35, 73.50),
       'AA': (4.10, 72.85), 'ADh': (3.60, 72.85), 'V': (3.50, 73.50), 'M': (2.95, 73.55), 'F': (3.20, 72.95), 'Dh': (2.85, 72.90), 'Th': (2.30, 73.05), 'L': (1.85, 73.40),
       'GA': (0.75, 73.35), 'GDh': (0.40, 73.25), 'Gn': (-0.30, 73.43), 'S': (-0.62, 73.15)}
w = A.pivot(index='atoll', columns='year', values='catch_t'); ch = 100 * (w[2024] / w[2023] - 1)
f, ax = plt.subplots(figsize=(4.6, 6.2), layout='constrained')
im = ax.pcolormesh(lon, lat, an24, cmap='Reds', vmin=0.3, vmax=1.1, shading='auto'); cb = f.colorbar(im, ax=ax, shrink=.6, label='2024 mean SST anomaly (°C, vs 1991–2020)')
for a, (la, lo) in cen.items():
    c = ch.get(a, np.nan); s = 20 + 6 * abs(c) if np.isfinite(c) else 20
    ax.scatter(lo, la, s=s, c=BLU if c < 0 else GRN, ec='k', lw=.4, zorder=3); ax.text(lo + (.24 if lo >= 73.2 or a in 'HDh HA Th'.split() else -.24), la, f'{a} {c:+.0f}%'.replace('-', '−'), fontsize=6.6, va='center', ha='left' if lo >= 73.2 or a in 'HDh HA Th'.split() else 'right')
ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)'); ax.set_aspect('equal')
save(f, 'Fig2_map')

# ---------- Fig 3: monthly catch with M0/M1 out-of-sample ----------
tr = T[T.year <= 2023]; te = T[T.year >= 2024]
a = smf.ols('ly ~ C(month) + tt', tr).fit(); b = smf.ols('ly ~ C(month) + tt + ssta + oni + dmi', tr).fit()
p0 = np.exp(a.predict(te)) * np.mean(np.exp(a.resid)); p1 = np.exp(b.predict(te)) * np.mean(np.exp(b.resid))
f, ax = plt.subplots(2, 1, figsize=(7.2, 5.0), layout='constrained', gridspec_kw=dict(height_ratios=[2, 1]))
ax[0].plot(T.date, T.t / 1e3, c='k', lw=1, label='Observed catch'); ax[0].plot(te.date, p0 / 1e3, c=GRY, ls='--', lw=1.2, label='Season + trend (fitted 2011–2023)')
ax[0].plot(te.date, p1 / 1e3, c=RED, ls='--', lw=1.2, label='Season + trend + SST anomaly, ONI, DMI'); ax[0].axvspan(pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'), color=ORA, alpha=.12)
ax[0].set_ylabel('Catch (thousand t per month)'); ax[0].set_ylim(0, 30); ax[0].legend(frameon=False, fontsize=7, loc='upper left', ncol=3); ax[0].annotate('July 2024: 1.7 kt,\nlowest of 180 months', (pd.Timestamp('2024-07-15'), 1.7), (pd.Timestamp('2020-09-01'), 1.0), fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))
yy = T.groupby('year').t.sum() / 1e3; ax[1].bar(yy.index, yy.values, color=[ORA if y == 2024 else BLU for y in yy.index]); ax[1].set_ylabel('Annual (kt)')
ax[1].set_xticks(yy.index); ax[1].tick_params(axis='x', labelsize=7.5)
save(f, 'Fig3_catch_prediction')

# ---------- Fig 4: ocean indices ----------
o = O[(O.year >= 2011) & (O.year <= 2025)]
f, ax = plt.subplots(3, 1, figsize=(7.2, 5.2), sharex=True, layout='constrained')
ax[0].bar(o.date, o.ssta, width=25, color=np.where(o.ssta > 0, RED, BLU)); ax[0].set_ylabel('SST anomaly (°C)'); ax[0].axhline(0, c='k', lw=.4)
ax[1].fill_between(o.date, o.dhw_max, color=ORA, alpha=.7, step='mid'); ax[1].set_ylabel('Max DHW (°C-weeks)'); ax[1].axhline(4, c='k', ls=':', lw=.6); ax[1].text(o.date.iloc[2], 4.4, 'bleaching alert level 1', fontsize=6.5)
ax[2].plot(o.date, o.oni, c=RED, lw=1, label='ONI (El Niño +)'); ax[2].plot(o.date, o.dmi, c=BLU, lw=1, label='DMI (positive IOD +)'); ax[2].axhline(0, c='k', lw=.4); ax[2].legend(frameon=False, fontsize=7, ncol=2); ax[2].set_ylabel('Index')
for x in ax: x.axvspan(pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'), color=GRY, alpha=.12)
save(f, 'Fig4_ocean')

# ---------- Fig 5: IOTC index vs SSTA ----------
I['date'] = pd.to_datetime(dict(year=I.year, month=(I.quarter - 1) * 3 + 2, day=15))
f = plt.figure(figsize=(7.2, 3.5), layout='constrained'); gs = f.add_gridspec(2, 2, width_ratios=[1.9, 1]); ax = [f.add_subplot(gs[0, 0]), f.add_subplot(gs[:, 1])]; a2 = f.add_subplot(gs[1, 0], sharex=ax[0])
ax[0].fill_between(I.date, I.lo, I.hi, color=GRN, alpha=.25, lw=0); ax[0].plot(I.date, I['mean'], c=GRN, lw=1); ax[0].set_ylabel('Log catch-rate index'); ax[0].tick_params(labelbottom=False)
a2.plot(I.date, I.ssta, c=RED, lw=.9); a2.axhline(0, c='k', lw=.4); a2.set_ylabel('SST anomaly (°C)')
for q, t in ((ax[0], 'a'), (a2, 'b'), (ax[1], 'c')): q.text(.015, .97, t, transform=q.transAxes, fontweight='bold', va='top')
# partial residual plot
mm = smf.ols('mean ~ C(quarter) + cr(tt, df=4) + oni + dmi', I.assign(tt=(I.year - 1995) * 4 + I.quarter - 1)).fit(); ms = smf.ols('ssta ~ C(quarter) + cr(tt, df=4) + oni + dmi', I.assign(tt=(I.year - 1995) * 4 + I.quarter - 1)).fit()
ax[1].scatter(ms.resid, mm.resid, s=9, c=np.where(I.year == 2024, ORA, GRY), ec='none'); k = np.polyfit(ms.resid, mm.resid, 1); xx = np.linspace(ms.resid.min(), ms.resid.max(), 10); ax[1].plot(xx, np.polyval(k, xx), c='k', lw=1)
ax[1].set_xlabel('SST anomaly, adjusted (°C)'); ax[1].set_ylabel('Index, adjusted')
save(f, 'Fig5_iotc_index')

# ---------- Fig 6: gear and species ----------
f, ax = plt.subplots(figsize=(6.4, 3.0), layout='constrained'); yrs = sorted(G.year.unique()); x = np.arange(len(yrs)); wd = .27
skp = G[G.species == 'Skipjack'].set_index('year'); yft = G[G.species == 'Yellowfin tuna'].set_index('year')
ax.bar(x - wd, skp.pole_line[yrs] / 1e3, wd, color=BLU, label='Skipjack, pole-and-line'); ax.bar(x, yft.pole_line[yrs] / 1e3, wd, color=GRN, label='Yellowfin, pole-and-line')
ax.bar(x + wd, yft.hand_line[yrs] / 1e3, wd, color=ORA, label='Yellowfin, handline'); ax.set_xticks(x, yrs); ax.set_ylabel('Catch (thousand t)'); ax.set_ylim(0, 150); ax.legend(frameon=False, fontsize=7, ncol=3, loc='upper left')
save(f, 'Fig6_gear')

# ---------- Fig 7: atoll decomposition and scatter ----------
d = pd.read_csv(os.path.join(RS, 'T_H4_atolls.csv'), index_col=0).sort_values('dlog_catch')
f, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), layout='constrained', gridspec_kw=dict(width_ratios=[1.4, 1]))
y = np.arange(len(d)); ax[0].barh(y, d.dlog_trips, color=BLU, label='Change in trips'); ax[0].barh(y, d.dlog_cpt, left=np.where(d.dlog_cpt < 0, np.minimum(d.dlog_trips, 0), np.maximum(d.dlog_trips, 0)), color=ORA, label='Change in catch per trip')
ax[0].scatter(d.dlog_catch, y, c='k', s=8, zorder=3, label='Total change'); ax[0].set_yticks(y, d.index, fontsize=7); ax[0].axvline(0, c='k', lw=.5); ax[0].set_xlabel('Log change 2023→2024'); ax[0].legend(frameon=False, fontsize=6.5, loc='lower right')
ax[1].scatter(d.dssta, d.dlog_cpt, c=BLU, s=14); [ax[1].annotate(i, (r.dssta, r.dlog_cpt), xytext={'HA': (-13, -3), 'F': (-7, 5), 'ADh': (-4, -9), 'R': (-9, -3), 'Dh': (4, -8), 'AA': (4, -2), 'Sh': (4, 0), 'N': (4, -5), 'HDh': (-5, 4)}.get(i, (3, 2)), textcoords='offset points', fontsize=6) for i, r in d.iterrows()]
ax[1].axhline(0, c='k', lw=.5); ax[1].set_xlabel('Change in SST anomaly (°C)'); ax[1].set_ylabel('Log change in catch per trip')
save(f, 'Fig7_atolls')

# ---------- Fig 8: 3D surface from lag-1 model ----------
L = O[['year', 'month', 'ssta']].copy(); L['k'] = L.year * 12 + L.month - 1 + 1
T2 = T.assign(k=T.year * 12 + T.month - 1).merge(L[['k', 'ssta']].rename(columns={'ssta': 'l1'}), on='k')
m = smf.ols('ly ~ C(month) + cr(tt, df=4) + l1 + oni + dmi', T2).fit(); sm = np.mean(np.exp(m.resid))
ms_, ss_ = np.arange(1, 13), np.linspace(-0.3, 1.2, 25); MM, SS = np.meshgrid(ms_, ss_)
base = pd.DataFrame(dict(month=MM.ravel(), tt=T2.tt.max(), l1=SS.ravel(), oni=0, dmi=0)); Z = (np.exp(m.predict(base)) * sm).values.reshape(MM.shape) / 1e3
f = plt.figure(figsize=(6, 4.4)); ax = f.add_subplot(projection='3d'); ax.plot_surface(MM, SS, Z, cmap='viridis', lw=0, alpha=.9)
ax.set_xlabel('Month'); ax.set_ylabel('SST anomaly a month earlier (°C)'); ax.set_zlabel('Predicted catch (kt)'); ax.view_init(25, -125)
ax.tick_params(labelsize=7); ax.yaxis.labelpad = 9; ax.set_yticks([-.2, .2, .6, 1.0]); ax.set_box_aspect(None, zoom=.88)
save(f, 'Fig8_3d_surface')
print(sorted(os.listdir(FG)))
