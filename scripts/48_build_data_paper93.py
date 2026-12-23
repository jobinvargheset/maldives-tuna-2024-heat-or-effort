"""Paper 93: build analysis data sets (design v1.0, frozen 18 Dec 2026).
Inputs: Yearbook tables 9.4, 9.8, 9.9, 9.10 (all editions on disk); OISST v2.1 monthly subset; CRW Maldives virtual station;
ONI (CPC); DMI (PSL); IOTC-2026-WPTT28(DP)-09 appendix (quarterly skipjack index).
Outputs: data/processed/paper93_*.csv and results/paper93/build_checks.json."""
import os, re, json
import numpy as np, pandas as pd
from scipy.io import netcdf_file

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..')
Y = os.path.join(R, 'data', 'raw', 'statistical_yearbook'); X = os.path.join(R, 'data', 'raw', 'paper93')
OUT = os.path.join(R, 'data', 'processed'); RES = os.path.join(R, 'results', 'paper93'); os.makedirs(RES, exist_ok=True)
M = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
chk = {}

# ---------- 9.4 monthly catch, every edition, check agreement ----------
rows = []
for ed in range(2019, 2027):
    d = pd.read_excel(os.path.join(Y, str(ed), '9.4.xlsx'), header=None)
    yi = next(i for i in range(len(d)) if sum(isinstance(x, (int, float)) and 1990 < x < 2030 for x in d.iloc[i]) >= 5)
    seen, cols = set(), []
    for c in d.columns:
        v = d.iloc[yi, c]
        if isinstance(v, (int, float)) and 1990 < v < 2030:
            if int(v) in seen: break
            seen.add(int(v)); cols.append((c, int(v)))
    for i in range(yi + 1, len(d)):
        lab = str(d.iloc[i, 0]).strip()
        if lab in M:
            for c, yv in cols: rows.append(dict(edition=ed, year=yv, month=M.index(lab) + 1, t=float(d.iloc[i, c])))
C = pd.DataFrame(rows)
p = C.pivot_table(index=['year', 'month'], columns='edition', values='t')
rel = (p.max(axis=1) - p.min(axis=1)) / p.mean(axis=1)
chk['catch_editions_max_rel_diff'] = float(rel.max()); chk['catch_year_months'] = int(len(p))
cat = C.sort_values('edition').groupby(['year', 'month']).t.last().reset_index()
cat = cat[(cat.year >= 2011) & (cat.year <= 2025)]
w = cat.pivot(index='year', columns='month', values='t')
rep = [(int(a), int(b)) for a in w.index for b in w.index if a < b and np.allclose(w.loc[a], w.loc[b], rtol=1e-6)]
chk['catch_repeated_years'] = rep; assert not rep and len(cat) == 180

# ---------- ocean: OISST box mean anomaly (1991-2020 monthly climatology) ----------
nc = netcdf_file(os.path.join(X, 'oisst_mon_025.nc'), 'r', mmap=False)
v = nc.variables['sst']; sst = v.data.astype(float)
for a in ('scale_factor',):
    if hasattr(v, a): sst = sst * getattr(v, a)
if hasattr(v, 'add_offset'): sst = sst + v.add_offset
miss = getattr(v, 'missing_value', None)
if miss is not None: sst[v.data == miss] = np.nan
sst[(sst < -5) | (sst > 40)] = np.nan
tv = nc.variables['time']; units = tv.units.decode() if isinstance(tv.units, bytes) else tv.units
base = pd.Timestamp(re.search(r'since (\S+)', units).group(1))
times = [base + pd.Timedelta(days=float(x)) for x in tv.data] if 'day' in units else [base + pd.Timedelta(hours=float(x)) for x in tv.data]
lat = nc.variables['lat'].data.copy(); lon = nc.variables['lon'].data.copy(); nc.close()
O = pd.DataFrame({'year': [t.year for t in times], 'month': [t.month for t in times]})
O['sst'] = np.nanmean(sst.reshape(len(times), -1), axis=1)
clim = O[(O.year >= 1991) & (O.year <= 2020)].groupby('month').sst.mean()
O['ssta'] = O.sst - O.month.map(clim)
chk['oisst_months'] = int(len(O)); chk['oisst_first_last'] = [f'{O.year.iloc[0]}-{O.month.iloc[0]}', f'{O.year.iloc[-1]}-{O.month.iloc[-1]}']
chk['oisst_grid'] = [float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max()), int(len(lat)), int(len(lon))]
# per-cell anomaly grid for atoll matching
cellclim = {}
G = sst.copy(); mo = np.array(O.month); yr = np.array(O.year)
for m in range(1, 13):
    cellclim[m] = np.nanmean(G[(mo == m) & (yr >= 1991) & (yr <= 2020)], axis=0)
GA = np.stack([G[i] - cellclim[mo[i]] for i in range(len(G))])

# ---------- CRW Maldives virtual station: monthly mean SSTA and max DHW ----------
L = open(os.path.join(X, 'crw_vs_maldives.txt'), encoding='utf-8', errors='replace').read().splitlines()
h = next(i for i, s in enumerate(L) if s.startswith('YYYY'))
cr = pd.read_csv(os.path.join(X, 'crw_vs_maldives.txt'), sep=r'\s+', skiprows=h + 1, header=None,
                 names=['y', 'm', 'd', 'smin', 'smax', 'sst90', 'ssta90', 'hs', 'dhw', 'baa'])
crm = cr.groupby(['y', 'm']).agg(crw_ssta=('ssta90', 'mean'), dhw_max=('dhw', 'max')).reset_index().rename(columns={'y': 'year', 'm': 'month'})

# ---------- ONI and DMI ----------
oni = pd.read_csv(os.path.join(X, 'oni_cpc.txt'), sep=r'\s+')
seas = ['DJF', 'JFM', 'FMA', 'MAM', 'AMJ', 'MJJ', 'JJA', 'JAS', 'ASO', 'SON', 'OND', 'NDJ']
oni['month'] = oni.SEAS.map({s: i + 1 for i, s in enumerate(seas)}); oni = oni.rename(columns={'YR': 'year', 'ANOM': 'oni'})[['year', 'month', 'oni']]
dm = []
for s in open(os.path.join(X, 'dmi.txt')).read().splitlines()[1:]:
    q = s.split()
    if len(q) == 13 and q[0].isdigit():
        for m in range(12): dm.append(dict(year=int(q[0]), month=m + 1, dmi=float(q[m + 1])))
dmi = pd.DataFrame(dm); dmi.loc[dmi.dmi < -90, 'dmi'] = np.nan

# ---------- monthly analysis table ----------
T = cat.merge(O[['year', 'month', 'sst', 'ssta']], on=['year', 'month'], how='left').merge(crm, on=['year', 'month'], how='left') \
       .merge(oni, on=['year', 'month'], how='left').merge(dmi, on=['year', 'month'], how='left')
chk['monthly_missing'] = {c: int(T[c].isna().sum()) for c in T.columns}
T.to_csv(os.path.join(OUT, 'paper93_monthly.csv'), index=False)
ocean = O.merge(crm, on=['year', 'month'], how='left').merge(oni, on=['year', 'month'], how='left').merge(dmi, on=['year', 'month'], how='left')
ocean.to_csv(os.path.join(OUT, 'paper93_ocean_monthly_1991_2025.csv'), index=False)

# ---------- IOTC quarterly index (appendix of WPTT28(DP)-09) ----------
from pypdf import PdfReader
txt = '\n'.join((pg.extract_text() or '') for pg in PdfReader(os.path.join(X, 'IOTC-2026-WPTT28DP-09_Maldives_SKJ_CPUE.pdf')).pages)
q = re.findall(r'^((?:19|20)\d\d) ([1-4]) (-?\d+\.\d+) (\d+\.\d+) (-?\d+\.\d+) (-?\d+\.\d+) (-?\d+\.\d+)', txt, re.M)
I = pd.DataFrame(q, columns=['year', 'quarter', 'mean', 'sd', 'lo', 'median', 'hi']).astype({'year': int, 'quarter': int, 'mean': float, 'sd': float, 'lo': float, 'median': float, 'hi': float})
I = I.drop_duplicates(['year', 'quarter'])
chk['iotc_quarters'] = int(len(I)); chk['iotc_span'] = [int(I.year.min()), int(I.year.max())]
assert len(I) == 124
oq = ocean.assign(quarter=(ocean.month - 1) // 3 + 1).groupby(['year', 'quarter'])[['ssta', 'oni', 'dmi', 'crw_ssta', 'dhw_max']].mean().reset_index()
I = I.merge(oq, on=['year', 'quarter'], how='left'); I.to_csv(os.path.join(OUT, 'paper93_iotc_quarterly.csv'), index=False)

# ---------- 9.9 gear x species, 9.8/9.10 atolls ----------
gear = []
for ed in range(2021, 2027):
    d = pd.read_excel(os.path.join(Y, str(ed), '9.9.xlsx'), header=None); yr_ = int(re.findall(r'(20\d\d)', str(d.iloc[1, 0]))[-1])
    hdr = next(i for i in range(len(d)) if str(d.iloc[i, 1]).strip() == 'Total' and 'Pole' in ' '.join(map(str, d.iloc[i, :8])))
    cpl = next(c for c in range(1, 8) if str(d.iloc[hdr, c]).startswith('Pole')); chl = next(c for c in range(1, 8) if str(d.iloc[hdr, c]).startswith('Hand'))
    for sp in ['Skipjack', 'Yellowfin tuna']:
        r = d[d[0].astype(str).str.strip() == sp].iloc[0]
        gear.append(dict(year=yr_, species=sp, pole_line=float(r[cpl]), hand_line=float(r[chl])))
GR = pd.DataFrame(gear); GR.to_csv(os.path.join(OUT, 'paper93_gear_species.csv'), index=False)
ATS = ['HA', 'HDh', 'Sh', 'N', 'R', 'B', 'Lh', 'K', 'AA', 'ADh', 'V', 'M', 'F', 'Dh', 'Th', 'L', 'GA', 'GDh', 'Gn', 'S', "Male'"]
A = []
for ed in [2019, 2021, 2022, 2023, 2024, 2025, 2026]:
    d = pd.read_excel(os.path.join(Y, str(ed), '9.10.xlsx'), header=None); yr_ = int(re.findall(r'(20\d\d)', str(d.iloc[1, 0]))[-1])
    hi = next(i for i in range(len(d)) if str(d.iloc[i, 0]).strip() == 'Locality')
    hdrs = [str(x) for x in d.iloc[hi]]
    c_catch = next(c for c, s in enumerate(hdrs) if 'Catch' in s and 'unit' not in s.lower())
    c_trip = next(c for c, s in enumerate(hdrs) if 'Trip' in s)
    for i in range(hi + 1, len(d)):
        a = str(d.iloc[i, 0]).strip()
        if a in ATS:
            A.append(dict(year=yr_, atoll=a, catch_t=float(d.iloc[i, c_catch]), trips=float(d.iloc[i, c_trip])))
A = pd.DataFrame(A).drop_duplicates(['year', 'atoll'])
# atoll centres (approximate, decimal degrees), nearest OISST cell anomaly by year
cen = {'HA': (6.95, 72.95), 'HDh': (6.60, 73.05), 'Sh': (6.20, 73.20), 'N': (5.85, 73.35), 'R': (5.60, 72.95), 'B': (5.10, 73.05),
       'Lh': (5.30, 73.50), 'K': (4.35, 73.50), "Male'": (4.17, 73.51), 'AA': (4.10, 72.85), 'ADh': (3.60, 72.85), 'V': (3.50, 73.50),
       'M': (2.95, 73.55), 'F': (3.20, 72.95), 'Dh': (2.85, 72.90), 'Th': (2.30, 73.05), 'L': (1.85, 73.40), 'GA': (0.75, 73.35),
       'GDh': (0.40, 73.25), 'Gn': (-0.30, 73.43), 'S': (-0.62, 73.15)}
for a, (la, lo) in cen.items():
    i = int(np.argmin(abs(lat - la))); j = int(np.argmin(abs(lon - lo)))
    for yv in sorted(A.year.unique()):
        A.loc[(A.atoll == a) & (A.year == yv), 'ssta_cell'] = float(np.nanmean(GA[yr == yv, i, j]))
A['cpt'] = A.catch_t / A.trips
A.to_csv(os.path.join(OUT, 'paper93_atoll_year.csv'), index=False)
chk['atoll_rows'] = int(len(A)); chk['atoll_years'] = sorted(int(x) for x in A.year.unique())
nat = A[A.atoll != "Male'"].groupby('year').catch_t.sum() + A[A.atoll == "Male'"].set_index('year').catch_t
chk['atoll_plus_male_catch_by_year'] = {int(k): round(float(v), 1) for k, v in nat.items()}
json.dump(chk, open(os.path.join(RES, 'build_checks.json'), 'w'), indent=1)
print(json.dumps(chk, indent=1)[:2500])
print(T.tail(14).round(2).to_string())
print(I.tail(6).round(3).to_string()); print(GR.to_string())
