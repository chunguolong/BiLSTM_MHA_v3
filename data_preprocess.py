import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, 'raw_data.csv')
OUTPUT_WATER_FILE = os.path.join(BASE_DIR, 'final_water_levels_imputed.csv')
OUTPUT_MASTER_FILE = os.path.join(BASE_DIR, 'master_dataset_2024_final.csv')
OUTPUT_RECON_CSV = os.path.join(BASE_DIR, 'reconstruction_accuracy.csv')

START_DATE = '2005-02-01'
END_DATE = '2024-12-31'
TRAIN_END = '2017-10-30'
VAL_END = '2021-01-06'
FULL_DATE_RANGE = pd.date_range(start=START_DATE, end=END_DATE, freq='D')
SHORT_GAP_MAX = 7

WELL_COLUMNS = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']
DAILY_COLUMNS = ['PRCP', 'TAVG', 'TMAX', 'TMIN', 'Potential_Water_Deficit']
SPARSE_SPLINE = {'NDVI': 2}
SPARSE_TIME = ['PDSI', 'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg',
               'SoilMoi40_100cm_tavg', 'Evapotranspiration_mm_day']

FINAL_COLS = (['Date'] + WELL_COLUMNS +
              ['PRCP', 'TAVG', 'TMAX', 'TMIN', 'Potential_Water_Deficit',
               'NDVI', 'PDSI', 'NDVI_16d_trend', 'PDSI_diff', 'Deficit_diff',
               'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg', 'SoilMoi40_100cm_tavg',
               'Evapotranspiration_mm_day',
               'SoilMoi00_10cm_diff', 'SoilMoi40_100cm_diff'])

RUN_RECONSTRUCTION_EVAL = True
SHORT_GAPS = [1, 3, 5, 7]
LONG_GAPS = [15, 30, 60, 90, 120, 180]
N_TRIALS_SHORT = 80
N_TRIALS_LONG = 25
SEED = 42


def gap_stats(series):
    isna = series.isna()
    n_missing = int(isna.sum())
    rate = n_missing / len(series)
    s = isna.to_numpy()
    gaps, i, n = [], 0, len(s)
    while i < n:
        if s[i]:
            j = i
            while j < n and s[j]:
                j += 1
            gaps.append(j - i)
            i = j
        else:
            i += 1
    max_gap = max(gaps) if gaps else 0
    return n_missing, rate, max_gap, gaps


def spline_fill_short_gaps_segmentwise(water_df, train_mask, val_mask, test_mask,
                                       max_gap=SHORT_GAP_MAX):
    segments = {}
    for name, mask in [('train', train_mask), ('val', val_mask), ('test', test_mask)]:
        seg = water_df[mask].copy()
        for col in seg.columns:
            s = seg[col].to_numpy(dtype=float).copy()
            isna = np.isnan(s)
            n = len(s)
            i = 0
            while i < n:
                if not isna[i]:
                    i += 1
                    continue
                j = i
                while j < n and isna[j]:
                    j += 1
                run_len = j - i
                if run_len <= max_gap and i > 0 and j < n:
                    left_idx, k = [], i - 1
                    while k >= 0 and len(left_idx) < 4:
                        if not np.isnan(s[k]):
                            left_idx.append(k)
                        k -= 1
                    right_idx, k = [], j
                    while k < n and len(right_idx) < 4:
                        if not np.isnan(s[k]):
                            right_idx.append(k)
                        k += 1
                    xs = left_idx[::-1] + right_idx
                    if len(xs) >= 2:
                        try:
                            cs = CubicSpline(np.asarray(xs, dtype=float), s[np.asarray(xs)])
                            s[i:j] = cs(np.arange(i, j, dtype=float))
                        except Exception:
                            pass
                i = j
            seg[col] = s
        segments[name] = seg
    return segments


def resample_sparse(raw, col, method, order=None, invalid_mask=None):
    s = raw[col].astype(float)
    if invalid_mask is not None:
        s = s.mask(invalid_mask(s))
    obs = s.dropna()
    if obs.empty:
        return pd.Series(np.nan, index=FULL_DATE_RANGE, name=col)
    rng = pd.date_range(start=obs.index.min(), end=END_DATE, freq='D')
    r = obs.reindex(rng)
    if method == 'spline':
        r = r.interpolate(method='spline', order=order)
    elif method == 'time':
        r = r.interpolate(method='time')
    else:
        raise ValueError(method)
    r = r.ffill()
    return r.reindex(FULL_DATE_RANGE)


def find_complete_periods(df, min_len=1):
    complete = ~df.isna().any(axis=1)
    periods = []
    i, n = 0, len(df)
    while i < n:
        if complete.iloc[i]:
            j = i
            while j < n and complete.iloc[j]:
                j += 1
            if (j - i) >= min_len:
                periods.append((i, j))
            i = j
        else:
            i += 1
    return periods


def reconstruct_gap_spline(s, i, L):
    li, k = [], i - 1
    while k >= 0 and len(li) < 4:
        if not np.isnan(s[k]):
            li.append(k)
        k -= 1
    ri, k = [], i + L
    while k < len(s) and len(ri) < 4:
        if not np.isnan(s[k]):
            ri.append(k)
        k += 1
    xs = li[::-1] + ri
    if len(xs) >= 2:
        cs = CubicSpline(np.asarray(xs, float), s[np.asarray(xs)])
        return cs(np.arange(i, i + L, dtype=float))
    return None


def recon_metrics(true, pred):
    true = np.asarray(true, float)
    pred = np.asarray(pred, float)
    rmse = float(np.sqrt(mean_squared_error(true, pred)))
    mae = float(mean_absolute_error(true, pred))
    r2 = float(r2_score(true, pred))
    return rmse, mae, r2


def sample_starts(periods, L, n_trials, rng):
    starts = []
    candidates = [(s, e - L) for s, e in periods if (e - s) >= L]
    if not candidates:
        return []
    total = sum(max(0, e - s + 1) for s, e in candidates)
    for _ in range(n_trials * 3):
        if len(starts) >= n_trials:
            break
        r = rng.integers(0, total)
        for s, e in candidates:
            span = e - s + 1
            if r < span:
                starts.append(s + r)
                break
            r -= span
    return starts[:n_trials]


print(f">>> Leakage-free preprocessing from single raw input ({START_DATE} to {END_DATE})")
print("=" * 66)

raw = pd.read_csv(INPUT_FILE, parse_dates=['Date'], encoding='utf-8-sig')
raw = raw.drop_duplicates(subset=['Date']).set_index('Date').sort_index()
for c in WELL_COLUMNS + DAILY_COLUMNS + list(SPARSE_SPLINE) + SPARSE_TIME:
    if c not in raw.columns:
        raise KeyError(f"missing required column in {INPUT_FILE}: {c}")

water_df = raw[WELL_COLUMNS].reindex(FULL_DATE_RANGE)
daily_df = raw[DAILY_COLUMNS].reindex(FULL_DATE_RANGE).ffill()

print(f"\n[Split boundaries] train <= {TRAIN_END} | val <= {VAL_END} | test > {VAL_END}")
train_mask = water_df.index <= TRAIN_END
val_mask = (water_df.index > TRAIN_END) & (water_df.index <= VAL_END)
test_mask = water_df.index > VAL_END
print(f"Days per segment: train={int(train_mask.sum())}  val={int(val_mask.sum())}  test={int(test_mask.sum())}")

print("\n[Missing stats before imputation]")
for col in WELL_COLUMNS:
    n_missing, rate, max_gap, gaps = gap_stats(water_df[col])
    n_short = sum(1 for g in gaps if g <= SHORT_GAP_MAX)
    n_long = sum(1 for g in gaps if g > SHORT_GAP_MAX)
    print(f"  {col:14s} missing {n_missing:5d} days ({rate*100:5.2f}%)  "
          f"max gap {max_gap:4d} days | short gaps (<={SHORT_GAP_MAX}d) {n_short}, "
          f"long gaps (>{SHORT_GAP_MAX}d) {n_long}")

segments = spline_fill_short_gaps_segmentwise(water_df, train_mask, val_mask, test_mask)
water_short = pd.concat([segments['train'], segments['val'], segments['test']]).sort_index()
rem_after_short = {c: int(water_short[c].isna().sum()) for c in water_short.columns}
print(f"\n[After segment-wise spline for short gaps] remaining missing: {rem_after_short}")

imputer = IterativeImputer(estimator=BayesianRidge(), max_iter=20, random_state=42)
imputer.fit(segments['train'].values)

filled_segments = {}
for name in ['train', 'val', 'test']:
    filled_segments[name] = pd.DataFrame(
        imputer.transform(segments[name].values),
        index=segments[name].index, columns=water_df.columns)

water_imputed = pd.concat([filled_segments['train'],
                           filled_segments['val'],
                           filled_segments['test']]).sort_index()
water_imputed = water_imputed.round(3)
water_imputed.index.name = 'Date'
print(f"[After long-gap BayesianRidge] remaining missing: {dict(water_imputed.isna().sum())}")

water_imputed.to_csv(OUTPUT_WATER_FILE)
print(f"Imputed water levels saved: {OUTPUT_WATER_FILE}")

sparse_parts = {}
for col, order in SPARSE_SPLINE.items():
    invalid_mask = (lambda v: v < 0.1) if col == 'NDVI' else None
    sparse_parts[col] = resample_sparse(raw, col, 'spline', order, invalid_mask=invalid_mask)
for col in SPARSE_TIME:
    sparse_parts[col] = resample_sparse(raw, col, 'time')
sparse_df = pd.DataFrame(sparse_parts, index=FULL_DATE_RANGE)
print(f"Resampled sparse exogenous to daily: {list(sparse_df.columns)}")

master = pd.concat([water_imputed, daily_df, sparse_df], axis=1)
master['NDVI_16d_trend'] = master['NDVI'].diff(periods=16).fillna(0)
master['PDSI_diff'] = master['PDSI'].diff().fillna(0)
master['Deficit_diff'] = master['Potential_Water_Deficit'].diff().fillna(0)
master['SoilMoi00_10cm_diff'] = master['SoilMoi00_10cm_tavg'].diff().fillna(0)
master['SoilMoi40_100cm_diff'] = master['SoilMoi40_100cm_tavg'].diff().fillna(0)

master = master[FINAL_COLS[1:]]
master.index.name = 'Date'
master = master.round(4).reset_index()
master.to_csv(OUTPUT_MASTER_FILE, index=False, encoding='utf-8-sig')

print("\n" + "=" * 66)
print(f"[OK] Master dataset saved: {OUTPUT_MASTER_FILE}")
print(f"  rows={len(master)}  columns={len(master.columns)}  missing={int(master.isna().sum().sum())}")
print("  columns:", list(master.columns))

if not RUN_RECONSTRUCTION_EVAL:
    print("\n[SKIP] reconstruction accuracy evaluation disabled.")
else:
    print("\n" + "=" * 70)
    print(">>> Hold-out reconstruction accuracy evaluation")
    print("=" * 70)

    wells = WELL_COLUMNS
    sigma = {w: float(water_df[w].std(ddof=0)) for w in wells}
    print('Per-well sigma (m):', {w: round(sigma[w], 3) for w in wells})

    complete_periods = find_complete_periods(water_df)
    print(f'Complete periods (all wells observed): {len(complete_periods)}')

    test_offset = int(np.argmax(np.asarray(test_mask)))
    test_complete = find_complete_periods(water_df[test_mask])
    test_complete_periods = [(s + test_offset, e + test_offset) for s, e in test_complete]
    print(f'Complete periods within test segment: {len(test_complete_periods)}')

    rng = np.random.default_rng(SEED)
    rows = []

    print('\n[Short gaps / cubic spline]')
    for w in wells:
        s = water_df[w].to_numpy(dtype=float).copy()
        for L in SHORT_GAPS:
            starts = sample_starts(complete_periods, L, N_TRIALS_SHORT, rng)
            trues, preds = [], []
            for i in starts:
                true_vals = s[i:i + L]
                pred_vals = reconstruct_gap_spline(s, i, L)
                if pred_vals is None:
                    continue
                trues.extend(true_vals)
                preds.extend(pred_vals)
            if len(trues) >= 10:
                rmse, mae, r2 = recon_metrics(trues, preds)
                rows.append(dict(well=w, method='spline', gap=L, n=len(trues),
                                 rmse=rmse, mae=mae, r2=r2, rmse_over_sigma=rmse / sigma[w]))
                print(f'  {w}  L={L:3d}d  n={len(trues):4d}  RMSE={rmse:.3f}m  '
                      f'MAE={mae:.3f}m  R2={r2:.3f}  RMSE/sigma={rmse/sigma[w]:.3f}')

    print('\n[Long gaps / BayesianRidge (train-only fit, out-of-sample)]')
    for w in wells:
        col_idx = wells.index(w)
        for L in LONG_GAPS:
            starts = sample_starts(test_complete_periods, L, N_TRIALS_LONG, rng)
            trues, preds = [], []
            for i in starts:
                true_vals = water_df[w].to_numpy(dtype=float)[i:i + L]
                X = water_short.to_numpy(dtype=float).copy()
                X[i:i + L, col_idx] = np.nan
                X_filled = imputer.transform(X)
                pred_vals = X_filled[i:i + L, col_idx]
                trues.extend(true_vals)
                preds.extend(pred_vals)
            if len(trues) >= 10:
                rmse, mae, r2 = recon_metrics(trues, preds)
                rows.append(dict(well=w, method='BayesianRidge', gap=L, n=len(trues),
                                 rmse=rmse, mae=mae, r2=r2, rmse_over_sigma=rmse / sigma[w]))
                print(f'  {w}  L={L:3d}d  n={len(trues):4d}  RMSE={rmse:.3f}m  '
                      f'MAE={mae:.3f}m  R2={r2:.3f}  RMSE/sigma={rmse/sigma[w]:.3f}')

    res = pd.DataFrame(rows)
    res.to_csv(OUTPUT_RECON_CSV, index=False)
    print('\n' + '=' * 70)
    print(f'[OK] Reconstruction accuracy saved: {OUTPUT_RECON_CSV}')

print("\n" + "=" * 66)
print("[DONE]")
