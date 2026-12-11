import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER = os.path.join(BASE_DIR, 'master_dataset_2024_final.csv')
NPZ_DIR = os.path.join(BASE_DIR, '..', 'BILSTM-MAH_SHAP分析结果')
OUT_DIR = BASE_DIR

WELL_IDS = ['525', '526', '527', '537']
HORIZONS = ['T30', 'T60', 'T90']

TEMPORAL_COLS = [
    'month_sin', 'month_cos', 'PRCP', 'TMAX', 'TMIN', 'TAVG', 'prcp_7d_cum',
    'Potential_Water_Deficit', 'Deficit_diff', 'NDVI', 'NDVI_16d_trend',
    'PDSI', 'PDSI_diff',
    'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg', 'SoilMoi40_100cm_tavg',
    'SoilMoi00_10cm_diff', 'SoilMoi40_100cm_diff', 'Evapotranspiration_mm_day',
]

# 按特征名称定义分组（与 26 列特征严格对应）
FEATURE_GROUPS = {
    'Water level (recent + lagged)': lambda well: [
        well, 'diff', 'trend',
        f'{well}_lag_1d', f'{well}_lag_7d', f'{well}_lag_30d', f'{well}_roll_mean_7d',
    ],
    'Seasonality': ['month_sin', 'month_cos'],
    'Precipitation': ['PRCP', 'prcp_7d_cum'],
    'Temperature': ['TMAX', 'TMIN', 'TAVG'],
    'Water deficit': ['Potential_Water_Deficit', 'Deficit_diff'],
    'NDVI': ['NDVI', 'NDVI_16d_trend'],
    'PDSI (drought)': ['PDSI', 'PDSI_diff'],
    'Soil moisture': [
        'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg', 'SoilMoi40_100cm_tavg',
        'SoilMoi00_10cm_diff', 'SoilMoi40_100cm_diff',
    ],
    'Evapotranspiration': ['Evapotranspiration_mm_day'],
}


def get_feature_cols(npz_data, well):
    """优先从 SHAP .npz 读取 feature_cols；若不存在则按标准 26 列顺序生成。"""
    if 'feature_cols' in npz_data:
        cols = [str(c) for c in npz_data['feature_cols'].tolist()]
        if len(cols) == 26:
            return cols
    lag_cols = [f'{well}_lag_1d', f'{well}_lag_7d', f'{well}_lag_30d', f'{well}_roll_mean_7d']
    return [well, 'diff', 'trend'] + lag_cols + TEMPORAL_COLS


def build_group_indices(feature_cols, well):
    """根据实际 feature_cols 动态映射每个特征组对应的列索引。"""
    col_to_idx = {col: idx for idx, col in enumerate(feature_cols)}
    group_to_indices = {}
    used_indices = []

    for group_name, cols_spec in FEATURE_GROUPS.items():
        target_cols = cols_spec(well) if callable(cols_spec) else cols_spec
        missing = [c for c in target_cols if c not in col_to_idx]
        if missing:
            raise KeyError(f"[{well}] Group '{group_name}' missing features in feature_cols: {missing}")
        idxs = [col_to_idx[c] for c in target_cols]
        group_to_indices[group_name] = idxs
        used_indices.extend(idxs)

    if len(used_indices) != len(feature_cols) or set(used_indices) != set(range(len(feature_cols))):
        raise ValueError(
            f"[{well}] Group indices do not form a partition of 0..{len(feature_cols)-1}: "
            f"used_count={len(used_indices)}, unique_count={len(set(used_indices))}"
        )
    return group_to_indices


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    m = pd.read_csv(MASTER, encoding='utf-8-sig', parse_dates=['Date'])
    month = m['Date'].dt.month

    exog_df = pd.DataFrame({
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12),
        'PRCP': m['PRCP'],
        'TMAX': m['TMAX'],
        'TMIN': m['TMIN'],
        'TAVG': m['TAVG'],
        'prcp_7d_cum': m['PRCP'].rolling(7, min_periods=1).sum().fillna(0),
        'Potential_Water_Deficit': m['Potential_Water_Deficit'],
        'Deficit_diff': m['Deficit_diff'],
        'NDVI': m['NDVI'],
        'NDVI_16d_trend': m['NDVI_16d_trend'],
        'PDSI': m['PDSI'],
        'PDSI_diff': m['PDSI_diff'],
        'SoilMoi00_10cm_tavg': m['SoilMoi00_10cm_tavg'],
        'SoilMoi10_40cm_tavg': m['SoilMoi10_40cm_tavg'],
        'SoilMoi40_100cm_tavg': m['SoilMoi40_100cm_tavg'],
        'SoilMoi00_10cm_diff': m['SoilMoi00_10cm_diff'],
        'SoilMoi40_100cm_diff': m['SoilMoi40_100cm_diff'],
        'Evapotranspiration_mm_day': m['Evapotranspiration_mm_day'],
    })

    X_exog = exog_df.to_numpy(dtype=float)
    exog_names = list(exog_df.columns)
    vifs = []
    for i in range(X_exog.shape[1]):
        y = X_exog[:, i]
        others = np.delete(X_exog, i, axis=1)
        r2 = LinearRegression().fit(others, y).score(others, y)
        vifs.append(1.0 / (1.0 - r2) if r2 < 1.0 - 1e-10 else np.inf)

    vif_df = pd.DataFrame({'Feature': exog_names, 'VIF': vifs}).sort_values('VIF', ascending=False)
    vif_df['VIF'] = vif_df['VIF'].round(2)
    vif_path = os.path.join(OUT_DIR, 'Table_S4_VIF.csv')
    vif_df.to_csv(vif_path, index=False, encoding='utf-8-sig')
    print(f'saved: {vif_path}')
    print(vif_df.to_string(index=False))

    group_names = list(FEATURE_GROUPS.keys())
    gshap = {g: {} for g in group_names}

    for h in HORIZONS:
        for g in group_names:
            vals = []
            for wid in WELL_IDS:
                well = f'Ma-sdw_{wid}'
                npz_path = os.path.join(NPZ_DIR, f'SHAP_Values_{h}_{well}.npz')
                with np.load(npz_path, allow_pickle=True) as data:
                    fcols = get_feature_cols(data, well)
                    g_map = build_group_indices(fcols, well)
                    sv_feat = data['sv_feat']
                    g_shap = sv_feat[:, g_map[g]].sum(axis=1)
                    vals.append(np.abs(g_shap).mean())
            gshap[g][h] = float(np.mean(vals))

    gshap_df = pd.DataFrame(gshap).T[HORIZONS]
    gshap_df = gshap_df.sort_values('T90', ascending=False).round(4)
    gshap_path = os.path.join(OUT_DIR, 'Table_S5_GroupedSHAP.csv')
    gshap_df.to_csv(gshap_path, encoding='utf-8-sig')
    print(f'\nsaved: {gshap_path}')
    print(gshap_df.to_string())


if __name__ == '__main__':
    main()
