import os, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(HERE, '多次重复_结果_leakage_free', 'Predictions')
OUTPUT_DIR = os.path.join(HERE, '多次重复_结果_leakage_free')
os.makedirs(OUTPUT_DIR, exist_ok=True)

HORIZONS = [30, 60, 90]
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
well_columns = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']
MAIN_MODEL = 'BiLSTM-MHA'
BASELINES = ['BiLSTM', 'LSTM', 'RF', 'XGBoost', 'Transformer',
             'CNN-LSTM-Attention', 'Attention-LSTM', 'TCN', 'TFT']


def dm_test(err_a, err_b, h):
    d = err_a ** 2 - err_b ** 2
    T = len(d)
    dbar = d.mean()
    gamma0 = np.sum((d - dbar) ** 2) / T
    var = gamma0
    L = h - 1
    for j in range(1, L + 1):
        w = 1 - j / (L + 1)
        gamma_j = np.sum((d[j:] - dbar) * (d[:-j] - dbar)) / T
        var += 2 * w * gamma_j
    se = np.sqrt(var / T)
    if se < 1e-12:
        return 0.0, 1.0
    DM = dbar / se
    p = 2 * (1 - stats.norm.cdf(abs(DM)))
    return DM, p


def wilcoxon_test(err_a, err_b):
    res = stats.wilcoxon(np.abs(err_a), np.abs(err_b))
    if hasattr(res, 'statistic'):
        return res.statistic, res.pvalue
    return res[0], res[1]


def load_preds(model, well, seed):
    path = os.path.join(PRED_DIR, model, f'{well}_seed{seed}.csv')
    return pd.read_csv(path)


def compare_horizon(main_df, base_df, h):
    m = main_df.merge(base_df, on='Forecast_Base_Date', suffixes=('_main', '_base'))
    actual = m[f'Actual_T{h}_main'].values
    err_main = actual - m[f'Predicted_T{h}_main'].values
    err_base = actual - m[f'Predicted_T{h}_base'].values
    return err_main, err_base


def verdict(dm_p, wx_p, main_better):
    if not main_better:
        return 'worse'
    if dm_p < 0.01 and wx_p < 0.01:
        return '***'
    if dm_p < 0.05 and wx_p < 0.05:
        return '**'
    if dm_p < 0.05 or wx_p < 0.05:
        return '*'
    return 'ns'


def main():
    print(f"Main model: {MAIN_MODEL} | baselines: {len(BASELINES)} | wells: {len(well_columns)} | horizons: {HORIZONS}")
    main_cache = {}
    for well in well_columns:
        for seed in SEEDS:
            main_cache[(well, seed)] = load_preds(MAIN_MODEL, well, seed)
    print("Main model predictions cached")

    rows = []
    for baseline in BASELINES:
        for well in well_columns:
            for h in HORIZONS:
                for seed in SEEDS:
                    try:
                        main_df = main_cache[(well, seed)]
                        base_df = load_preds(baseline, well, seed)
                        err_main, err_base = compare_horizon(main_df, base_df, h)
                        dm, dm_p = dm_test(err_main, err_base, h)
                        w, w_p = wilcoxon_test(err_main, err_base)
                        rmse_main = np.sqrt(np.mean(err_main ** 2))
                        rmse_base = np.sqrt(np.mean(err_base ** 2))
                        rows.append({
                            'Baseline': baseline, 'Well': well, 'Horizon': h, 'Seed': seed,
                            'DM': dm, 'DM_p': dm_p,
                            'Wilcoxon_W': w, 'Wilcoxon_p': w_p,
                            'RMSE_main': rmse_main, 'RMSE_base': rmse_base,
                        })
                    except FileNotFoundError:
                        print(f"[WARN] missing: {baseline}/{well}_seed{seed}.csv (skipped)")
                    except Exception as e:
                        print(f"[WARN] {baseline} {well} T+{h} seed{seed}: {e}")

    long_df = pd.DataFrame(rows)
    long_df.to_csv(os.path.join(OUTPUT_DIR, 'DM_Wilcoxon_by_seed.csv'), index=False, encoding='utf-8-sig')

    g = long_df.groupby(['Baseline', 'Well', 'Horizon'])
    summ = pd.DataFrame({
        'DM_median': g['DM'].median(),
        'DM_p_median': g['DM_p'].median(),
        'DM_p_seed42': g.apply(lambda x: x.loc[x['Seed'] == 42, 'DM_p'].iloc[0]),
        'DM_n_sig': g.apply(lambda x: (x['DM_p'] < 0.05).sum()),
        'Wilcoxon_p_median': g['Wilcoxon_p'].median(),
        'Wilcoxon_p_seed42': g.apply(lambda x: x.loc[x['Seed'] == 42, 'Wilcoxon_p'].iloc[0]),
        'Wilcoxon_n_sig': g.apply(lambda x: (x['Wilcoxon_p'] < 0.05).sum()),
        'RMSE_main_mean': g['RMSE_main'].mean(),
        'RMSE_base_mean': g['RMSE_base'].mean(),
    }).reset_index()

    summ['main_better'] = summ['RMSE_main_mean'] < summ['RMSE_base_mean']
    summ['Conclusion'] = summ.apply(
        lambda r: verdict(r['DM_p_median'], r['Wilcoxon_p_median'], r['main_better']), axis=1)
    summ = summ.drop(columns=['main_better'])
    summ.to_csv(os.path.join(OUTPUT_DIR, 'DM_Wilcoxon_summary.csv'), index=False, encoding='utf-8-sig')

    print("\n" + "=" * 78)
    print("Significance summary (each cell = 4 wells x 3 horizons = 12 comparisons; 'significant' = both DM & Wilcoxon p<0.05 and main model better)")
    print("=" * 78)
    for baseline in BASELINES:
        sub = summ[summ['Baseline'] == baseline]
        n_cells = len(sub)
        n_sig_both = (sub['Conclusion'].isin(['***', '**'])).sum()
        n_sig_any = (sub['Conclusion'].isin(['***', '**', '*'])).sum()
        n_worse = (sub['Conclusion'] == 'worse').sum()
        print(f"  {baseline:20s}  significant({n_sig_both}/{n_cells})  any-significant({n_sig_any}/{n_cells})  worse({n_worse})")

    print("\nOutput:")
    print(f"  long table: {os.path.join(OUTPUT_DIR, 'DM_Wilcoxon_by_seed.csv')}")
    print(f"  summary:    {os.path.join(OUTPUT_DIR, 'DM_Wilcoxon_summary.csv')}")


if __name__ == '__main__':
    main()
