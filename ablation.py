import os, ast, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'master_dataset_2024_final.csv')
HYPERPARAM_FILE = os.path.join(BASE_DIR, 'hyperparams_all_models.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'ablation_results_leakage_free')
os.makedirs(OUTPUT_DIR, exist_ok=True)

HORIZONS = [30, 60, 90]
SEQ_LENGTH = 30
RANDOM_SEED = 42
TRAIN_RATIO = 0.64
VAL_RATIO = 0.16
well_columns = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'>>> Device: {DEVICE}')


def load_hyperparams(path, model_name='BiLSTM-MHA'):
    df = pd.read_csv(path, encoding='utf-8-sig')
    df = df[df['Model'] == model_name]
    hp = {}
    for _, row in df.iterrows():
        hp[row['Well']] = ast.literal_eval(row['Params'])
    return hp


HYPERPARAMS = load_hyperparams(HYPERPARAM_FILE)


class AblationModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, n_horizons, dropout,
                 backbone='mha', attn_mode='dual'):
        super().__init__()
        H, H2 = hidden_dim, hidden_dim * 2
        self.backbone = backbone
        self.attn_mode = attn_mode
        self.n_horizons = n_horizons

        self.input_proj = nn.Linear(input_dim, H)
        self.lstm = nn.LSTM(H, H, num_layers, bidirectional=True, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)

        if backbone == 'mha':
            if attn_mode in ('time_only', 'dual', 'dual_fixed'):
                self.time_mha = nn.MultiheadAttention(embed_dim=H2, num_heads=num_heads,
                                                      batch_first=True, dropout=dropout)
            if attn_mode in ('feature_only', 'dual', 'dual_fixed'):
                self.feat_in = nn.Linear(SEQ_LENGTH, H)
                self.feat_mha = nn.MultiheadAttention(embed_dim=H, num_heads=num_heads,
                                                      batch_first=True, dropout=dropout)
                self.feat_out = nn.Linear(H, SEQ_LENGTH)
            if attn_mode == 'dual':
                self.fusion_gate = nn.Sequential(
                    nn.Linear(H2 * 2, H2), nn.ReLU(), nn.Linear(H2, 1), nn.Sigmoid())
            self.norm = nn.LayerNorm(H2)
            self.dropout = nn.Dropout(dropout)

        self.heads = nn.ModuleList([nn.Linear(H2, 1) for _ in range(n_horizons)])

    def forward(self, x):
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)

        if self.backbone == 'bilstm':
            encoded = lstm_out
        else:
            time_attn = None
            feat_attn = None
            if self.attn_mode in ('time_only', 'dual', 'dual_fixed'):
                time_attn, _ = self.time_mha(lstm_out, lstm_out, lstm_out)
            if self.attn_mode in ('feature_only', 'dual', 'dual_fixed'):
                feat_seq = lstm_out.transpose(1, 2)
                feat_seq = self.feat_in(feat_seq)
                feat_attn_c, _ = self.feat_mha(feat_seq, feat_seq, feat_seq)
                feat_attn = self.feat_out(feat_attn_c).transpose(1, 2)

            if self.attn_mode == 'time_only':
                fused = time_attn
            elif self.attn_mode == 'feature_only':
                fused = feat_attn
            elif self.attn_mode == 'dual_fixed':
                fused = 0.5 * time_attn + 0.5 * feat_attn
            else:
                gate_input = torch.cat([time_attn.mean(dim=1), feat_attn.mean(dim=1)], dim=-1)
                gamma = self.fusion_gate(gate_input)
                fused = gamma.unsqueeze(-1) * time_attn + (1 - gamma.unsqueeze(-1)) * feat_attn

            encoded = self.norm(lstm_out + self.dropout(fused))

        shared_feat = encoded[:, -1, :]
        outs = [head(shared_feat) for head in self.heads]
        return torch.cat(outs, dim=1)


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual).flatten().astype(float)
    predicted = np.asarray(predicted).flatten().astype(float)
    eps = 1e-8
    r2 = r2_score(actual, predicted)
    nse = 1 - (np.sum((actual - predicted) ** 2) / (np.sum((actual - np.mean(actual)) ** 2) + eps))
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    pbias = 100 * (np.sum(actual - predicted) / (np.sum(actual) + eps))
    r = np.corrcoef(actual, predicted)[0, 1] if np.std(actual) > 0 else 0
    alpha = np.std(predicted) / (np.std(actual) + eps)
    beta = np.mean(predicted) / (np.mean(actual) + eps)
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return {'r2': r2, 'nse': nse, 'rmse': rmse, 'pbias': pbias, 'kge': kge}


def create_multistep_sequences(data_x, data_y, seq_len, horizons):
    X, y = [], []
    max_h = max(horizons)
    for i in range(seq_len, len(data_x) - max_h + 1):
        X.append(data_x[i - seq_len:i])
        y.append([data_y[i + h - 1][0] for h in horizons])
    return np.array(X), np.array(y)


def train_final(model, X_train, y_train, X_val, y_val, params, device, seed=RANDOM_SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    optimizer = optim.Adam(model.parameters(), lr=params['learning_rate'],
                           weight_decay=params['weight_decay'])
    criterion = nn.SmoothL1Loss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
    train_loader = DataLoader(TensorDataset(X_train, y_train),
                              batch_size=params['batch_size'], shuffle=True)
    best_kge, best_loss, best_state, counter = -999.0, float('inf'), None, 0
    patience = 35
    epochs = params.get('epochs', 150)

    for epoch in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            vp = model(X_val)
            vl = criterion(vp, y_val).item()
            vk = calculate_metrics(y_val.cpu().numpy(), vp.cpu().numpy())['kge']
        scheduler.step(vl)
        if vk > best_kge - 0.002:
            if vk > best_kge:
                best_kge, best_loss = vk, vl
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 3 if vl > best_loss * 1.5 else 1
        if counter >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def recursive_forecast_batched(model, well_raw, exog_raw, scaler_x, scaler_y,
                               base_idx, horizons, seq_len, device):
    n = len(base_idx)
    T = len(well_raw)
    series = np.repeat(well_raw[None, :].astype(np.float64), n, axis=0)
    row = np.arange(n)
    off = np.arange(seq_len)
    preds = {h: None for h in horizons}
    max_h = max(horizons)

    for step in range(1, max_h + 1):
        day = base_idx + step
        idx = day[:, None] - seq_len + off[None, :]
        t = series[row[:, None], idx]
        diff = t - series[row[:, None], idx - 1]
        trend = np.where(t > series[row[:, None], idx - 6], 1.0, -1.0)
        lag1 = series[row[:, None], idx - 1]
        lag7 = series[row[:, None], idx - 7]
        lag30 = series[row[:, None], idx - 30]
        roll7 = np.zeros_like(t)
        for k in range(7):
            roll7 += series[row[:, None], idx - 6 + k]
        roll7 /= 7.0

        target_feats = np.stack([t, diff, trend, lag1, lag7, lag30, roll7], axis=-1)
        exog = exog_raw[idx]
        win_raw = np.concatenate([target_feats, exog], axis=-1)

        n_flat = n * seq_len
        win_scaled = scaler_x.transform(win_raw.reshape(n_flat, 26)).reshape(n, seq_len, 26)
        x = torch.FloatTensor(win_scaled).to(device)
        with torch.no_grad():
            pred_scaled = model(x).cpu().numpy()
        pred_raw = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        series[row, day] = pred_raw
        if step in horizons:
            preds[step] = pred_raw.copy()

    return preds


def build_features(full_df, well, train_day_mask):
    temporal_cols = ['month_sin', 'month_cos', 'PRCP', 'TMAX', 'TMIN', 'TAVG', 'prcp_7d_cum',
                     'Potential_Water_Deficit', 'Deficit_diff', 'NDVI', 'NDVI_16d_trend',
                     'PDSI', 'PDSI_diff', 'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg',
                     'SoilMoi40_100cm_tavg', 'SoilMoi00_10cm_diff', 'SoilMoi40_100cm_diff',
                     'Evapotranspiration_mm_day']
    well_df = full_df[['Date', well] + temporal_cols].copy()
    well_df['diff'] = well_df[well].diff().fillna(0)
    wv = well_df[well].to_numpy(float)
    trend = np.where(wv[6:] > wv[:-6], 1.0, -1.0)
    well_df['trend'] = np.concatenate([np.zeros(6), trend])
    LAG_DAYS = [1, 7, 30]
    for lag in LAG_DAYS:
        well_df[f'{well}_lag_{lag}d'] = well_df[well].shift(lag)
    well_df[f'{well}_roll_mean_7d'] = well_df[well].rolling(7, min_periods=1).mean()
    lag_cols = [f'{well}_lag_{lag}d' for lag in LAG_DAYS] + [f'{well}_roll_mean_7d']
    for col in lag_cols:
        well_df[col] = well_df[col].ffill().fillna(0)

    feature_cols = [well, 'diff', 'trend'] + lag_cols + temporal_cols
    scaler_x = MinMaxScaler().fit(well_df[feature_cols].values[train_day_mask])
    scaler_y = MinMaxScaler().fit(well_df[[well]].values[train_day_mask])
    x_scaled = scaler_x.transform(well_df[feature_cols].values)
    y_scaled = scaler_y.transform(well_df[[well]].values)

    return (well_df, feature_cols, scaler_x, scaler_y, x_scaled, y_scaled,
            well_df[well].to_numpy(float), well_df[temporal_cols].to_numpy(float))


def main():
    full_df = pd.read_csv(DATA_PATH, parse_dates=['Date'])
    full_df['month_sin'] = np.sin(2 * np.pi * full_df['Date'].dt.month / 12)
    full_df['month_cos'] = np.cos(2 * np.pi * full_df['Date'].dt.month / 12)
    full_df['prcp_7d_cum'] = full_df['PRCP'].rolling(window=7, min_periods=1).sum().fillna(0)

    date_arr = full_df['Date'].values
    n_days = len(date_arr)
    train_end_idx = int(n_days * TRAIN_RATIO) - 1
    val_end_idx = int(n_days * (TRAIN_RATIO + VAL_RATIO)) - 1
    train_end_ts = date_arr[train_end_idx]
    val_end_ts = date_arr[val_end_idx]
    train_day_mask = date_arr <= train_end_ts

    variants = [
        dict(label='BiLSTM-Rec',   backbone='bilstm', attn_mode=None,        output='recursive', group='Comment3'),
        dict(label='BiLSTM-Dir',   backbone='bilstm', attn_mode=None,        output='direct',    group='Comment3'),
        dict(label='BiLSTM-Multi', backbone='bilstm', attn_mode=None,        output='multi',     group='Comment3'),
        dict(label='MHA-Rec',      backbone='mha',    attn_mode='dual',      output='recursive', group='Comment3'),
        dict(label='MHA-Dir',      backbone='mha',    attn_mode='dual',      output='direct',    group='Comment3'),
        dict(label='MHA-Multi',    backbone='mha',    attn_mode='dual',      output='multi',     group='Comment3+4'),
        dict(label='MHA-time-only',    backbone='mha', attn_mode='time_only',    output='multi', group='Comment4'),
        dict(label='MHA-feature-only', backbone='mha', attn_mode='feature_only', output='multi', group='Comment4'),
        dict(label='MHA-dual-fixed',   backbone='mha', attn_mode='dual_fixed',   output='multi', group='Comment4'),
    ]

    all_rows = []

    for well in well_columns:
        print(f'\n{"="*20} Well {well} {"="*20}')
        (well_df, feature_cols, scaler_x, scaler_y, x_scaled, y_scaled,
         well_raw, exog_raw) = build_features(full_df, well, train_day_mask)
        params = HYPERPARAMS[well]
        input_dim = len(feature_cols)

        X_multi, y_multi = create_multistep_sequences(x_scaled, y_scaled, SEQ_LENGTH, HORIZONS)
        len_multi = len(X_multi)
        max_h = max(HORIZONS)
        seq_base = date_arr[SEQ_LENGTH - 1: SEQ_LENGTH - 1 + len_multi]
        seq_tmax = date_arr[SEQ_LENGTH + max_h - 1: SEQ_LENGTH + max_h - 1 + len_multi]
        train_seq_mask = seq_tmax <= train_end_ts
        val_seq_mask = (seq_base > train_end_ts) & (seq_tmax <= val_end_ts)
        test_seq_mask = seq_base > val_end_ts
        test_base_idx = (SEQ_LENGTH - 1) + np.where(test_seq_mask)[0]

        X_dir, y_dir = {}, {}
        for h in HORIZONS:
            Xh, yh = create_multistep_sequences(x_scaled, y_scaled, SEQ_LENGTH, [h])
            X_dir[h], y_dir[h] = Xh[:len_multi], yh[:len_multi]
        X_rec, y_rec = create_multistep_sequences(x_scaled, y_scaled, SEQ_LENGTH, [1])
        X_rec, y_rec = X_rec[:len_multi], y_rec[:len_multi]

        X_train_multi = torch.FloatTensor(X_multi[train_seq_mask]).to(DEVICE)
        y_train_multi = torch.FloatTensor(y_multi[train_seq_mask]).to(DEVICE)
        X_val_multi = torch.FloatTensor(X_multi[val_seq_mask]).to(DEVICE)
        y_val_multi = torch.FloatTensor(y_multi[val_seq_mask]).to(DEVICE)
        X_test_multi = torch.FloatTensor(X_multi[test_seq_mask]).to(DEVICE)

        actuals = {h: well_raw[test_base_idx + h] for h in HORIZONS}

        for v in variants:
            label = v['label']
            out = v['output']
            try:
                if out == 'multi':
                    model = AblationModel(input_dim, params['hidden_dim'], params['num_layers'],
                                          params['num_heads'], len(HORIZONS), params['dropout'],
                                          backbone=v['backbone'], attn_mode=v['attn_mode']).to(DEVICE)
                    model = train_final(model, X_train_multi, y_train_multi,
                                        X_val_multi, y_val_multi, params, DEVICE)
                    with torch.no_grad():
                        pred_scaled = model(X_test_multi).cpu().numpy()
                    preds = {HORIZONS[j]: scaler_y.inverse_transform(
                        pred_scaled[:, j].reshape(-1, 1)).flatten() for j in range(len(HORIZONS))}

                elif out == 'direct':
                    preds = {}
                    for h in HORIZONS:
                        m = AblationModel(input_dim, params['hidden_dim'], params['num_layers'],
                                          params['num_heads'], 1, params['dropout'],
                                          backbone=v['backbone'], attn_mode=v['attn_mode']).to(DEVICE)
                        Xtr = torch.FloatTensor(X_dir[h][train_seq_mask]).to(DEVICE)
                        ytr = torch.FloatTensor(y_dir[h][train_seq_mask]).to(DEVICE)
                        Xv = torch.FloatTensor(X_dir[h][val_seq_mask]).to(DEVICE)
                        yv = torch.FloatTensor(y_dir[h][val_seq_mask]).to(DEVICE)
                        Xte = torch.FloatTensor(X_dir[h][test_seq_mask]).to(DEVICE)
                        m = train_final(m, Xtr, ytr, Xv, yv, params, DEVICE)
                        with torch.no_grad():
                            ps = m(Xte).cpu().numpy()
                        preds[h] = scaler_y.inverse_transform(ps.reshape(-1, 1)).flatten()

                else:
                    m = AblationModel(input_dim, params['hidden_dim'], params['num_layers'],
                                      params['num_heads'], 1, params['dropout'],
                                      backbone=v['backbone'], attn_mode=v['attn_mode']).to(DEVICE)
                    Xtr = torch.FloatTensor(X_rec[train_seq_mask]).to(DEVICE)
                    ytr = torch.FloatTensor(y_rec[train_seq_mask]).to(DEVICE)
                    Xv = torch.FloatTensor(X_rec[val_seq_mask]).to(DEVICE)
                    yv = torch.FloatTensor(y_rec[val_seq_mask]).to(DEVICE)
                    m = train_final(m, Xtr, ytr, Xv, yv, params, DEVICE)
                    preds = recursive_forecast_batched(m, well_raw, exog_raw, scaler_x, scaler_y,
                                                       test_base_idx, HORIZONS, SEQ_LENGTH, DEVICE)

                for h in HORIZONS:
                    met = calculate_metrics(actuals[h], preds[h])
                    all_rows.append(dict(Well=well, Variant=label, Group=v['group'],
                                         Backbone=v['backbone'], AttnMode=v['attn_mode'],
                                         Output=v['output'], Horizon=h,
                                         R2=met['r2'], KGE=met['kge'], NSE=met['nse'],
                                         RMSE=met['rmse'], PBIAS=met['pbias']))
                    print(f'  {label:18s} T+{h:2d}: R2={met["r2"]:.4f}  KGE={met["kge"]:.4f}  '
                          f'NSE={met["nse"]:.4f}  RMSE={met["rmse"]:.4f}  PBIAS={met["pbias"]:.2f}')
                torch.cuda.empty_cache()

            except Exception as e:
                import traceback
                print(f'  [{label}] FAILED: {e}')
                traceback.print_exc()
                torch.cuda.empty_cache()

    res = pd.DataFrame(all_rows)
    res.to_csv(os.path.join(OUTPUT_DIR, 'ablation_summary_long.csv'), index=False, encoding='utf-8-sig')

    res['AttnMode'] = res['AttnMode'].fillna('none')
    wide = res.pivot_table(index=['Well', 'Variant', 'Group', 'Backbone', 'AttnMode', 'Output'],
                           columns='Horizon', values=['R2', 'KGE', 'NSE', 'RMSE', 'PBIAS'])
    wide.columns = [f'T{c[1]}_{c[0]}' for c in wide.columns]
    wide = wide.sort_index(level=0).reset_index()
    wide.to_csv(os.path.join(OUTPUT_DIR, 'ablation_summary_wide.csv'), index=False, encoding='utf-8-sig')

    variant_order = [v['label'] for v in variants]
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    for wi, well in enumerate(well_columns):
        sub = res[res['Well'] == well]
        for metric, axrow in [('R2', 0), ('RMSE', 1)]:
            ax = axes[axrow, wi]
            for lab in variant_order:
                s = sub[sub['Variant'] == lab].sort_values('Horizon')
                ax.plot(s['Horizon'], s[metric], 'o-', label=lab)
            ax.set_title(f'{well}  {metric}', fontsize=11, fontweight='bold')
            ax.set_xlabel('Horizon (day)')
            ax.set_ylabel(metric)
            ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(variants), fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUTPUT_DIR, 'Error_vs_Horizon.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    print('\n' + '=' * 66)
    print('[OK] Ablation experiments complete')
    print(f'    long table: {os.path.join(OUTPUT_DIR, "ablation_summary_long.csv")}')
    print(f'    wide table: {os.path.join(OUTPUT_DIR, "ablation_summary_wide.csv")}')
    print(f'    figure:     {os.path.join(OUTPUT_DIR, "Error_vs_Horizon.png")}')


if __name__ == '__main__':
    main()
