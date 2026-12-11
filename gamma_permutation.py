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

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'supplementary_results')
os.makedirs(OUT_DIR, exist_ok=True)

DATA_PATH = os.path.join(BASE, 'master_dataset_2024_final.csv')
HYPERPARAM_FILE = os.path.join(BASE, 'hyperparams_all_models.csv')

HORIZONS = [30, 60, 90]
SEQ_LENGTH = 30
RANDOM_SEED = 42
TRAIN_RATIO = 0.64
VAL_RATIO = 0.16
well_columns = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class MultiBranch_BiLSTM_MHA_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, n_horizons, dropout=0.2):
        super().__init__()
        H = hidden_dim
        H2 = hidden_dim * 2
        self.input_proj = nn.Linear(input_dim, H)
        self.lstm = nn.LSTM(H, H, num_layers, bidirectional=True, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.time_mha = nn.MultiheadAttention(embed_dim=H2, num_heads=num_heads,
                                              batch_first=True, dropout=dropout)
        self.feat_in = nn.Linear(SEQ_LENGTH, H)
        self.feat_mha = nn.MultiheadAttention(embed_dim=H, num_heads=num_heads,
                                              batch_first=True, dropout=dropout)
        self.feat_out = nn.Linear(H, SEQ_LENGTH)
        self.fusion_gate = nn.Sequential(
            nn.Linear(H2 * 2, H2), nn.ReLU(), nn.Linear(H2, 1), nn.Sigmoid())
        self.norm = nn.LayerNorm(H2)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(H2, 1) for _ in range(n_horizons)])

    def forward(self, x, return_attn=False):
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)
        time_attn, time_weights = self.time_mha(lstm_out, lstm_out, lstm_out)
        feat_seq = self.feat_in(lstm_out.transpose(1, 2))
        feat_attn_c, feat_weights = self.feat_mha(feat_seq, feat_seq, feat_seq)
        feat_attn = self.feat_out(feat_attn_c).transpose(1, 2)
        gate_input = torch.cat([time_attn.mean(dim=1), feat_attn.mean(dim=1)], dim=-1)
        gamma = self.fusion_gate(gate_input)
        fused = gamma.unsqueeze(-1) * time_attn + (1.0 - gamma.unsqueeze(-1)) * feat_attn
        encoded = self.norm(lstm_out + self.dropout(fused))
        shared_feat = encoded[:, -1, :]
        out = torch.cat([head(shared_feat) for head in self.heads], dim=1)
        if return_attn:
            return out, time_weights, feat_weights, gamma
        return out


hp = {}
hpdf = pd.read_csv(HYPERPARAM_FILE, encoding='utf-8-sig')
hpdf = hpdf[hpdf['Model'] == 'BiLSTM-MHA']
for _, r in hpdf.iterrows():
    hp[r['Well']] = ast.literal_eval(r['Params'])


def calculate_metrics(actual, predicted):
    a = np.asarray(actual).flatten().astype(float)
    p = np.asarray(predicted).flatten().astype(float)
    eps = 1e-8
    r2 = r2_score(a, p)
    nse = 1.0 - (np.sum((a - p) ** 2) / (np.sum((a - np.mean(a)) ** 2) + eps))
    rmse = np.sqrt(mean_squared_error(a, p))
    pbias = 100.0 * (np.sum(a - p) / (np.sum(a) + eps))
    r = np.corrcoef(a, p)[0, 1] if (np.std(a) > 0 and np.std(p) > 0) else 0.0
    alpha = np.std(p) / (np.std(a) + eps)
    beta = np.mean(p) / (np.mean(a) + eps)
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    return {'r2': r2, 'nse': nse, 'rmse': rmse, 'pbias': pbias, 'kge': kge}


def create_sequences(x, y, seq_len, horizons):
    X, Y = [], []
    for i in range(seq_len, len(x) - max(horizons) + 1):
        X.append(x[i - seq_len:i])
        Y.append([y[i + h - 1][0] for h in horizons])
    return np.array(X), np.array(Y)


def build_features(full_df, well, train_day_mask):
    temporal_cols = ['month_sin', 'month_cos', 'PRCP', 'TMAX', 'TMIN', 'TAVG', 'prcp_7d_cum',
                     'Potential_Water_Deficit', 'Deficit_diff', 'NDVI', 'NDVI_16d_trend',
                     'PDSI', 'PDSI_diff', 'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg',
                     'SoilMoi40_100cm_tavg', 'SoilMoi00_10cm_diff', 'SoilMoi40_100cm_diff',
                     'Evapotranspiration_mm_day']
    wdf = full_df[['Date', well] + temporal_cols].copy()
    wdf['diff'] = wdf[well].diff().fillna(0)
    wv = wdf[well].to_numpy(float)
    trend = np.where(wv[6:] > wv[:-6], 1.0, -1.0)
    wdf['trend'] = np.concatenate([np.zeros(6), trend])
    for lag in [1, 7, 30]:
        wdf[f'{well}_lag_{lag}d'] = wdf[well].shift(lag)
    wdf[f'{well}_roll_mean_7d'] = wdf[well].rolling(7, min_periods=1).mean()
    lag_cols = [f'{well}_lag_{lag}d' for lag in [1, 7, 30]] + [f'{well}_roll_mean_7d']
    for c in lag_cols:
        wdf[c] = wdf[c].ffill().fillna(0)
    fcols = [well, 'diff', 'trend'] + lag_cols + temporal_cols
    sx = MinMaxScaler().fit(wdf[fcols].values[train_day_mask])
    sy = MinMaxScaler().fit(wdf[[well]].values[train_day_mask])
    xs = sx.transform(wdf[fcols].values)
    ys = sy.transform(wdf[[well]].values)
    return fcols, sx, sy, xs, ys, wdf[well].to_numpy(float), wdf[temporal_cols].to_numpy(float)


def train_final(model, Xtr, ytr, Xv, yv, params):
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    opt = optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
    crit = nn.SmoothL1Loss()
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=15)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=params['batch_size'], shuffle=True)
    bk, bl, bs, cnt = -999.0, float('inf'), None, 0
    for _ in range(params.get('epochs', 150)):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(Xv)
            vl = crit(vp, yv).item()
            vk = calculate_metrics(yv.cpu().numpy(), vp.cpu().numpy())['kge']
        sched.step(vl)
        if vk > bk - 0.002:
            if vk > bk:
                bk, bl = vk, vl
                bs = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            cnt = 0
        else:
            cnt += 3 if vl > bl * 1.5 else 1
        if cnt >= 35:
            break
    if bs is not None:
        model.load_state_dict(bs)
    model.eval()
    return model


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

    gamma_corr_rows = []
    perm_rows = []

    for well in well_columns:
        print(f'=== Well {well} ===')
        fcols, sx, sy, xs, ys, well_raw, exog_raw = build_features(full_df, well, train_day_mask)
        p = hp[well]
        X_seq, y_seq = create_sequences(xs, ys, SEQ_LENGTH, HORIZONS)
        max_h = max(HORIZONS)
        seq_base = date_arr[SEQ_LENGTH - 1: SEQ_LENGTH - 1 + len(X_seq)]
        seq_tmax = date_arr[SEQ_LENGTH + max_h - 1: SEQ_LENGTH + max_h - 1 + len(X_seq)]
        train_seq_mask = seq_tmax <= train_end_ts
        val_seq_mask = (seq_base > train_end_ts) & (seq_tmax <= val_end_ts)
        test_seq_mask = seq_base > val_end_ts
        base_dates = seq_base[test_seq_mask]
        base_idx = (SEQ_LENGTH - 1) + np.where(test_seq_mask)[0]

        Xtr = torch.FloatTensor(X_seq[train_seq_mask]).to(DEVICE)
        ytr = torch.FloatTensor(y_seq[train_seq_mask]).to(DEVICE)
        Xv = torch.FloatTensor(X_seq[val_seq_mask]).to(DEVICE)
        yv = torch.FloatTensor(y_seq[val_seq_mask]).to(DEVICE)
        Xte = torch.FloatTensor(X_seq[test_seq_mask]).to(DEVICE)

        model = MultiBranch_BiLSTM_MHA_Model(len(fcols), p['hidden_dim'], p['num_layers'],
                                             p['num_heads'], len(HORIZONS), p['dropout']).to(DEVICE)
        model = train_final(model, Xtr, ytr, Xv, yv, p)

        with torch.no_grad():
            out, tw, fw, gamma = model(Xte, return_attn=True)
        gamma_np = gamma.cpu().numpy().flatten()

        prcp = full_df['PRCP'].values[base_idx]
        pdsi = full_df['PDSI'].values[base_idx]
        gwl = well_raw[base_idx]
        dgwl = gwl - well_raw[base_idx - 1]
        for name, x in [('PRCP', prcp), ('PDSI', pdsi), ('dGWL', dgwl)]:
            r = np.corrcoef(gamma_np, x)[0, 1]
            gamma_corr_rows.append(dict(Well=well, Variable=name, Pearson_r=round(float(r), 4)))
        dry = pdsi < 0
        gamma_corr_rows.append(dict(Well=well, Variable='gamma_dry_mean(PDSI<0)',
                                    Pearson_r=round(float(gamma_np[dry].mean()), 4)))
        gamma_corr_rows.append(dict(Well=well, Variable='gamma_wet_mean(PDSI>=0)',
                                    Pearson_r=round(float(gamma_np[~dry].mean()), 4)))

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(base_dates, gamma_np, lw=0.8, color='#5470c6')
        ax.set_title(f'{well} - gating coefficient gamma over the test period')
        ax.set_ylabel('gamma')
        ax.set_xlabel('Date')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        fig.savefig(os.path.join(OUT_DIR, f'gamma_timeseries_{well}.png'), dpi=200, bbox_inches='tight')
        plt.close(fig)

        y_test_90 = y_seq[test_seq_mask, 2]
        with torch.no_grad():
            base_pred = model(Xte).cpu().numpy()[:, 2]
        base_nse = calculate_metrics(y_test_90, base_pred)['nse']
        Xte_np = X_seq[test_seq_mask].copy()
        for j, fname in enumerate(fcols):
            Xshuf = Xte_np.copy()
            flat = Xshuf[:, :, j].flatten().copy()
            np.random.seed(0)
            np.random.shuffle(flat)
            Xshuf[:, :, j] = flat.reshape(Xshuf.shape[0], Xshuf.shape[1])
            with torch.no_grad():
                pred_shuf = model(torch.FloatTensor(Xshuf).to(DEVICE)).cpu().numpy()[:, 2]
            nse_shuf = calculate_metrics(y_test_90, pred_shuf)['nse']
            perm_rows.append(dict(Well=well, Feature=fname, drop_in_NSE=round(float(base_nse - nse_shuf), 5)))
        torch.cuda.empty_cache()

    pd.DataFrame(gamma_corr_rows).to_csv(os.path.join(OUT_DIR, 'gamma_correlation.csv'),
                                         index=False, encoding='utf-8-sig')
    perm_df = pd.DataFrame(perm_rows).sort_values(['Well', 'drop_in_NSE'], ascending=[True, False])
    perm_df.to_csv(os.path.join(OUT_DIR, 'permutation_importance.csv'), index=False, encoding='utf-8-sig')

    print('\n[OK] gamma correlation and permutation importance complete ->', OUT_DIR)


if __name__ == '__main__':
    main()
