import os, ast, time, random, warnings, traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA_PATH = os.path.join(BASE, 'master_dataset_2024_final.csv')
HYPERPARAM_FILE = os.path.join(HERE, 'hyperparams_all_models.csv')
OUTPUT_DIR = os.path.join(HERE, '多次重复_结果_leakage_free')
PRED_DIR = os.path.join(OUTPUT_DIR, 'Predictions')
LOG_FILE = os.path.join(OUTPUT_DIR, 'run_log.txt')
os.makedirs(PRED_DIR, exist_ok=True)

HORIZONS = [30, 60, 90]
SEQ_LENGTH = 30
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
EPOCHS_FINAL = 150
TRAIN_RATIO = 0.64
VAL_RATIO = 0.16
well_columns = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']
MODEL_NAMES = ['BiLSTM-MHA', 'BiLSTM', 'LSTM', 'RF', 'XGBoost',
               'Transformer', 'CNN-LSTM-Attention', 'Attention-LSTM', 'TCN', 'TFT']

TRAIN_CONFIG = {
    'BiLSTM-MHA':         dict(es='kge',  patience=35, sched_patience=15),
    'BiLSTM':             dict(es='loss', patience=25, sched_patience=12),
    'LSTM':               dict(es='loss', patience=25, sched_patience=12),
    'Transformer':        dict(es='kge',  patience=35, sched_patience=10),
    'CNN-LSTM-Attention': dict(es='kge',  patience=35, sched_patience=10),
    'Attention-LSTM':     dict(es='kge',  patience=35, sched_patience=10),
    'TCN':                dict(es='kge',  patience=35, sched_patience=10),
    'TFT':                dict(es='kge',  patience=35, sched_patience=10),
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    return feature_cols, scaler_x, scaler_y, x_scaled, y_scaled


def prepare_well(full_df, well):
    date_arr = full_df['Date'].values
    n_days = len(date_arr)
    train_end_idx = int(n_days * TRAIN_RATIO) - 1
    val_end_idx = int(n_days * (TRAIN_RATIO + VAL_RATIO)) - 1
    train_end_ts = date_arr[train_end_idx]
    val_end_ts = date_arr[val_end_idx]
    train_day_mask = date_arr <= train_end_ts

    feature_cols, scaler_x, scaler_y, x_scaled, y_scaled = build_features(full_df, well, train_day_mask)
    X_seq, y_seq = create_multistep_sequences(x_scaled, y_scaled, SEQ_LENGTH, HORIZONS)
    max_h = max(HORIZONS)
    seq_base_dates = date_arr[SEQ_LENGTH - 1: SEQ_LENGTH - 1 + len(X_seq)]
    seq_target_max_dates = date_arr[SEQ_LENGTH + max_h - 1: SEQ_LENGTH + max_h - 1 + len(X_seq)]

    train_seq_mask = seq_target_max_dates <= train_end_ts
    val_seq_mask = (seq_base_dates > train_end_ts) & (seq_target_max_dates <= val_end_ts)
    test_seq_mask = seq_base_dates > val_end_ts

    X_train = X_seq[train_seq_mask]
    y_train = y_seq[train_seq_mask]
    X_val = X_seq[val_seq_mask]
    y_val = y_seq[val_seq_mask]
    X_test = X_seq[test_seq_mask]
    y_test = y_seq[test_seq_mask]
    base_dates_test = seq_base_dates[test_seq_mask]

    return {
        'input_dim': len(feature_cols),
        'X_train': torch.FloatTensor(X_train).to(DEVICE),
        'y_train': torch.FloatTensor(y_train).to(DEVICE),
        'X_val': torch.FloatTensor(X_val).to(DEVICE),
        'y_val': torch.FloatTensor(y_val).to(DEVICE),
        'X_test': torch.FloatTensor(X_test).to(DEVICE),
        'y_test_numpy': y_test,
        'X_train_flat': X_train.reshape(len(X_train), -1),
        'y_train_flat': y_train,
        'X_test_flat': X_test.reshape(len(X_test), -1),
        'scaler_y': scaler_y,
        'base_dates_test': base_dates_test,
    }


class MultiBranch_BiLSTM_MHA_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, n_horizons, dropout=0.2):
        super().__init__()
        H, H2 = hidden_dim, hidden_dim * 2
        self.input_proj = nn.Linear(input_dim, H)
        self.lstm = nn.LSTM(H, H, num_layers, bidirectional=True, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.time_mha = nn.MultiheadAttention(embed_dim=H2, num_heads=num_heads,
                                              batch_first=True, dropout=dropout)
        self.feat_in = nn.Linear(SEQ_LENGTH, H)
        self.feat_mha = nn.MultiheadAttention(embed_dim=H, num_heads=num_heads,
                                              batch_first=True, dropout=dropout)
        self.feat_out = nn.Linear(H, SEQ_LENGTH)
        self.fusion_gate = nn.Sequential(nn.Linear(H2 * 2, H2), nn.ReLU(), nn.Linear(H2, 1), nn.Sigmoid())
        self.norm = nn.LayerNorm(H2)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(H2, 1) for _ in range(n_horizons)])

    def forward(self, x):
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)
        time_attn, _ = self.time_mha(lstm_out, lstm_out, lstm_out)
        feat_seq = lstm_out.transpose(1, 2)
        feat_seq = self.feat_in(feat_seq)
        feat_attn_c, _ = self.feat_mha(feat_seq, feat_seq, feat_seq)
        feat_attn = self.feat_out(feat_attn_c).transpose(1, 2)
        gate_input = torch.cat([time_attn.mean(dim=1), feat_attn.mean(dim=1)], dim=-1)
        gamma = self.fusion_gate(gate_input)
        fused = gamma.unsqueeze(-1) * time_attn + (1 - gamma.unsqueeze(-1)) * feat_attn
        encoded = self.norm(lstm_out + self.dropout(fused))
        shared_feat = encoded[:, -1, :]
        return torch.cat([head(shared_feat) for head in self.heads], dim=1)


class MultiBranch_BiLSTM_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, n_horizons, dropout=0.2):
        super().__init__()
        self.feature_proj = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim * 2, 1) for _ in range(n_horizons)])

    def forward(self, x):
        x = self.feature_proj(x)
        lstm_out, _ = self.lstm(x)
        shared_feat = lstm_out[:, -1, :]
        return torch.cat([head(shared_feat) for head in self.heads], dim=1)


class MultiBranch_LSTM_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, n_horizons, dropout=0.2):
        super().__init__()
        self.feature_proj = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True, bidirectional=False,
                            dropout=dropout if num_layers > 1 else 0)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(n_horizons)])

    def forward(self, x):
        x = self.feature_proj(x)
        lstm_out, _ = self.lstm(x)
        shared_feat = lstm_out[:, -1, :]
        return torch.cat([head(shared_feat) for head in self.heads], dim=1)


class TemporalSoftAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Linear(hidden, 1)

    def forward(self, x):
        w = self.score(x).squeeze(-1)
        w = F.softmax(w, dim=1)
        return torch.sum(x * w.unsqueeze(-1), dim=1), w


class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model, n_heads, n_layers, d_ff, n_horizons, dropout, seq_len=SEQ_LENGTH):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(n_horizons)])

    def forward(self, x):
        x = self.input_proj(x) + self.pos_embed
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))
        return torch.cat([h(x) for h in self.heads], dim=1)


class AttentionLSTM(nn.Module):
    def __init__(self, input_dim, hidden, layers, n_horizons, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0)
        self.attn = TemporalSoftAttention(hidden * 2)
        self.heads = nn.ModuleList([nn.Linear(hidden * 2, 1) for _ in range(n_horizons)])

    def forward(self, x):
        out, _ = self.lstm(x)
        ctx, _ = self.attn(out)
        return torch.cat([h(ctx) for h in self.heads], dim=1)


class CNNLSTMAttention(nn.Module):
    def __init__(self, input_dim, conv_channels, kernel_size, lstm_hidden, lstm_layers, n_horizons, dropout):
        super().__init__()
        self.conv = nn.Conv1d(input_dim, conv_channels, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(conv_channels)
        self.lstm = nn.LSTM(conv_channels, lstm_hidden, lstm_layers, batch_first=True, bidirectional=True,
                            dropout=dropout if lstm_layers > 1 else 0)
        self.attn = TemporalSoftAttention(lstm_hidden * 2)
        self.heads = nn.ModuleList([nn.Linear(lstm_hidden * 2, 1) for _ in range(n_horizons)])

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.relu(self.bn(self.conv(x)))
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        ctx, _ = self.attn(out)
        return torch.cat([h(ctx) for h in self.heads], dim=1)


class CausalConvBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, dilation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_c, out_c, kernel_size, dilation=dilation, padding=self.pad)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else None

    def forward(self, x):
        out = self.conv(x)[:, :, :-self.pad]
        out = self.relu(out)
        out = self.dropout(out)
        return out + (self.res(x) if self.res is not None else x)


class TCN(nn.Module):
    def __init__(self, input_dim, channels, n_layers, kernel_size, n_horizons, dropout):
        super().__init__()
        layers, in_c = [], input_dim
        for i in range(n_layers):
            layers.append(CausalConvBlock(in_c, channels, kernel_size, 2 ** i, dropout))
            in_c = channels
        self.tcn = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(channels, 1) for _ in range(n_horizons)])

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.tcn(x)
        x = x[:, :, -1]
        return torch.cat([h(x) for h in self.heads], dim=1)


class GatedLinearUnit(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim * 2)

    def forward(self, x):
        a, b = self.proj(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim=None, dropout=0.1):
        super().__init__()
        out_dim = out_dim or in_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.glu = GatedLinearUnit(out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None

    def forward(self, x):
        h = F.elu(self.fc1(x))
        h = self.fc2(h)
        h = self.dropout(h)
        h = self.glu(h)
        r = x if self.res is None else self.res(x)
        return self.norm(h + r)


class TFT(nn.Module):
    def __init__(self, input_dim, d_model, n_heads, lstm_hidden, n_horizons, dropout):
        super().__init__()
        self.vsn_project = nn.Linear(input_dim, input_dim * d_model)
        self.vsn_weight = nn.Sequential(nn.Linear(input_dim, d_model), nn.ReLU(), nn.Linear(d_model, input_dim))
        self.lstm = nn.LSTM(d_model, lstm_hidden, batch_first=True)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.fuse = GRN(lstm_hidden + d_model, d_model, d_model, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(n_horizons)])

    def forward(self, x):
        B, T, n_feat = x.shape
        w = F.softmax(self.vsn_weight(x), dim=-1)
        p = self.vsn_project(x).view(B, T, n_feat, -1)
        v = torch.sum(p * w.unsqueeze(-1), dim=-2)
        l, _ = self.lstm(v)
        a, _ = self.attn(v, v, v)
        c = torch.cat([l, a], dim=-1)
        c = self.dropout(self.fuse(c))
        c = self.norm(v + c)
        pooled = c[:, -1, :]
        return torch.cat([h(pooled) for h in self.heads], dim=1)


def load_params(hyperparam_file, model_name):
    df = pd.read_csv(hyperparam_file, encoding='utf-8-sig')
    df = df[df['Model'] == model_name]
    result = {}
    for _, row in df.iterrows():
        result[row['Well']] = ast.literal_eval(row['Params'])
    return result


def build_neural_model(name, input_dim, p):
    n_h = len(HORIZONS)
    if name == 'BiLSTM-MHA':
        return MultiBranch_BiLSTM_MHA_Model(input_dim, p['hidden_dim'], p['num_layers'], p['num_heads'], n_h, p['dropout'])
    if name == 'BiLSTM':
        return MultiBranch_BiLSTM_Model(input_dim, p['hidden_dim'], p['num_layers'], n_h, p['dropout'])
    if name == 'LSTM':
        return MultiBranch_LSTM_Model(input_dim, p['hidden_dim'], p['num_layers'], n_h, p['dropout'])
    if name == 'Transformer':
        return TransformerModel(input_dim, p['d_model'], p['n_heads'], p['n_layers'], p['d_ff'], n_h, p['dropout'])
    if name == 'CNN-LSTM-Attention':
        return CNNLSTMAttention(input_dim, p['conv_channels'], p['kernel_size'], p['lstm_hidden'], p['lstm_layers'], n_h, p['dropout'])
    if name == 'Attention-LSTM':
        return AttentionLSTM(input_dim, p['hidden'], p['layers'], n_h, p['dropout'])
    if name == 'TCN':
        return TCN(input_dim, p['channels'], p['n_layers'], p['kernel_size'], n_h, p['dropout'])
    if name == 'TFT':
        return TFT(input_dim, p['d_model'], p['n_heads'], p['lstm_hidden'], n_h, p['dropout'])
    raise ValueError(name)


def get_lr(p):
    return p.get('learning_rate', p.get('lr'))


def train_neural(model, X_train, y_train, X_val, y_val, lr, weight_decay, batch_size, cfg, device):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.SmoothL1Loss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                     patience=cfg['sched_patience'])
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    best_kge, best_loss, best_state, counter = -999.0, float('inf'), None, 0
    for _ in range(EPOCHS_FINAL):
        model.train()
        for bx, by in loader:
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
        if cfg['es'] == 'kge':
            if vk > best_kge - 0.002:
                if vk > best_kge:
                    best_kge, best_loss = vk, vl
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                counter = 0
            else:
                counter += 3 if vl > best_loss * 1.5 else 1
        else:
            if vl < best_loss - 1e-6:
                best_loss = vl
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                counter = 0
            else:
                counter += 1
        if counter >= cfg['patience']:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def inverse_transform_predictions(pred_scaled, y_test_numpy, scaler_y):
    test_preds = np.zeros_like(pred_scaled)
    test_actuals = np.zeros_like(y_test_numpy)
    for j in range(len(HORIZONS)):
        test_preds[:, j] = scaler_y.inverse_transform(pred_scaled[:, j].reshape(-1, 1)).flatten()
        test_actuals[:, j] = scaler_y.inverse_transform(y_test_numpy[:, j].reshape(-1, 1)).flatten()
    return test_preds, test_actuals


def run_one(model_name, p, data, seed):
    set_seed(seed)
    if model_name in ('RF', 'XGBoost'):
        pp = dict(p)
        pp['random_state'] = seed
        pp['n_jobs'] = -1
        if model_name == 'XGBoost':
            pp['tree_method'] = 'hist'
            model = MultiOutputRegressor(xgb.XGBRegressor(**pp))
        else:
            model = MultiOutputRegressor(RandomForestRegressor(**pp))
        model.fit(data['X_train_flat'], data['y_train_flat'])
        pred_scaled = model.predict(data['X_test_flat'])
    else:
        model = build_neural_model(model_name, data['input_dim'], p).to(DEVICE)
        cfg = TRAIN_CONFIG[model_name]
        model = train_neural(model, data['X_train'], data['y_train'], data['X_val'], data['y_val'],
                             get_lr(p), p['weight_decay'], p['batch_size'], cfg, DEVICE)
        with torch.no_grad():
            pred_scaled = model(data['X_test']).cpu().numpy()
    return inverse_transform_predictions(pred_scaled, data['y_test_numpy'], data['scaler_y'])


def main():
    t0 = time.time()
    log(f"Device: {DEVICE} | models: {len(MODEL_NAMES)} | seeds: {SEEDS}")
    log(f"Data: {DATA_PATH}")
    log(f"Output: {OUTPUT_DIR}")

    full_df = pd.read_csv(DATA_PATH, parse_dates=['Date'])
    full_df['month_sin'] = np.sin(2 * np.pi * full_df['Date'].dt.month / 12)
    full_df['month_cos'] = np.cos(2 * np.pi * full_df['Date'].dt.month / 12)
    full_df['prcp_7d_cum'] = full_df['PRCP'].rolling(window=7, min_periods=1).sum().fillna(0)

    log("Preparing per-well data splits (64/16/20 chronological, boundary-purged)...")
    data = {well: prepare_well(full_df, well) for well in well_columns}
    n_test = len(data[well_columns[0]]['y_test_numpy'])
    n_train = data[well_columns[0]]['X_train'].shape[0]
    n_val = data[well_columns[0]]['X_val'].shape[0]
    log(f"Sequences: train={n_train}  val={n_val}  test={n_test}")

    log("Loading optimal hyperparameters...")
    params = {}
    for m in MODEL_NAMES:
        params[m] = load_params(HYPERPARAM_FILE, m)
        log(f"  {m}: {len(params[m])} wells")

    all_rows = []
    done = 0
    total = len(SEEDS) * len(MODEL_NAMES) * len(well_columns)

    for seed in SEEDS:
        for model_name in MODEL_NAMES:
            for well in well_columns:
                pred_path = os.path.join(PRED_DIR, model_name, f'{well}_seed{seed}.csv')
                if os.path.exists(pred_path):
                    done += 1
                    continue
                os.makedirs(os.path.dirname(pred_path), exist_ok=True)
                t_ij = time.time()
                try:
                    test_preds, test_actuals = run_one(model_name, params[model_name][well], data[well], seed)

                    pred_df = pd.DataFrame({'Forecast_Base_Date': data[well]['base_dates_test']})
                    for j, h in enumerate(HORIZONS):
                        pred_df[f'Actual_T{h}'] = test_actuals[:, j]
                        pred_df[f'Predicted_T{h}'] = test_preds[:, j]
                    pred_df.to_csv(pred_path, index=False)

                    for j, h in enumerate(HORIZONS):
                        m = calculate_metrics(test_actuals[:, j], test_preds[:, j])
                        all_rows.append({'Model': model_name, 'Well': well, 'Horizon': h, 'Seed': seed,
                                         'R2': m['r2'], 'KGE': m['kge'], 'NSE': m['nse'],
                                         'RMSE': m['rmse'], 'PBIAS': m['pbias']})

                    done += 1
                    log(f"[{done}/{total}] {model_name:20s} {well} seed{seed:>2d}  {time.time()-t_ij:.1f}s")
                except Exception as e:
                    log(f"[FAIL] {model_name} {well} seed{seed}: {e}")
                    log(traceback.format_exc())

                if all_rows:
                    pd.DataFrame(all_rows).to_csv(os.path.join(OUTPUT_DIR, '所有模型_所有种子_指标.csv'),
                                                  index=False, encoding='utf-8-sig')

    log("Aggregating mean +/- std ...")
    long_df = pd.DataFrame(all_rows)
    long_df.to_csv(os.path.join(OUTPUT_DIR, '所有模型_所有种子_指标.csv'), index=False, encoding='utf-8-sig')

    metric_cols = ['R2', 'KGE', 'NSE', 'RMSE', 'PBIAS']
    g = long_df.groupby(['Model', 'Well', 'Horizon'])
    summ = pd.DataFrame({
        **{f'{c}_mean': g[c].mean() for c in metric_cols},
        **{f'{c}_std': g[c].std(ddof=1) for c in metric_cols},
        'n_seeds': g['Seed'].count(),
    }).reset_index()
    summ.to_csv(os.path.join(OUTPUT_DIR, '所有模型_mean_std.csv'), index=False, encoding='utf-8-sig')

    log(f"All done! Total time {(time.time()-t0)/60:.1f} min")
    log(f"Predictions: {PRED_DIR}")
    log(f"Metrics long table: {os.path.join(OUTPUT_DIR, '所有模型_所有种子_指标.csv')}")
    log(f"mean+/-std: {os.path.join(OUTPUT_DIR, '所有模型_mean_std.csv')}")


if __name__ == '__main__':
    main()
