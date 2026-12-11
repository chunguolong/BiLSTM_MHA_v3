# -*- coding: utf-8 -*-
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import matplotlib
matplotlib.use('Agg')

import sys
import time
import random
import logging
import warnings
import traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import shap


# Publication-standard English typography
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')


# ===================== Configuration Parameters =====================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

INPUT_PATH = os.path.join(BASE_DIR, "master_dataset_2024_final.csv")

HORIZONS = [30, 60, 90]
SEQ_LENGTH = 30
RANDOM_SEED = 42
TRAIN_RATIO = 0.64
VAL_RATIO = 0.16  # Remaining 0.20 forms the held-out test set
WELL_COLUMNS = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']

RUN_TIMESTAMP = time.strftime('%Y%m%d_%H%M')
OUTPUT_DIR = os.path.join(
    BASE_DIR,
    f'results_BiLSTM_MHA_v3_leakage_free_{HORIZONS[0]}d_{HORIZONS[1]}d_{HORIZONS[2]}d_{RUN_TIMESTAMP}'
)
LOG_FILE = os.path.join(
    OUTPUT_DIR,
    f'BiLSTM_MHA_v3_leakage_free_{HORIZONS[0]}d_{HORIZONS[1]}d_{HORIZONS[2]}d_{RUN_TIMESTAMP}.log'
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8', mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Execution device: {DEVICE}")
set_seed(RANDOM_SEED)

all_metrics_collection = {h: {} for h in HORIZONS}


# ===================== Core Model (Dual Attention + Gate + Residual) =====================
class MultiBranch_BiLSTM_MHA_Model(nn.Module):
    """BiLSTM coupled with parallel Time-MHA and Feature-MHA, dynamic gated
    fusion, residual layer normalisation, and decoupled multi-branch heads."""

    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, n_horizons, dropout=0.2):
        super().__init__()
        H = hidden_dim
        H2 = hidden_dim * 2

        # Input linear projection
        self.input_proj = nn.Linear(input_dim, H)

        # Bidirectional LSTM encoder
        self.lstm = nn.LSTM(
            H, H, num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Temporal Multi-Head Attention (Time MHA)
        self.time_mha = nn.MultiheadAttention(
            embed_dim=H2, num_heads=num_heads, batch_first=True, dropout=dropout
        )

        # Feature Multi-Head Attention (Feature MHA) over latent BiLSTM channels
        self.feat_in = nn.Linear(SEQ_LENGTH, H)
        self.feat_mha = nn.MultiheadAttention(
            embed_dim=H, num_heads=num_heads, batch_first=True, dropout=dropout
        )
        self.feat_out = nn.Linear(H, SEQ_LENGTH)

        # Dynamic gated fusion
        self.fusion_gate = nn.Sequential(
            nn.Linear(H2 * 2, H2),
            nn.ReLU(),
            nn.Linear(H2, 1),
            nn.Sigmoid()
        )

        # Residual connection + Layer Normalisation
        self.norm = nn.LayerNorm(H2)
        self.dropout = nn.Dropout(dropout)

        # Multi-branch decoupled output heads (one independent linear head per horizon)
        self.heads = nn.ModuleList([nn.Linear(H2, 1) for _ in range(n_horizons)])

    def forward(self, x, return_attn=False):
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)

        # 1. Temporal attention along the L=30 time-step axis
        time_attn, time_weights = self.time_mha(lstm_out, lstm_out, lstm_out)

        # 2. Feature attention along the d=2*dh latent channel axis
        feat_seq = self.feat_in(lstm_out.transpose(1, 2))
        feat_attn_c, feat_weights = self.feat_mha(feat_seq, feat_seq, feat_seq)
        feat_attn = self.feat_out(feat_attn_c).transpose(1, 2)

        # 3. Dynamic gated fusion
        gate_input = torch.cat([time_attn.mean(dim=1), feat_attn.mean(dim=1)], dim=-1)
        gamma = self.fusion_gate(gate_input)
        fused = gamma.unsqueeze(-1) * time_attn + (1.0 - gamma.unsqueeze(-1)) * feat_attn

        # 4. Residual connection + LayerNorm
        encoded = self.norm(lstm_out + self.dropout(fused))

        # 5. Decoupled multi-branch forecasting from the final encoded time step
        shared_feat = encoded[:, -1, :]
        out = torch.cat([head(shared_feat) for head in self.heads], dim=1)

        if return_attn:
            return out, time_weights, feat_weights, gamma
        return out


# ===================== Early Stopping =====================
class KGEarlyStopping:
    """Validation KGE-based early stopping with loss-explosion safeguard.

    Maintains a 0.002 tolerance band around the best validation KGE so minor
    oscillations do not prematurely trigger stopping, whilst accelerating the
    patience counter (+3) if validation loss exceeds 1.5x the best loss.
    """

    def __init__(self, patience=25):
        self.patience = patience
        self.counter = 0
        self.best_kge = -999.0
        self.best_loss = float('inf')
        self.best_state = None
        self.early_stop = False

    def __call__(self, val_kge, val_loss, model):
        if self.best_state is None:
            self.best_kge = val_kge
            self.best_loss = val_loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif val_kge > self.best_kge - 0.002:
            if val_kge > self.best_kge:
                self.best_kge = val_kge
                self.best_loss = val_loss
                self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            if val_loss > self.best_loss * 1.5:
                self.counter += 3
            else:
                self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# ===================== Utility Functions =====================
def calculate_metrics(actual, predicted):
    """Compute R2, NSE, RMSE, PBIAS (%), and KGE."""
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()
    eps = 1e-8
    r2 = r2_score(actual, predicted)
    nse = 1.0 - (np.sum((actual - predicted) ** 2) / (np.sum((actual - np.mean(actual)) ** 2) + eps))
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    pbias = 100.0 * (np.sum(actual - predicted) / (np.sum(actual) + eps))
    r = np.corrcoef(actual, predicted)[0, 1] if (np.std(actual) > 0 and np.std(predicted) > 0) else 0.0
    alpha = np.std(predicted) / (np.std(actual) + eps)
    beta = np.mean(predicted) / (np.mean(actual) + eps)
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    return {'r2': r2, 'nse': nse, 'rmse': rmse, 'pbias': pbias, 'kge': kge}


def create_multistep_sequences(data_x, data_y, seq_len, horizons):
    """Build sliding-window sequences for direct multi-branch forecasting.

    For each index i, the input spans [i - seq_len, i - 1] (forecast base index
    = i - 1) and the targets correspond to indices [i + h - 1 for h in horizons].
    """
    X, y = [], []
    max_h = max(horizons)
    for i in range(seq_len, len(data_x) - max_h + 1):
        X.append(data_x[i - seq_len : i])
        y.append([data_y[i + h - 1][0] for h in horizons])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


# ===================== Main Modelling Pipeline =====================
def main():
    if not os.path.exists(INPUT_PATH):
        logger.error(f"Dataset not found: {INPUT_PATH}")
        return

    logger.info(
        f"Loading dataset and starting leakage-free BiLSTM-MHA forecasting "
        f"(H={HORIZONS}, split=64:16:20, loss=MSE)..."
    )
    full_df = pd.read_csv(INPUT_PATH, parse_dates=['Date'])
    full_df = full_df.sort_values('Date').reset_index(drop=True)

    # Calendar-based and strictly causal exogenous features
    full_df['month_sin'] = np.sin(2.0 * np.pi * full_df['Date'].dt.month / 12.0)
    full_df['month_cos'] = np.cos(2.0 * np.pi * full_df['Date'].dt.month / 12.0)
    full_df['prcp_7d_cum'] = full_df['PRCP'].rolling(window=7, min_periods=1).sum().fillna(0.0)

    temporal_cols = [
        'month_sin', 'month_cos', 'PRCP', 'TMAX', 'TMIN', 'TAVG', 'prcp_7d_cum',
        'Potential_Water_Deficit', 'Deficit_diff', 'NDVI', 'NDVI_16d_trend',
        'PDSI', 'PDSI_diff',
        'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg', 'SoilMoi40_100cm_tavg',
        'SoilMoi00_10cm_diff', 'SoilMoi40_100cm_diff', 'Evapotranspiration_mm_day'
    ]

    # Strict 64:16:20 chronological split on the daily timeline PRIOR to scaling
    date_arr = full_df['Date'].values
    n_days = len(date_arr)
    train_end_idx = int(n_days * TRAIN_RATIO) - 1
    val_end_idx = int(n_days * (TRAIN_RATIO + VAL_RATIO)) - 1
    train_end_ts = date_arr[train_end_idx]
    val_end_ts = date_arr[val_end_idx]

    train_day_mask = date_arr <= train_end_ts
    val_day_mask = (date_arr > train_end_ts) & (date_arr <= val_end_ts)
    test_day_mask = date_arr > val_end_ts

    logger.info(
        f"Chronological 64:16:20 split | "
        f"Train <= {str(train_end_ts)[:10]} ({train_day_mask.sum()}d, {train_day_mask.mean()*100:.2f}%) | "
        f"Val <= {str(val_end_ts)[:10]} ({val_day_mask.sum()}d, {val_day_mask.mean()*100:.2f}%) | "
        f"Test > {str(val_end_ts)[:10]} ({test_day_mask.sum()}d, {test_day_mask.mean()*100:.2f}%)"
    )

    all_summary = []

    for well_idx, well in enumerate(WELL_COLUMNS):
        logger.info(
            f"\n{'='*20} Processing Well [{well_idx+1}/{len(WELL_COLUMNS)}]: "
            f"{well} (BiLSTM-MHA Direct H={HORIZONS}) {'='*20}"
        )

        try:
            well_df = full_df[['Date', well] + temporal_cols].copy()
            well_df['diff'] = well_df[well].diff().fillna(0.0)

            # 7-day rolling binary directional trend indicator (+1 rising, -1 otherwise)
            well_df['trend'] = well_df[well].rolling(7).apply(
                lambda x: 1.0 if x.iloc[-1] > x.iloc[0] else -1.0,
                raw=False
            ).fillna(0.0)

            # Strictly causal lagged and rolling-mean groundwater-level features (no backward fill)
            lag_days = [1, 7, 30]
            for lag in lag_days:
                well_df[f'{well}_lag_{lag}d'] = well_df[well].shift(lag)
            well_df[f'{well}_roll_mean_7d'] = well_df[well].rolling(7, min_periods=1).mean()
            lag_cols = [f'{well}_lag_{lag}d' for lag in lag_days] + [f'{well}_roll_mean_7d']
            for col in lag_cols:
                well_df[col] = well_df[col].ffill().fillna(0.0)

            feature_cols = [well, 'diff', 'trend'] + lag_cols + temporal_cols

            # Train-only [0, 1] MinMax scaling to prevent temporal data leakage
            scaler_x = MinMaxScaler().fit(well_df[feature_cols].values[train_day_mask])
            scaler_y = MinMaxScaler().fit(well_df[[well]].values[train_day_mask])
            x_scaled = scaler_x.transform(well_df[feature_cols].values)
            y_scaled = scaler_y.transform(well_df[[well]].values)

            X_seq, y_seq = create_multistep_sequences(x_scaled, y_scaled, SEQ_LENGTH, HORIZONS)

            # Leakage-free sequence partitioning with cross-boundary target purging:
            #   - Train sequences: furthest target (T+90) <= train_end_ts
            #   - Val sequences:   forecast base date > train_end_ts AND furthest target <= val_end_ts
            #   - Test sequences:  forecast base date > val_end_ts
            max_h = max(HORIZONS)
            seq_base_dates = date_arr[SEQ_LENGTH - 1 : SEQ_LENGTH - 1 + len(X_seq)]
            seq_target_max_dates = date_arr[SEQ_LENGTH + max_h - 1 : SEQ_LENGTH + max_h - 1 + len(X_seq)]

            train_seq_mask = seq_target_max_dates <= train_end_ts
            val_seq_mask = (seq_base_dates > train_end_ts) & (seq_target_max_dates <= val_end_ts)
            test_seq_mask = seq_base_dates > val_end_ts
            n_purged = len(X_seq) - int(train_seq_mask.sum() + val_seq_mask.sum() + test_seq_mask.sum())

            X_train = torch.FloatTensor(X_seq[train_seq_mask]).to(DEVICE)
            y_train = torch.FloatTensor(y_seq[train_seq_mask]).to(DEVICE)
            X_val = torch.FloatTensor(X_seq[val_seq_mask]).to(DEVICE)
            y_val = torch.FloatTensor(y_seq[val_seq_mask]).to(DEVICE)
            X_test = torch.FloatTensor(X_seq[test_seq_mask]).to(DEVICE)
            y_test_numpy = y_seq[test_seq_mask]

            base_dates_test = seq_base_dates[test_seq_mask]
            target_dates_test = {
                h: date_arr[SEQ_LENGTH + h - 1 : SEQ_LENGTH + h - 1 + len(X_seq)][test_seq_mask]
                for h in HORIZONS
            }

            logger.info(
                f"  Sequences (boundary-purged={n_purged}): "
                f"train={int(train_seq_mask.sum())}, "
                f"val={int(val_seq_mask.sum())}, "
                f"test={int(test_seq_mask.sum())}"
            )

            # ===================== Optuna Bayesian Hyperparameter Search =====================
            trial_counter = [0]

            def objective(trial):
                trial_counter[0] += 1
                t_id = trial_counter[0]
                set_seed(RANDOM_SEED + t_id)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128])
                num_layers = trial.suggest_int('num_layers', 1, 3)
                num_heads = trial.suggest_categorical('num_heads', [2, 4, 8])
                lr = trial.suggest_float('learning_rate', 3e-4, 5e-3, log=True)
                batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
                dropout = trial.suggest_float('dropout', 0.15, 0.45)
                weight_decay = trial.suggest_float('weight_decay', 5e-5, 5e-3, log=True)

                try:
                    model = MultiBranch_BiLSTM_MHA_Model(
                        len(feature_cols), hidden_dim, num_layers, num_heads, len(HORIZONS), dropout
                    ).to(DEVICE)
                    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                    criterion = nn.MSELoss()
                    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode='min', factor=0.5, patience=10
                    )

                    train_loader = DataLoader(
                        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
                    )
                    val_loader = DataLoader(
                        TensorDataset(X_val, y_val), batch_size=batch_size * 2, shuffle=False
                    )
                    early_stop = KGEarlyStopping(patience=25)
                    epochs_run = 0

                    for epoch in range(100):
                        epochs_run = epoch + 1
                        model.train()
                        for bx, by in train_loader:
                            optimizer.zero_grad()
                            loss = criterion(model(bx), by)
                            loss.backward()
                            optimizer.step()

                        model.eval()
                        val_preds_list, val_actual_list = [], []
                        with torch.no_grad():
                            for vx, vy in val_loader:
                                val_preds_list.append(model(vx).cpu())
                                val_actual_list.append(vy.cpu())
                            val_preds = torch.cat(val_preds_list, dim=0)
                            val_actual = torch.cat(val_actual_list, dim=0)
                            val_loss = criterion(val_preds, val_actual).item()
                            val_kge = calculate_metrics(val_actual.numpy(), val_preds.numpy())['kge']

                        scheduler.step(val_loss)
                        early_stop(val_kge, val_loss, model)

                        # Report intermediate objective to Optuna MedianPruner
                        trial.report(-val_kge, step=epoch)
                        if trial.should_prune():
                            raise optuna.TrialPruned()

                        if early_stop.early_stop:
                            break

                    early_stop.restore(model)
                    model.eval()
                    with torch.no_grad():
                        train_preds_np = model(X_train).cpu().numpy()
                        train_actual_np = y_train.cpu().numpy()
                        train_kge = calculate_metrics(train_actual_np, train_preds_np)['kge']

                    gap = max(0.0, train_kge - early_stop.best_kge - 0.05)
                    score = early_stop.best_kge - 0.5 * gap
                    logger.info(
                        f"  [{well}] Trial {t_id:02d}/50 | hdim={hidden_dim} layers={num_layers} "
                        f"heads={num_heads} lr={lr:.6f} bs={batch_size} | "
                        f"ValKGE={early_stop.best_kge:.4f} TrainKGE={train_kge:.4f} "
                        f"Gap={gap:.4f} Score={score:.4f} Epochs={epochs_run}"
                    )
                    del model, optimizer, scheduler, train_loader, val_loader
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    return -score

                except optuna.TrialPruned:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise
                except torch.cuda.OutOfMemoryError:
                    logger.warning(
                        f"  [{well}] Trial {t_id:02d}/50 OOM "
                        f"(hdim={hidden_dim}, layers={num_layers}, heads={num_heads}), skipping..."
                    )
                    torch.cuda.empty_cache()
                    return 2.0
                except Exception as e_trial:
                    logger.warning(
                        f"  [{well}] Trial {t_id:02d}/50 error "
                        f"(hdim={hidden_dim}, layers={num_layers}, heads={num_heads}): {e_trial}"
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    return 2.0

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            optuna_storage = f'sqlite:///{OUTPUT_DIR}/optuna_{well}.db'
            study = optuna.create_study(
                direction='minimize',
                sampler=TPESampler(seed=RANDOM_SEED),
                pruner=MedianPruner(n_startup_trials=15, n_warmup_steps=10),
                storage=optuna_storage,
                study_name=f'{well}_v3_leakage_free',
                load_if_exists=True
            )
            n_remaining = 50 - len(study.trials)
            logger.info(
                f"[{well}] Optuna TPE search (n_trials=50, completed={len(study.trials)}, "
                f"remaining={n_remaining})..."
            )
            if n_remaining > 0:
                study.optimize(objective, n_trials=n_remaining)

            best_params = dict(study.best_params)
            best_params['epochs'] = 150
            logger.info(f"[{well}] Hyperparameter search complete. Best params: {best_params}")

            # ===================== Final Training (Strict Train -> Held-Out Val -> Test) =====================
            set_seed(RANDOM_SEED)
            final_model = MultiBranch_BiLSTM_MHA_Model(
                len(feature_cols),
                best_params['hidden_dim'],
                best_params['num_layers'],
                best_params['num_heads'],
                len(HORIZONS),
                best_params['dropout']
            ).to(DEVICE)

            final_criterion = nn.MSELoss()
            final_optimizer = optim.Adam(
                final_model.parameters(),
                lr=best_params['learning_rate'],
                weight_decay=best_params['weight_decay']
            )
            final_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                final_optimizer, mode='min', factor=0.5, patience=15
            )
            final_train_loader = DataLoader(
                TensorDataset(X_train, y_train),
                batch_size=best_params['batch_size'],
                shuffle=True
            )
            final_val_loader = DataLoader(
                TensorDataset(X_val, y_val),
                batch_size=best_params['batch_size'] * 2,
                shuffle=False
            )
            final_early_stop = KGEarlyStopping(patience=35)

            for epoch in range(best_params['epochs']):
                final_model.train()
                epoch_loss = 0.0
                for bx, by in final_train_loader:
                    final_optimizer.zero_grad()
                    loss = final_criterion(final_model(bx), by)
                    loss.backward()
                    final_optimizer.step()
                    epoch_loss += loss.item()

                # Monitor strictly on the independent held-out validation split
                final_model.eval()
                val_preds_list, val_actual_list = [], []
                with torch.no_grad():
                    for vx, vy in final_val_loader:
                        val_preds_list.append(final_model(vx).cpu())
                        val_actual_list.append(vy.cpu())
                    val_preds = torch.cat(val_preds_list, dim=0)
                    val_actual = torch.cat(val_actual_list, dim=0)
                    val_loss = final_criterion(val_preds, val_actual).item()
                    val_kge = calculate_metrics(val_actual.numpy(), val_preds.numpy())['kge']

                final_scheduler.step(val_loss)
                final_early_stop(val_kge, val_loss, final_model)

                if (epoch + 1) % 30 == 0 or (epoch + 1) == best_params['epochs'] or final_early_stop.early_stop:
                    logger.info(
                        f"   [{well}] Epoch {epoch+1:03d} | "
                        f"Train MSE: {epoch_loss / len(final_train_loader):.6f} | "
                        f"Val KGE: {val_kge:.4f} | Val MSE: {val_loss:.6f}"
                    )
                if final_early_stop.early_stop:
                    logger.info(f"   [{well}] Early stopping triggered at epoch {epoch+1}")
                    break

            final_early_stop.restore(final_model)
            final_model.eval()

            with torch.no_grad():
                test_preds_scaled = final_model(X_test).cpu().numpy()

            # Inverse-transform predictions and observations to physical depth (m)
            test_preds = np.zeros_like(test_preds_scaled)
            test_actuals = np.zeros_like(y_test_numpy)
            for j in range(len(HORIZONS)):
                test_preds[:, j] = scaler_y.inverse_transform(
                    test_preds_scaled[:, j].reshape(-1, 1)
                ).flatten()
                test_actuals[:, j] = scaler_y.inverse_transform(
                    y_test_numpy[:, j].reshape(-1, 1)
                ).flatten()

            # Collect test-set metrics
            res_dict = {'Well': well, 'Params': str(best_params)}
            for j, h in enumerate(HORIZONS):
                m = calculate_metrics(test_actuals[:, j], test_preds[:, j])
                res_dict[f'T{h}_R2'] = m['r2']
                res_dict[f'T{h}_KGE'] = m['kge']
                res_dict[f'T{h}_NSE'] = m['nse']
                res_dict[f'T{h}_RMSE'] = m['rmse']
                res_dict[f'T{h}_PBIAS'] = m['pbias']
                all_metrics_collection[h][well] = m
                logger.info(
                    f"   >> [{well}] T+{h:2d}: NSE={m['nse']:.4f}  KGE={m['kge']:.4f}  "
                    f"RMSE={m['rmse']:.4f} m  PBIAS={m['pbias']:.4f}%"
                )
            all_summary.append(res_dict)

            # ==================== Attention Weight Visualisation ====================
            logger.info(f"   >> [{well}] Extracting dual-attention weights...")
            final_model.eval()
            with torch.no_grad():
                _, time_w, feat_w, gamma_vals = final_model(X_test[:512], return_attn=True)

                mean_time_attn = time_w.mean(dim=0).cpu().numpy()
                v_sorted = np.sort(mean_time_attn.flatten())
                vmax = v_sorted[int(len(v_sorted) * 0.95)]
                vmin = 1.0 / SEQ_LENGTH
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(
                    mean_time_attn, cmap='YlGnBu', ax=ax, vmin=vmin, vmax=vmax,
                    xticklabels=range(1, SEQ_LENGTH + 1), yticklabels=range(1, SEQ_LENGTH + 1)
                )
                ax.set_title(f'[{well}] Temporal Attention Weights (vmax={vmax:.3f})', fontsize=14, fontweight='bold')
                ax.set_xlabel('Key Time Step')
                ax.set_ylabel('Query Time Step')
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, f'Attention_Time_{well}.tif'), dpi=300)
                plt.close()

                mean_feat_w = feat_w.mean(dim=0).cpu().numpy()
                n_display = min(64, mean_feat_w.shape[0])
                sub = mean_feat_w[:n_display, :n_display]
                f_sorted = np.sort(sub.flatten())
                f_vmax = f_sorted[int(len(f_sorted) * 0.95)]
                f_vmin = 1.0 / n_display
                fig, ax = plt.subplots(figsize=(12, 10))
                sns.heatmap(sub, cmap='YlOrRd', ax=ax, vmin=f_vmin, vmax=f_vmax)
                ax.set_title(f'[{well}] Latent Feature Attention Weights (vmax={f_vmax:.3f})', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, f'Attention_Feature_{well}.tif'), dpi=300)
                plt.close()

                gamma_np = gamma_vals.cpu().numpy().flatten()
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.hist(gamma_np, bins=30, color='#5470c6', edgecolor='white', alpha=0.8)
                ax.axvline(0.5, color='red', linestyle='--', label='Balance (gamma = 0.5)')
                ax.set_title(f'[{well}] Dynamic Gate Distribution (mean = {gamma_np.mean():.3f})', fontsize=14, fontweight='bold')
                ax.set_xlabel('Fusion Gate Weight (gamma -> 1: Temporal, gamma -> 0: Feature)')
                ax.set_ylabel('Count')
                ax.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, f'Gate_Gamma_{well}.tif'), dpi=300)
                plt.close()

                attn_npz_path = os.path.join(OUTPUT_DIR, f'Attention_Weights_{well}.npz')
                np.savez_compressed(
                    attn_npz_path,
                    time_weights=time_w.cpu().numpy(),
                    feat_weights=feat_w.cpu().numpy(),
                    gamma_vals=gamma_np,
                    time_attn_mean=mean_time_attn,
                    feat_attn_mean=mean_feat_w,
                    time_vmax=vmax, time_vmin=vmin,
                    feat_vmax=f_vmax, feat_vmin=f_vmin,
                    hidden_dim=best_params['hidden_dim']
                )
                logger.info(f"   >> Saved attention weights: {attn_npz_path}")

            # ==================== SHAP Attribution Analysis (per Horizon) ====================
            logger.info(f"   >> [{well}] Running SHAP GradientExplainer across {len(HORIZONS)} horizons...")
            torch.backends.cudnn.enabled = False
            n_bg = min(300, X_test.shape[0] // 2)
            ts = X_test[n_bg : n_bg + 200].clone().detach()
            ts_flat = ts.reshape(ts.shape[0], -1)
            ts_np = ts_flat.cpu().numpy()

            feature_names_agg = np.array(feature_cols)
            ts_agg = ts.mean(dim=1).cpu().numpy()

            for head_idx, h in enumerate(HORIZONS):
                try:
                    bg_h = X_test[:n_bg].clone().detach().requires_grad_(True)

                    class SHAPWrapper(nn.Module):
                        """Single-horizon wrapper for SHAP GradientExplainer."""
                        def __init__(self, model, hidx):
                            super().__init__()
                            self.model = model
                            self.hidx = hidx

                        def forward(self, x_flat):
                            x_3d = x_flat.reshape(x_flat.shape[0], SEQ_LENGTH, -1)
                            out = self.model(x_3d)
                            if out.dim() == 1:
                                out = out.unsqueeze(0)
                            return out[:, self.hidx].unsqueeze(-1)

                    sm = SHAPWrapper(final_model, head_idx).to(DEVICE)
                    sm.eval()
                    explainer = shap.GradientExplainer(sm, bg_h.reshape(bg_h.shape[0], -1))
                    sv_raw = explainer.shap_values(ts_flat)
                    if isinstance(sv_raw, list):
                        if len(sv_raw) == 0:
                            raise RuntimeError("SHAP returned an empty list.")
                        sv_2d = sv_raw[0]
                    else:
                        sv_2d = sv_raw
                    sv_2d = np.squeeze(sv_2d)

                    sv_3d = sv_2d.reshape(sv_2d.shape[0], SEQ_LENGTH, len(feature_cols))
                    sv_feat = sv_3d.sum(axis=1)  # Signed temporal sum preserving additivity

                    npz_path = os.path.join(OUTPUT_DIR, f'SHAP_Values_T{h}_{well}.npz')
                    np.savez_compressed(
                        npz_path,
                        sv_2d=sv_2d,
                        sv_3d=sv_3d,
                        sv_feat=sv_feat,
                        feature_cols=feature_cols,
                        ts_np=ts_np,
                        ts_agg=ts_agg
                    )
                    logger.info(f"   >> Saved SHAP values: {npz_path}")

                    shap.summary_plot(
                        sv_feat, ts_agg, feature_names=feature_names_agg, max_display=10, show=False
                    )
                    plt.gca().set_title(f'[{well}] SHAP Summary (T+{h})', fontsize=16, fontweight='bold', pad=20)
                    plt.tight_layout()
                    plt.savefig(os.path.join(OUTPUT_DIR, f'SHAP_Beeswarm_T{h}_{well}.tif'), dpi=300, bbox_inches='tight')
                    plt.close()

                    shap.summary_plot(
                        sv_feat, ts_agg, feature_names=feature_names_agg,
                        plot_type='bar', max_display=10, show=False
                    )
                    plt.gca().set_title(f'[{well}] SHAP Mean |SHAP| Importance (T+{h})', fontsize=16, fontweight='bold', pad=20)
                    plt.tight_layout()
                    plt.savefig(os.path.join(OUTPUT_DIR, f'SHAP_Bar_T{h}_{well}.tif'), dpi=300, bbox_inches='tight')
                    plt.close()

                    shap_time_feat = np.mean(np.abs(sv_3d), axis=0).T
                    fig, ax = plt.subplots(figsize=(14, 10))
                    sns.heatmap(
                        shap_time_feat, cmap='magma_r',
                        xticklabels=[f't-{SEQ_LENGTH - t}' for t in range(SEQ_LENGTH)],
                        yticklabels=feature_cols,
                        cbar_kws={'label': '|SHAP|'}, ax=ax
                    )
                    ax.set_title(f'[{well}] SHAP Spatiotemporal Heatmap (T+{h})', fontsize=16, fontweight='bold', pad=15)
                    plt.tight_layout()
                    plt.savefig(os.path.join(OUTPUT_DIR, f'SHAP_Heatmap_T{h}_{well}.tif'), dpi=300)
                    plt.close()

                    sv_feat_agg = np.abs(sv_feat).mean(axis=0)
                    top_idx = np.argsort(sv_feat_agg)[-10:]
                    logger.info(f"   >> T+{h} Top-10 features: {[feature_cols[i] for i in top_idx[::-1]]}")

                    del sm, explainer, bg_h
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                except Exception as e_shap:
                    logger.warning(f"   >> [{well}] SHAP T+{h} failed: {e_shap}")
                    logger.debug(traceback.format_exc())

            torch.backends.cudnn.enabled = True
            logger.info(f"   >> [{well}] SHAP analysis complete.")

            # ==================== Save Predictions & Diagnostic Plots ====================
            pred_df = pd.DataFrame({'Forecast_Base_Date': base_dates_test})
            for j, h in enumerate(HORIZONS):
                pred_df[f'Actual_T{h}'] = test_actuals[:, j]
                pred_df[f'Predicted_T{h}'] = test_preds[:, j]
            pred_df.to_csv(os.path.join(OUTPUT_DIR, f'Predictions_MHA_{well}.csv'), index=False)

            n_h = len(HORIZONS)
            fig, axes = plt.subplots(n_h, 1, figsize=(15, 5 * n_h))
            if n_h == 1:
                axes = [axes]
            for j, h in enumerate(HORIZONS):
                axes[j].plot(target_dates_test[h], test_actuals[:, j], label='Observed', color='#000000', linewidth=1.4)
                axes[j].plot(target_dates_test[h], test_preds[:, j], label='BiLSTM-MHA', color='#C62828', linewidth=1.6)
                axes[j].set_title(f'BiLSTM-MHA Forecast: {well} (Horizon T+{h})', fontsize=14, fontweight='bold')
                axes[j].set_ylabel('Groundwater Level (m)', fontsize=12)
                axes[j].legend(fontsize=10)
                axes[j].grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f'Test_Plot_MHA_{well}.tif'), dpi=300)
            plt.close()

            fig, axes = plt.subplots(1, n_h, figsize=(6 * n_h, 5))
            if n_h == 1:
                axes = [axes]
            for j, h in enumerate(HORIZONS):
                res = test_actuals[:, j] - test_preds[:, j]
                sns.histplot(res, kde=True, ax=axes[j], color='#4682B4', stat='density')
                axes[j].axvline(0.0, color='red', linestyle='--')
                axes[j].set_title(f'T+{h} Residuals', fontsize=12, fontweight='bold')
                axes[j].set_xlabel('Residual Error (m)', fontsize=10)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f'Residuals_MHA_{well}.tif'), dpi=300)
            plt.close()

        except Exception as e_well:
            logger.error(f"   [FATAL] Well {well} failed: {e_well}")
            logger.error(traceback.format_exc())
            torch.backends.cudnn.enabled = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

    # ==================== Aggregate Metric Comparison (All Wells) ====================
    metrics_list = ['r2', 'kge', 'nse', 'rmse']
    metrics_labels = ['R2', 'KGE', 'NSE', 'RMSE']
    colors = ['#5470c6', '#91cc75', '#fac858', '#ee6666']

    for h in HORIZONS:
        fig, ax = plt.subplots(figsize=(12, 7), dpi=600)
        x = np.arange(len(metrics_list))
        width = 0.2
        for i, well in enumerate(WELL_COLUMNS):
            if well not in all_metrics_collection[h]:
                continue
            values = [all_metrics_collection[h][well][m] for m in metrics_list]
            offset = (i - len(WELL_COLUMNS) / 2.0 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=well, color=colors[i], edgecolor='white', linewidth=0.5)
            for bar in bars:
                yval = bar.get_height()
                y_pos = yval + 0.01 if yval > 0 else yval - 0.05
                ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f'{yval:.4f}', ha='center', va='bottom', fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_labels, fontsize=14, fontweight='bold')
        ax.set_title(f'BiLSTM-MHA: T+{h} Metrics Comparison', fontsize=18, fontweight='bold')
        ax.set_ylabel('Metric Value')
        ax.legend(title='Well', loc='center left', bbox_to_anchor=(1, 0.5))
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'Metric_Comparison_T{h}.tif'), format='tiff', dpi=600)
        plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, metric, label in zip(axes, ['nse', 'kge', 'rmse'], ['NSE', 'KGE', 'RMSE (m)']):
        for well in WELL_COLUMNS:
            if well not in all_metrics_collection[HORIZONS[0]]:
                continue
            values = [all_metrics_collection[h][well][metric] for h in HORIZONS]
            ax.plot(HORIZONS, values, 'o-', label=well, markersize=6, linewidth=1.5)
        ax.set_xlabel('Forecast Horizon (days)')
        ax.set_ylabel(label)
        ax.set_title(f'{label} vs. Forecast Horizon')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'Error_vs_Horizon.tif'), dpi=300)
    plt.close()

    pd.DataFrame(all_summary).to_csv(
        os.path.join(OUTPUT_DIR, 'BiLSTM_MHA_Summary.csv'), index=False, encoding='utf-8-sig'
    )
    logger.info(f"BiLSTM-MHA leakage-free forecasting complete. Results saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
