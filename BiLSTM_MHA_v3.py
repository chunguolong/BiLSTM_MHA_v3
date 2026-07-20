import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import matplotlib
matplotlib.use('Agg')
import sys, logging, time, warnings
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


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# ===================== Configuration Parameters =====================
# Resolve the base directory robustly — handles both script execution and interactive environments
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

INPUT_PATH = os.path.join(BASE_DIR, "master_dataset_2024_final.csv")

HORIZONS = [30, 60, 90]
SEQ_LENGTH = 30
RANDOM_SEED = 42
well_columns = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']

RUN_TIMESTAMP = time.strftime('%Y%m%d_%H%M')
OUTPUT_DIR = os.path.join(BASE_DIR, f'results_BiLSTM_MHA_v3_{HORIZONS[0]}d_{HORIZONS[1]}d_{HORIZONS[2]}d_{RUN_TIMESTAMP}')
LOG_FILE = os.path.join(OUTPUT_DIR, f'BiLSTM_MHA_v3_{HORIZONS[0]}d_{HORIZONS[1]}d_{HORIZONS[2]}d_{RUN_TIMESTAMP}_Log.log')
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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Device: {DEVICE}")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

all_metrics_collection = {h: {} for h in HORIZONS}


# ===================== Core Model (Dual Attention + Gate + Residual) =====================
class MultiBranch_BiLSTM_MHA_Model(nn.Module):
    """Temporal attention + Feature attention + Dynamic gate fusion + Residual connection + Multi-head output"""
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, n_horizons, dropout=0.2):
        super().__init__()
        H = hidden_dim
        H2 = hidden_dim * 2

        # Input projection
        self.input_proj = nn.Linear(input_dim, H)

        # BiLSTM (bidirectional)
        self.lstm = nn.LSTM(H, H, num_layers, bidirectional=True, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)

        # ---- Temporal Attention (Time MHA) ----
        self.time_mha = nn.MultiheadAttention(embed_dim=H2, num_heads=num_heads,
                                              batch_first=True, dropout=dropout)

        # ---- Feature Attention (Feature MHA) ----
        self.feat_in  = nn.Linear(SEQ_LENGTH, H)
        self.feat_mha = nn.MultiheadAttention(embed_dim=H, num_heads=num_heads,
                                              batch_first=True, dropout=dropout)
        self.feat_out = nn.Linear(H, SEQ_LENGTH)

        # ---- Dynamic Gate Fusion ----
        self.fusion_gate = nn.Sequential(
            nn.Linear(H2 * 2, H2), nn.ReLU(), nn.Linear(H2, 1), nn.Sigmoid()
        )

        # ---- Residual Connection + Layer Normalization ----
        self.norm = nn.LayerNorm(H2)
        self.dropout = nn.Dropout(dropout)

        # ---- Dynamic Multi-Head Output ----
        self.heads = nn.ModuleList([nn.Linear(H2, 1) for _ in range(n_horizons)])

    def forward(self, x, return_attn=False):
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)

        # ① Temporal attention: 30-day sequence attends to itself
        time_attn, time_weights = self.time_mha(lstm_out, lstm_out, lstm_out)
        # time_attn: [B, 30, H*2], time_weights: [B, 30, 30]

        # ② Feature attention: feature channels attend to each other
        feat_seq = lstm_out.transpose(1, 2)
        feat_seq = self.feat_in(feat_seq)
        feat_attn_c, feat_weights = self.feat_mha(feat_seq, feat_seq, feat_seq)
        # feat_attn_c: [B, H*2, H], feat_weights: [B, H*2, H*2]
        feat_attn = self.feat_out(feat_attn_c).transpose(1, 2)

        # ③ Dynamic gate fusion
        gate_input = torch.cat([time_attn.mean(dim=1), feat_attn.mean(dim=1)], dim=-1)
        gamma = self.fusion_gate(gate_input)
        fused = gamma.unsqueeze(-1) * time_attn + (1 - gamma.unsqueeze(-1)) * feat_attn

        # ④ Residual connection + LayerNorm
        encoded = self.norm(lstm_out + self.dropout(fused))

        # ⑤ Multi-head output: shared Dual Attention features, separate prediction heads for each horizon
        shared_feat = encoded[:, -1, :]
        outputs = [head(shared_feat) for head in self.heads]
        out = torch.cat(outputs, dim=1)

        if return_attn:
            return out, time_weights, feat_weights, gamma
        return out


# ===================== Early Stopping (Optuna Tuning Phase) =====================
class KGEarlyStopping:
    """Early stopping based on KGE metric with loss-explosion detection.

    Uses a tolerance band of 0.002 around the best KGE so that minor fluctuations
    do not trigger the patience counter. A loss spike (>1.5x best loss) fast-tracks
    the counter by +3 instead of +1 to exit unstable trials sooner.
    """
    def __init__(self, patience=20):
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
        elif val_kge > self.best_kge - 0.002:               # within tolerance band
            if val_kge > self.best_kge:                     # new best → save weights
                self.best_kge = val_kge
                self.best_loss = val_loss
                self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:                                               # significantly worse than best
            if val_loss > self.best_loss * 1.5:             # loss explosion → fast-track
                self.counter += 3
            else:
                self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True

    def restore(self, model):
        model.load_state_dict(self.best_state)


# ===================== Early Stopping (Final Training Phase) =====================
class KGEarlyStoppingFinal:
    """Early stopping for the final retraining phase with longer patience (default 30).

    Logic is identical to KGEarlyStopping but allows the final model more epochs
    to converge since it trains on the full (train+val) split.
    """
    def __init__(self, patience=30):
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
        model.load_state_dict(self.best_state)


# ===================== Utility Functions =====================
def calculate_metrics(actual, predicted):
    """Calculate standard regression metrics.

    Returns
    -------
    dict with keys: r2, nse, rmse, pbias, kge
    """
    actual, predicted = np.array(actual).flatten(), np.array(predicted).flatten()
    eps = 1e-8
    r2 = r2_score(actual, predicted)
    nse = 1 - (np.sum((actual - predicted)**2) / (np.sum((actual - np.mean(actual))**2) + eps))
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    pbias = 100 * (np.sum(actual - predicted) / (np.sum(actual) + eps))
    r = np.corrcoef(actual, predicted)[0, 1] if np.std(actual) > 0 else 0
    alpha = np.std(predicted) / (np.std(actual) + eps)   # variability ratio
    beta = np.mean(predicted) / (np.mean(actual) + eps)   # bias ratio
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return {'r2': r2, 'nse': nse, 'rmse': rmse, 'pbias': pbias, 'kge': kge}


def create_multistep_sequences(data_x, data_y, seq_len, horizons):
    """Build sliding-window sequences for direct multi-step forecasting.

    Each sample uses `seq_len` past timesteps of all features and predicts
    the target at each future horizon simultaneously.

    Parameters
    ----------
    data_x : np.ndarray, shape (T, F)
        Feature matrix.
    data_y : np.ndarray, shape (T, 1)
        Target variable (after scaling).
    seq_len : int
        Look-back window length.
    horizons : list of int
        Future offsets to predict (e.g., [30, 60, 90]).

    Returns
    -------
    X : np.ndarray, shape (N, seq_len, F)
    y : np.ndarray, shape (N, n_horizons)
    """
    X, y = [], []
    max_h = max(horizons)
    for i in range(seq_len, len(data_x) - max_h + 1):
        X.append(data_x[i-seq_len:i])
        y.append([data_y[i + h - 1][0] for h in horizons])
    return np.array(X), np.array(y)


# ===================== Main Modeling Pipeline =====================
def main():
    if not os.path.exists(INPUT_PATH):
        logger.error(f"Dataset not found: {INPUT_PATH}")
        return

    logger.info(f"Loading data, starting BiLSTM-MHA direct multi-step forecasting (H={HORIZONS})...")
    full_df = pd.read_csv(INPUT_PATH, parse_dates=['Date'])

    # --- Temporal feature engineering ---
    full_df['month_sin'] = np.sin(2 * np.pi * full_df['Date'].dt.month / 12)
    full_df['month_cos'] = np.cos(2 * np.pi * full_df['Date'].dt.month / 12)
    full_df['prcp_7d_cum'] = full_df['PRCP'].rolling(window=7, min_periods=1).sum().fillna(0)

    temporal_cols = ['month_sin', 'month_cos', 'PRCP', 'TMAX', 'TMIN', 'TAVG', 'prcp_7d_cum',
                     'Potential_Water_Deficit', 'Deficit_diff', 'NDVI', 'NDVI_16d_trend', 'PDSI', 'PDSI_diff',
                     'SoilMoi00_10cm_tavg', 'SoilMoi10_40cm_tavg', 'SoilMoi40_100cm_tavg',
                     'SoilMoi00_10cm_diff', 'SoilMoi40_100cm_diff', 'Evapotranspiration_mm_day']

    all_summary = []

    for well_idx, well in enumerate(well_columns):
        logger.info(f"\n{'='*20} Processing Well [{well_idx+1}/4]: {well} (BiLSTM-MHA Direct H={HORIZONS}) {'='*20}")

        try:
            well_df = full_df[['Date', well] + temporal_cols].copy()
            well_df['diff'] = well_df[well].diff().fillna(0)
            # Rolling trend: +1 if rising over 7-day window, -1 otherwise
            well_df['trend'] = well_df[well].rolling(7).apply(
                lambda x: 1 if x.iloc[-1] > x.iloc[0] else -1
            ).fillna(0)

            # Lagged target features
            LAG_DAYS = [1, 7, 30]
            for lag in LAG_DAYS:
                well_df[f'{well}_lag_{lag}d'] = well_df[well].shift(lag)
            well_df[f'{well}_roll_mean_7d'] = well_df[well].rolling(7, min_periods=1).mean()
            lag_cols = [f'{well}_lag_{lag}d' for lag in LAG_DAYS] + [f'{well}_roll_mean_7d']
            for col in lag_cols:
                well_df[col] = well_df[col].bfill().ffill().fillna(0)

            feature_cols = [well, 'diff', 'trend'] + lag_cols + temporal_cols
            scaler_x, scaler_y = MinMaxScaler(), MinMaxScaler()

            x_scaled = scaler_x.fit_transform(well_df[feature_cols].values)
            y_scaled = scaler_y.fit_transform(well_df[[well]].values)

            X_seq, y_seq = create_multistep_sequences(x_scaled, y_scaled, SEQ_LENGTH, HORIZONS)

            # Train / validation / test split (chronological — no shuffle)
            split = int(len(X_seq) * 0.8)
            val_split = int(split * 0.8)

            X_train_opt = torch.FloatTensor(X_seq[:val_split]).to(DEVICE)
            y_train_opt = torch.FloatTensor(y_seq[:val_split]).to(DEVICE)
            X_val_opt = torch.FloatTensor(X_seq[val_split:split]).to(DEVICE)
            y_val_opt = torch.FloatTensor(y_seq[val_split:split]).to(DEVICE)

            X_train_full = torch.FloatTensor(X_seq[:split]).to(DEVICE)
            y_train_full = torch.FloatTensor(y_seq[:split]).to(DEVICE)
            X_test = torch.FloatTensor(X_seq[split:]).to(DEVICE)
            y_test_numpy = y_seq[split:]

            # Align date arrays for plotting
            base_dates_test = full_df['Date'].values[SEQ_LENGTH - 1 : SEQ_LENGTH - 1 + len(X_seq)][split:]
            target_dates_test = {
                h: full_df['Date'].values[SEQ_LENGTH + h - 1 : SEQ_LENGTH + h - 1 + len(X_seq)][split:]
                for h in HORIZONS
            }

            # ===================== Optuna Hyperparameter Search =====================
            trial_counter = [0]
            def objective(trial):
                trial_counter[0] += 1
                t_id = trial_counter[0]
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
                        len(feature_cols), hidden_dim, num_layers, num_heads, len(HORIZONS), dropout).to(DEVICE)
                    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                    criterion = nn.SmoothL1Loss()
                    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode='min', factor=0.5, patience=10)

                    train_loader_opt = DataLoader(
                        TensorDataset(X_train_opt, y_train_opt), batch_size=batch_size, shuffle=True)
                    val_loader = DataLoader(
                        TensorDataset(X_val_opt, y_val_opt), batch_size=batch_size * 2, shuffle=False)
                    early_stop = KGEarlyStopping(patience=25)

                    for epoch in range(100):
                        model.train()
                        train_losses = []
                        for bx, by in train_loader_opt:
                            optimizer.zero_grad()
                            pred = model(bx)
                            loss = criterion(pred, by)
                            loss.backward()
                            optimizer.step()
                            train_losses.append(loss.item())

                        model.eval()
                        val_preds_list, val_actual_list = [], []
                        with torch.no_grad():
                            for vx, vy in val_loader:
                                vp = model(vx)
                                val_preds_list.append(vp.cpu())
                                val_actual_list.append(vy.cpu())
                            val_preds = torch.cat(val_preds_list, dim=0)
                            val_actual = torch.cat(val_actual_list, dim=0)
                            val_loss = criterion(val_preds, val_actual).item()
                            val_preds_np = val_preds.numpy()
                            val_actual_np = val_actual.numpy()
                            val_kge = calculate_metrics(val_actual_np, val_preds_np)['kge']
                        scheduler.step(val_loss)
                        early_stop(val_kge, val_loss, model)
                        if early_stop.early_stop:
                            break

                    early_stop.restore(model)
                    model.eval()
                    with torch.no_grad():
                        train_preds_full = model(X_train_opt)
                        train_preds_np = train_preds_full.cpu().numpy()
                        train_actual_np = y_train_opt.cpu().numpy()
                        train_kge = calculate_metrics(train_actual_np, train_preds_np)['kge']
                    # Overfitting penalty: penalize trials where train KGE far exceeds val KGE
                    gap = max(0.0, train_kge - early_stop.best_kge - 0.05)
                    score = early_stop.best_kge - 0.5 * gap
                    logger.info(f"  [{well}] Trial {t_id:02d}/50 | hdim={hidden_dim} layers={num_layers} "
                                f"heads={num_heads} lr={lr:.6f} bs={batch_size} | "
                                f"ValKGE={early_stop.best_kge:.4f} TrainKGE={train_kge:.4f} Gap={gap:.4f} "
                                f"Score={score:.4f} Epochs={early_stop.counter+1}")
                    del model, optimizer, scheduler, train_loader_opt, val_loader
                    torch.cuda.empty_cache()
                    return -score   # Optuna minimizes → return negative score
                except torch.cuda.OutOfMemoryError:
                    logger.warning(f"  [{well}] Trial {t_id:02d}/50 OOM (hdim={hidden_dim}, layers={num_layers}, heads={num_heads}), skipping...")
                    torch.cuda.empty_cache()
                    return 2.0
                except Exception as e_trial:
                    logger.warning(f"  [{well}] Trial {t_id:02d}/50 error (hdim={hidden_dim}, layers={num_layers}, heads={num_heads}): {e_trial}")
                    torch.cuda.empty_cache()
                    return 2.0

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            optuna_storage = f'sqlite:///{OUTPUT_DIR}/optuna_{well}.db'
            study = optuna.create_study(
                direction='minimize',
                sampler=TPESampler(seed=RANDOM_SEED),
                pruner=MedianPruner(n_startup_trials=15, n_warmup_steps=10),
                storage=optuna_storage,
                study_name=f'{well}_v3',
                load_if_exists=True
            )
            n_remaining = 50 - len(study.trials)
            logger.info(f"[{well}] v3 deep search (n_trials=50, completed={len(study.trials)}, remaining={n_remaining}, KGE+overfitting penalty)...")
            if n_remaining > 0:
                study.optimize(objective, n_trials=n_remaining)

            best_params = study.best_params
            best_params['epochs'] = 150
            logger.info(f"[{well}] Search complete! Best params: {best_params}")

            # ===================== Final Training (train+val → test) =====================
            final_model = MultiBranch_BiLSTM_MHA_Model(
                len(feature_cols), best_params['hidden_dim'], best_params['num_layers'],
                best_params['num_heads'], len(HORIZONS), best_params['dropout']
            ).to(DEVICE)

            final_optimizer = optim.Adam(final_model.parameters(), lr=best_params['learning_rate'],
                                         weight_decay=best_params['weight_decay'])
            final_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                final_optimizer, mode='min', factor=0.5, patience=15)
            final_train_loader = DataLoader(
                TensorDataset(X_train_full, y_train_full), batch_size=best_params['batch_size'], shuffle=True)
            final_early_stop = KGEarlyStoppingFinal(patience=35)

            for epoch in range(best_params['epochs']):
                final_model.train()
                epoch_loss = 0.0
                for bx, by in final_train_loader:
                    final_optimizer.zero_grad()
                    loss = nn.SmoothL1Loss()(final_model(bx), by)
                    loss.backward()
                    final_optimizer.step()
                    epoch_loss += loss.item()

                final_model.eval()
                with torch.no_grad():
                    val_preds = final_model(X_val_opt)
                    val_loss = nn.SmoothL1Loss()(val_preds, y_val_opt).item()
                    val_preds_np = val_preds.cpu().numpy()
                    val_actual_np = y_val_opt.cpu().numpy()
                    val_kge = calculate_metrics(val_actual_np, val_preds_np)['kge']
                final_scheduler.step(val_loss)
                final_early_stop(val_kge, val_loss, final_model)

                if (epoch + 1) % 30 == 0 or (epoch + 1) == best_params['epochs'] or final_early_stop.early_stop:
                    logger.info(f"   [{well}]: Epoch {epoch+1:03d} | Train Loss: {epoch_loss/len(final_train_loader):.6f} | Val KGE: {val_kge:.4f} | Val Loss: {val_loss:.6f}")
                if final_early_stop.early_stop:
                    logger.info(f"   [{well}]: Early stop at epoch {epoch+1}")
                    break

            final_early_stop.restore(final_model)
            final_model.eval()

            with torch.no_grad():
                test_preds_scaled = final_model(X_test).cpu().numpy()

            # Inverse-transform predictions and actuals
            test_preds, test_actuals = np.zeros_like(test_preds_scaled), np.zeros_like(y_test_numpy)
            for j in range(len(HORIZONS)):
                test_preds[:, j] = scaler_y.inverse_transform(test_preds_scaled[:, j].reshape(-1, 1)).flatten()
                test_actuals[:, j] = scaler_y.inverse_transform(y_test_numpy[:, j].reshape(-1, 1)).flatten()

            # --- Collect metrics ---
            res_dict = {'Well': well, 'Params': str(best_params)}
            for j, h in enumerate(HORIZONS):
                m = calculate_metrics(test_actuals[:, j], test_preds[:, j])
                res_dict[f'T{h}_R2'] = m['r2']; res_dict[f'T{h}_KGE'] = m['kge']
                res_dict[f'T{h}_NSE'] = m['nse']; res_dict[f'T{h}_RMSE'] = m['rmse']
                all_metrics_collection[h][well] = m
                logger.info(f"   >> [{well}] T+{h:2d}: R2={m['r2']:.4f}  KGE={m['kge']:.4f}  RMSE={m['rmse']:.4f}")
            all_summary.append(res_dict)

            # ==================== Attention Weight Visualization ====================
            logger.info(f"   >> [{well}]: Extracting attention weights...")
            final_model.eval()
            with torch.no_grad():
                _, time_w, feat_w, gamma_vals = final_model(X_test[:512], return_attn=True)

                # Temporal attention heatmap
                mean_time_attn = time_w.mean(dim=0).cpu().numpy()
                v_flat = mean_time_attn.flatten()
                v_sorted = np.sort(v_flat)
                vmax = v_sorted[int(len(v_sorted) * 0.95)]
                vmin = 1.0 / 30.0
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(mean_time_attn, cmap='YlGnBu', ax=ax,
                            vmin=vmin, vmax=vmax,
                            xticklabels=range(1, 31), yticklabels=range(1, 31))
                ax.set_title(f'[{well}] Time Attention (Dual-Attn MHA v3)  vmax={vmax:.3f}', fontsize=14, fontweight='bold')
                ax.set_xlabel('Key Time Step'); ax.set_ylabel('Query Time Step')
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, f'Attention_Time_{well}.tif'), dpi=300)
                plt.close()

                # Feature attention heatmap
                mean_feat_w = feat_w.mean(dim=0).cpu().numpy()
                n_display = min(64, mean_feat_w.shape[0])
                sub = mean_feat_w[:n_display, :n_display]
                f_flat = sub.flatten()
                f_sorted = np.sort(f_flat)
                f_vmax = f_sorted[int(len(f_sorted) * 0.95)]
                f_vmin = 1.0 / n_display
                fig, ax = plt.subplots(figsize=(12, 10))
                sns.heatmap(sub, cmap='YlOrRd', ax=ax,
                            vmin=f_vmin, vmax=f_vmax)
                ax.set_title(f'[{well}] Feature Attention (Dual-Attn MHA v3)  vmax={f_vmax:.3f}', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, f'Attention_Feature_{well}.tif'), dpi=300)
                plt.close()

                # Gate gamma distribution
                gamma_np = gamma_vals.cpu().numpy().flatten()
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.hist(gamma_np, bins=30, color='#5470c6', edgecolor='white', alpha=0.8)
                ax.axvline(0.5, color='red', linestyle='--', label='Balance (γ=0.5)')
                ax.set_title(f'[{well}] Gate Gamma Distribution (mean={gamma_np.mean():.3f})', fontsize=14, fontweight='bold')
                ax.set_xlabel('Gamma (γ→1 = Temporal, γ→0 = Feature)'); ax.set_ylabel('Count')
                ax.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_DIR, f'Gate_Gamma_{well}.tif'), dpi=300)
                plt.close()

                # ==================== Save Attention Weight Raw Data ====================
                time_w_np = time_w.cpu().numpy()
                feat_w_np = feat_w.cpu().numpy()
                attn_npz_path = os.path.join(OUTPUT_DIR, f'Attention_Weights_{well}.npz')
                np.savez_compressed(attn_npz_path,
                    time_weights=time_w_np,
                    feat_weights=feat_w_np,
                    gamma_vals=gamma_np,
                    time_attn_mean=mean_time_attn,
                    feat_attn_mean=mean_feat_w,
                    time_vmax=vmax, time_vmin=vmin,
                    feat_vmax=f_vmax, feat_vmin=f_vmin,
                    hidden_dim=best_params['hidden_dim'])
                logger.info(f"   >>   Saved attention weights: {attn_npz_path}")

            # ==================== SHAP Analysis (per horizon) ====================
            logger.info(f"   >> [{well}]: SHAP analysis (3 horizons)...")
            torch.backends.cudnn.enabled = False   # disable cuDNN for deterministic SHAP gradients
            n_bg = min(300, X_test.shape[0] // 2)
            ts = X_test[n_bg:n_bg + 200].clone().detach()
            ts_flat = ts.reshape(ts.shape[0], -1)
            ts_np = ts_flat.cpu().numpy()

            feature_names_agg = np.array(feature_cols)
            ts_agg = ts.mean(dim=1).cpu().numpy()   # average over timesteps for bar/beeswarm

            for head_idx, h in enumerate(HORIZONS):
                try:
                    bg_h = X_test[:n_bg].clone().detach().requires_grad_(True)

                    class SHAPWrapper(nn.Module):
                        """Wrapper to expose a single horizon head for SHAP GradientExplainer."""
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
                            raise RuntimeError("SHAP returned empty list")
                        sv_2d = sv_raw[0]
                    else:
                        sv_2d = sv_raw
                    sv_2d = np.squeeze(sv_2d)

                    # Reshape: (samples, seq_len * features) → (samples, seq_len, features)
                    sv_3d = sv_2d.reshape(sv_2d.shape[0], SEQ_LENGTH, len(feature_cols))
                    sv_feat = sv_3d.sum(axis=1)   # aggregate SHAP over time dimension per feature

                    npz_path = os.path.join(OUTPUT_DIR, f'SHAP_Values_T{h}_{well}.npz')
                    np.savez_compressed(npz_path,
                        sv_2d=sv_2d,
                        sv_3d=sv_3d,
                        sv_feat=sv_feat,
                        feature_cols=feature_cols,
                        ts_np=ts_np,
                        ts_agg=ts_agg)
                    logger.info(f"   >>   Saved SHAP values: {npz_path}")

                    # SHAP beeswarm plot
                    shap.summary_plot(sv_feat, ts_agg, feature_names=feature_names_agg,
                                      max_display=10, show=False)
                    plt.gca().set_title(f'[{well}] SHAP Beeswarm T+{h}', fontsize=16, fontweight='bold', pad=20)
                    plt.tight_layout()
                    plt.savefig(os.path.join(OUTPUT_DIR, f'SHAP_Beeswarm_T{h}_{well}.tif'), dpi=300, bbox_inches='tight')
                    plt.close()

                    # SHAP bar plot (feature importance)
                    shap.summary_plot(sv_feat, ts_agg, feature_names=feature_names_agg,
                                      plot_type='bar', max_display=10, show=False)
                    plt.gca().set_title(f'[{well}] SHAP Importance T+{h}', fontsize=16, fontweight='bold', pad=20)
                    plt.tight_layout()
                    plt.savefig(os.path.join(OUTPUT_DIR, f'SHAP_Bar_T{h}_{well}.tif'), dpi=300, bbox_inches='tight')
                    plt.close()

                    # SHAP spatiotemporal heatmap
                    shap_time_feat = np.mean(np.abs(sv_3d), axis=0).T
                    fig, ax = plt.subplots(figsize=(14, 10))
                    sns.heatmap(shap_time_feat, cmap='magma_r',
                                xticklabels=[f't-{30 - t}' for t in range(SEQ_LENGTH)],
                                yticklabels=feature_cols,
                                cbar_kws={'label': '|SHAP|'}, ax=ax)
                    ax.set_title(f'[{well}] SHAP Spatiotemporal T+{h}', fontsize=16, fontweight='bold', pad=15)
                    plt.tight_layout()
                    plt.savefig(os.path.join(OUTPUT_DIR, f'SHAP_Heatmap_T{h}_{well}.tif'), dpi=300)
                    plt.close()

                    # Log top-10 features by mean |SHAP|
                    sv_feat_agg = np.abs(sv_feat).mean(axis=0)
                    top_idx = np.argsort(sv_feat_agg)[-10:]
                    logger.info(f"   >>   T+{h} Top-10: {[feature_cols[i] for i in top_idx[::-1]]}")

                    del sm, explainer, bg_h
                    torch.cuda.empty_cache()

                except Exception as e:
                    import traceback
                    logger.warning(f"   >> [{well}]: SHAP T+{h} failed ({e})")
                    logger.debug(traceback.format_exc())

            logger.info(f"   >> [{well}]: SHAP complete")
            torch.backends.cudnn.enabled = True

            # ==================== Save Predictions & Diagnostic Plots ====================
            pred_df = pd.DataFrame({'Forecast_Base_Date': base_dates_test})
            for j, h in enumerate(HORIZONS):
                pred_df[f'Actual_T{h}'] = test_actuals[:, j]
                pred_df[f'Predicted_T{h}'] = test_preds[:, j]
            pred_df.to_csv(os.path.join(OUTPUT_DIR, f'Predictions_MHA_{well}.csv'), index=False)

            # Time-series plot (observed vs. predicted)
            n_h = len(HORIZONS)
            fig, axes = plt.subplots(n_h, 1, figsize=(15, 5*n_h))
            if n_h == 1: axes = [axes]
            for j, h in enumerate(HORIZONS):
                axes[j].plot(target_dates_test[h], test_actuals[:, j], label='Observed', color='#00008B', alpha=0.7)
                axes[j].plot(target_dates_test[h], test_preds[:, j], label='BiLSTM-MHA Direct', color='#B22222', linestyle='--')
                axes[j].set_title(f'BiLSTM-MHA Direct Forecast: {well} (Horizon T+{h})', fontsize=14, fontweight='bold')
                axes[j].set_ylabel('Water Level (m)', fontsize=12)
                axes[j].legend(fontsize=10); axes[j].grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f'Test_Plot_MHA_{well}.tif'), dpi=300)
            plt.close()

            # Residual distribution plot
            fig, axes = plt.subplots(1, n_h, figsize=(6*n_h, 5))
            if n_h == 1: axes = [axes]
            for j, h in enumerate(HORIZONS):
                res = test_actuals[:, j] - test_preds[:, j]
                sns.histplot(res, kde=True, ax=axes[j], color='#4682B4', stat='density')
                axes[j].axvline(0, color='red', linestyle='--')
                axes[j].set_title(f'T+{h} Residuals', fontsize=12, fontweight='bold')
                axes[j].set_xlabel('Error (m)', fontsize=10)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f'Residuals_MHA_{well}.tif'), dpi=300)
            plt.close()

        except Exception as e:
            import traceback
            logger.error(f"   [FATAL] {well} failed: {e}")
            logger.error(traceback.format_exc())
            torch.backends.cudnn.enabled = True
            torch.cuda.empty_cache()
            continue

    # ==================== Aggregate Metric Comparison (All Wells) ====================
    metrics_list = ['r2', 'kge', 'nse', 'rmse']
    metrics_labels = ['R²', 'KGE', 'NSE', 'RMSE']
    colors = ['#5470c6', '#91cc75', '#fac858', '#ee6666']

    for h in HORIZONS:
        fig, ax = plt.subplots(figsize=(12, 7), dpi=600)
        x = np.arange(len(metrics_list)); width = 0.2
        for i, well in enumerate(well_columns):
            values = [all_metrics_collection[h][well][m] for m in metrics_list]
            offset = (i - len(well_columns)/2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=well, color=colors[i], edgecolor='white', linewidth=0.5)
            for bar in bars:
                yval = bar.get_height()
                y_pos = yval + 0.01 if yval > 0 else yval - 0.05
                ax.text(bar.get_x() + bar.get_width()/2, y_pos, f'{yval:.3f}', ha='center', va='bottom', fontsize=10)
        ax.set_xticks(x); ax.set_xticklabels(metrics_labels, fontsize=14, fontweight='bold')
        ax.set_title(f'BiLSTM-MHA Direct: T+{h} Metrics Comparison', fontsize=18, fontweight='bold')
        ax.set_ylabel('Metric Value'); ax.legend(title='Well', loc='center left', bbox_to_anchor=(1, 0.5))
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f'Metric_Comparison_T{h}.tif'), format='tiff', dpi=600)
        plt.close()

    # Metric-vs-horizon trend plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, metric, label in zip(axes, ['r2', 'kge', 'rmse'], ['R²', 'KGE', 'RMSE']):
        for well in well_columns:
            values = [all_metrics_collection[h][well][metric] for h in HORIZONS]
            ax.plot(HORIZONS, values, 'o-', label=well, markersize=6, linewidth=1.5)
        ax.set_xlabel('Horizon (day)'); ax.set_ylabel(label)
        ax.set_title(f'{label} vs Horizon'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'Error_vs_Horizon.tif'), dpi=300)
    plt.close()

    pd.DataFrame(all_summary).to_csv(os.path.join(OUTPUT_DIR, 'BiLSTM_MHA_Summary.csv'), index=False, encoding='utf-8-sig')
    logger.info(f"BiLSTM-MHA Direct forecasting complete! Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
