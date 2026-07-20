# BiLSTM_MHA_v3
# BiLSTM-MHA: Groundwater Level Multi-Horizon Forecasting

**Dual-Attention BiLSTM with Multi-Head Attention and Dynamic Gate Fusion for direct multi-step groundwater level prediction.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](./LICENSE)

---

## Overview

This repository contains the official implementation of the **BiLSTM-MHA v3** model — a deep learning architecture designed for **direct multi-horizon groundwater level forecasting** (T+30, T+60, T+90 days). The model was developed for the Madison County groundwater monitoring well network and uses climatic, hydrological, and remote-sensing drivers to predict water-table elevations.

### Key Innovations

| Component | Description |
|-----------|-------------|
| **Temporal Attention (MHA)** | Captures long-range dependencies across the 30-day look-back window — which past days matter most for future predictions |
| **Feature Attention (MHA)** | Learns inter-feature relationships — how climatic variables (precipitation, temperature, NDVI, soil moisture, etc.) interact across feature channels |
| **Dynamic Gate Fusion** | A learned gating mechanism (γ) that adaptively blends temporal and feature attention streams per sample, rather than using a fixed weighted sum |
| **Residual Connection + LayerNorm** | Stabilizes training and preserves the raw BiLSTM signal through the attention stack |
| **Direct Multi-Head Output** | Three independent prediction heads share the same dual-attention encoding but specialize to T+30, T+60, and T+90 horizons |
| **Optuna Hyperparameter Optimization** | Bayesian search (TPE sampler) over 7 hyperparameters with KGE-based early stopping and overfitting penalty |
| **SHAP Explainability** | GradientExplainer SHAP values per horizon, including spatiotemporal heatmaps (feature × timestep) |

### Architecture Diagram

```
Input: [B, 30 days, F features]
        │
        ▼
  Input Projection (Linear: F → H)
        │
        ▼
  BiLSTM (bidirectional, H → 2H)
        │
        ├──────────────────┐
        ▼                  ▼
  Temporal MHA        Feature MHA
  (30×30 attn)        (channel attn)
        │                  │
        └──────┬───────────┘
               ▼
       Dynamic Gate Fusion (γ)
               │
               ▼
     Residual + LayerNorm
               │
               ▼
    ┌──────────┼──────────┐
    ▼          ▼          ▼
  Head T+30  Head T+60  Head T+90
```

---

## Repository Structure

```
.
├── BiLSTM_MHA_v3.py                    # Main model training and evaluation script
├── master_dataset_2024_final.csv       # Input dataset (not included — see Data Availability)
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
└── results_BiLSTM_MHA_v3_*/           # Output directory (auto-generated per run)
    ├── BiLSTM_MHA_Summary.csv          # Metrics summary for all wells
    ├── Predictions_MHA_*.csv           # Per-well predictions (actual vs. predicted)
    ├── Attention_Time_*.tif            # Temporal attention heatmaps
    ├── Attention_Feature_*.tif         # Feature attention heatmaps
    ├── Gate_Gamma_*.tif                # Fusion gate weight distributions
    ├── Attention_Weights_*.npz         # Raw attention weight arrays
    ├── SHAP_Beeswarm_T*.tif            # SHAP beeswarm plots per horizon
    ├── SHAP_Bar_T*.tif                 # SHAP feature importance bar charts
    ├── SHAP_Heatmap_T*.tif             # SHAP spatiotemporal heatmaps
    ├── SHAP_Values_T*.npz              # Raw SHAP value arrays
    ├── Test_Plot_MHA_*.tif             # Observed vs. predicted time series
    ├── Residuals_MHA_*.tif             # Residual distribution plots
    ├── Metric_Comparison_T*.tif        # Cross-well metric comparison
    └── Error_vs_Horizon.tif            # Metric degradation vs. forecast horizon
    └── optuna_*.db                     # Optuna study database
```

---

## Requirements

### Hardware
- **GPU**: NVIDIA GPU with ≥8 GB VRAM recommended (tested on RTX 3060 / RTX 4090)
- **CPU-only**: Supported but training will be significantly slower; reduce `n_trials` to 10–15

### Software Dependencies

```
Python ≥ 3.8
PyTorch ≥ 2.0
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | ≥2.0 | Deep learning framework |
| `numpy` | ≥1.22 | Numerical computation |
| `pandas` | ≥1.5 | Data loading and manipulation |
| `scikit-learn` | ≥1.2 | Preprocessing (MinMaxScaler), metrics |
| `matplotlib` | ≥3.6 | Plotting |
| `seaborn` | ≥0.12 | Heatmaps and statistical plots |
| `optuna` | ≥3.2 | Hyperparameter optimization |
| `shap` | ≥0.42 | Model interpretability (SHAP) |

---

## Dataset

The model expects a CSV file named `master_dataset_2024_final.csv` with the following structure:

- **`Date`**: Date column (YYYY-MM-DD format)
- **Well columns**: `Ma-sdw_525`, `Ma-sdw_526`, `Ma-sdw_527`, `Ma-sdw_537` — groundwater level (m) at four monitoring wells
- **Climatic variables**: `PRCP`, `TMAX`, `TMIN`, `TAVG`, `PDSI`, `PDSI_diff`
- **Remote sensing**: `NDVI`, `NDVI_16d_trend`
- **Soil moisture**: `SoilMoi00_10cm_tavg`, `SoilMoi10_40cm_tavg`, `SoilMoi40_100cm_tavg`, `SoilMoi00_10cm_diff`, `SoilMoi40_100cm_diff`
- **Derived variables**: `Potential_Water_Deficit`, `Deficit_diff`, `Evapotranspiration_mm_day`

### Data Availability

Groundwater level data for Madison County wells (Ma-sdw-525 through Ma-sdw-537) can be obtained from the **USGS National Water Information System** (https://waterdata.usgs.gov/nwis). Climatic data are available from **NOAA** (https://www.ncdc.noaa.gov/) and **Climate Engine** (https://www.climateengine.org/).

---

## Usage

### Quick Start

```bash
# Clone the repository
git clone https://github.com/<your-username>/groundwater-bilstm-mha.git
cd groundwater-bilstm-mha

# Install dependencies
pip install -r requirements.txt

# Ensure master_dataset_2024_final.csv is in the project root, then run:
python BiLSTM_MHA_v3.py
```

### Configuration

Edit the following variables at the top of `BiLSTM_MHA_v3.py` to customize the run:

```python
HORIZONS = [30, 60, 90]       # Forecast horizons (days)
SEQ_LENGTH = 30               # Look-back window (days)
RANDOM_SEED = 42              # Random seed for reproducibility
well_columns = ['Ma-sdw_525', 'Ma-sdw_526', 'Ma-sdw_527', 'Ma-sdw_537']
```

### Output

All results are saved to `results_BiLSTM_MHA_v3_30d_60d_90d_<timestamp>/`. The directory contains:

1. **`BiLSTM_MHA_Summary.csv`** — Metrics for all wells and horizons
2. **`Predictions_MHA_<well>.csv`** — Timestamped actual vs. predicted values
3. **Diagnostic plots** — Attention heatmaps, SHAP analysis, residual distributions
4. **Raw arrays** — `.npz` files with attention weights and SHAP values for custom visualization

### Expected Runtime

| Phase | GPU (RTX 3060) | CPU |
|-------|----------------|-----|
| Optuna search (50 trials × 4 wells) | ~2–4 hours | ~12–24 hours |
| Final training (4 wells) | ~15–30 minutes | ~1–2 hours |
| SHAP analysis | ~30–60 minutes | ~3–6 hours |

---

## Model Details

### Hyperparameter Search Space

| Parameter | Range | Sampler |
|-----------|-------|---------|
| `hidden_dim` | {64, 128} | Categorical |
| `num_layers` | [1, 3] | Integer |
| `num_heads` | {2, 4, 8} | Categorical |
| `learning_rate` | [3×10⁻⁴, 5×10⁻³] | Log-uniform |
| `batch_size` | {32, 64, 128} | Categorical |
| `dropout` | [0.15, 0.45] | Uniform |
| `weight_decay` | [5×10⁻⁵, 5×10⁻³] | Log-uniform |

### Objective Function

The Optuna objective minimizes:

$$\text{score} = -\left(\text{KGE}_{\text{val}} - 0.5 \times \max(0, \text{KGE}_{\text{train}} - \text{KGE}_{\text{val}} - 0.05)\right)$$

The penalty term discourages overfitting: models whose training KGE exceeds validation KGE by more than 0.05 are penalized proportionally.

### Early Stopping

Two early stopping classes control training:
- **`KGEarlyStopping`** (patience=25): Used during Optuna trials; fast-tracks stopping (+3 counter) when validation loss spikes beyond 1.5× best loss
- **`KGEarlyStoppingFinal`** (patience=35): Used during final retraining with longer patience for convergence

### Evaluation Metrics

All five standard hydrological model evaluation metrics are computed:

| Metric | Formula | Range | Target |
|--------|---------|-------|--------|
| **R²** | Coefficient of determination | (−∞, 1] | → 1 |
| **KGE** | Kling-Gupta Efficiency | (−∞, 1] | → 1 |
| **NSE** | Nash-Sutcliffe Efficiency | (−∞, 1] | → 1 |
| **RMSE** | Root Mean Square Error | [0, ∞) | → 0 |
| **PBIAS** | Percent Bias | (−∞, ∞) | → 0 |

---

## Results Reproduction

To exactly reproduce the paper's results:

1. Obtain the dataset as described in the **Data Availability** section
2. Place `master_dataset_2024_final.csv` in the project root
3. Run with the same random seed:

```bash
python BiLSTM_MHA_v3.py
```

The `RANDOM_SEED = 42` ensures reproducible weight initialization, data splits, and Optuna sampling.

**Note**: GPU-level determinism requires additional settings (`torch.use_deterministic_algorithms(True)`) which are disabled by default for performance. Results may vary slightly (±0.001 in R²/KGE) across GPU architectures.

---

## Code Availability

| Item | Details |
|------|---------|
| **Code name** | BiLSTM-MHA v3 — Groundwater Multi-Horizon Forecasting |
| **Contact** | [Your Name] / [Your Email] |
| **Hardware requirements** | NVIDIA GPU with ≥8 GB VRAM, 32 GB RAM |
| **Program language** | Python 3.8+ |
| **Software required** | PyTorch ≥2.0, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Optuna, SHAP |
| **Program size** | ~680 lines of Python; ~22 KB |
| **Repository** | https://github.com/<your-username>/groundwater-bilstm-mha |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{<key>,
  title   = {Groundwater Level Multi-Horizon Forecasting Using a Dual-Attention BiLSTM-MHA Model},
  author  = {<authors>},
  journal = {Computers & Geosciences},
  year    = {2025},
  doi     = {<doi>}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](./LICENSE) file for details.

---

## Contact

For questions regarding the code or paper, please contact:
- **Email**: [your.email@institution.edu]
- **GitHub Issues**: https://github.com/<your-username>/groundwater-bilstm-mha/issues
