# BiLSTM-MHA: Dual Multi-Head Attention BiLSTM Network for Multi-Horizon Groundwater Level Forecasting

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch 2.4.1](https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation and reproducible workflow for the manuscript:

> **A Dual Multi-Head Attention BiLSTM Network for Groundwater Level Forecasting in the Sand and Gravel Aquifer, USA**  
> Haibo Chu, Guolong Chun  
> *Computers & Geosciences* (Manuscript ID: `CAGEO-D-26-01287R1`)

---

## Overview

`BiLSTM-MHA` is an end-to-end deep learning architecture for simultaneous multi-horizon groundwater level forecasting ($T+30$, $T+60$, and $T+90$ days) in the Barnstable unconfined sand and gravel aquifer (Cape Cod, Massachusetts, USA; 2005–2024 daily records across four USGS monitoring wells: `Ma-sdw_525`, `Ma-sdw_526`, `Ma-sdw_527`, and `Ma-sdw_537`).

Key components of the framework include:
1. **Leakage-Free Preprocessing & Imputation Pipeline**: Strict chronological partitioning (`64%` training through `2017-10-30`, `16%` validation through `2021-01-06`, and `20%` held-out testing through `2024-12-31`) prior to all missing-value reconstruction and feature scaling, using segment-wise cubic spline interpolation for short gaps ($\le 7$ days) and a training-only `BayesianRidge` `IterativeImputer` for long gaps ($> 7$ days).
2. **Dual Multi-Head Attention with Gated Fusion**: Parallel Temporal Multi-Head Attention (`Time MHA`) over the 30-day look-back window and Feature Multi-Head Attention (`Feature MHA`) over latent BiLSTM channels, combined via a learnable scalar gate ($\gamma$) and residual layer normalisation.
3. **Decoupled Multi-Branch Output Head**: Dedicated linear forecasting heads for $T+30$, $T+60$, and $T+90$ within a single forward pass, eliminating recursive error compounding.
4. **Comprehensive Benchmarking, Statistical Testing & Interpretability**: Evaluation across 10 independent random seeds (`[42, 1, 2, 3, 4, 5, 6, 7, 8, 9]`) against 9 competing models (`TFT`, `TCN`, `Attention-LSTM`, `CNN-LSTM-Attention`, `LSTM`, `BiLSTM`, `Random Forest`, `XGBoost`, and `Transformer`), Diebold–Mariano and Wilcoxon signed-rank tests, controlled output-strategy and structural ablations (`seed = 42`), VIF collinearity diagnostics, grouped SHAP attributions, and $T+90$ permutation importance.

---

## Repository Structure

```text
BiLSTM_MHA_v3/
├── data_preprocess.py          # Leakage-free imputation, causal feature engineering & hold-out reconstruction evaluation
├── BiLSTM_MHA_v3.py            # Main BiLSTM-MHA Optuna tuning, training, dual-attention & SHAP pipeline
├── multi_seed_training.py      # 10-seed benchmark evaluation across all 10 models
├── dm_wilcoxon_test.py         # Diebold–Mariano (DM) and Wilcoxon signed-rank significance tests
├── ablation.py                 # Controlled output-strategy (2x3) and structural-module ablations (seed = 42)
├── vif_grouped_shap.py         # Variance Inflation Factor (VIF) diagnostics & group-level SHAP aggregation
├── gamma_permutation.py        # Gating coefficient (gamma) regime analysis & T+90 permutation importance (NSE drop)
├── hyperparams_all_models.csv  # Optuna-optimised hyperparameters for all 10 models across the 4 wells
├── requirements.txt            # Pinned Python 3.11 package versions
├── LICENSE                     # MIT License
└── README.md
