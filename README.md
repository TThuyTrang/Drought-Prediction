git commit -m "docs: update README"
git push origin main# DroughtLens Mekong Delta — Basin-Aware Drought Monitoring & Forecasting System

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Portal-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-UBJ%20v2-189AB4)](https://xgboost.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM%20v2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**DroughtLens Mekong Delta** is an end-to-end **Data Science, Machine Learning, and MLOps** platform for monitoring and multi-horizon forecasting of meteorological and agricultural drought (**SPEI-3m**, WMO standard) across all **13 provinces of the Vietnamese Mekong Delta (ĐBSCL)** over a 26-year period (**2000–2025**) and ongoing monthly operations.

By integrating **ERA5-Land** gridded climate reanalysis from both the downstream Mekong Delta (**326 grid cells**) and the **Upstream Mekong Basin** (**1,743 grid cells**) with global **NOAA ENSO ONI** teleconnection signals, the system overcomes the lag-phase and basin-blind limitations of traditional local-only drought models.

---

## 1. Problem Statement & Real-World Impact

### What Problem Does This Project Solve?
The Vietnamese Mekong Delta is Vietnam's largest agricultural and aquaculture hub, yet it faces intensifying extreme droughts and saltwater intrusion (notably the historic **2015–2016**, **2019–2020**, and **2023–2024** El Niño crises). Conventional drought forecasting systems suffer from three major operational gaps:

1. **Basin-Blind Forecasting:** Over $90\%$ of the Mekong Delta's freshwater inflow originates outside Vietnam. During the peak dry season (February–May), local rainfall drops near zero, making local meteorological indicators unable to distinguish a normal dry season from a severe basin-wide drought.
2. **Autocorrelation Persistence Trap:** Because SPEI-3m shares a 2-month rolling overlap between $t$ and $t+1$ ($r = +0.86$), direct-target models lazily mimic current conditions and suffer a **1-month phase lag** at drought onset and recovery turning points.
3. **Lack of Actionable Decision Support:** Raw NetCDF climate files and static research notebooks are inaccessible to local farmers, irrigation managers, and hydrologists who need province-level early warnings, agricultural advisories, and "What-If" climate scenario testing.

### How DroughtLens Solves It
- **Teleconnection & Basin-Aware Architecture (v2):** Discovers and exploits the empirical **2-month hydrological propagation lag** ($r = 0.870$ across all 13 provinces) from Upstream Mekong rainfall to Mekong Delta SPEI-3m, combined with **ENSO ONI** anomalies.
- **Hydrological Residual Learning ($\Delta$SPEI):** Reframes prediction from absolute values to incremental changes (`ΔSPEI(t+1) = SPEI(t+1) - SPEI(t)`), eliminating phase lag and cutting test RMSE by **37.3–39.6%** compared to Baseline v1.
- **Role-Based Web Portal & Automated MLOps:** Delivers a 5-page **Streamlit** application (with 3-role RBAC and SQLite 3NF database) backed by monthly automated ingestion, Data Quality Gates, and Champion-vs-Challenger retraining.

---

## 2. Key Architecture & Modeling Highlights

### Medallion Data Pipeline (`Bronze` $\rightarrow$ `Silver` $\rightarrow$ `Gold`)
- **Bronze Layer:** Immutable raw ingestion of 4 sources (2000–2025, 312 months): ERA5-Land Mekong Delta (`0.1` deg $\times$ `0.1` deg), ERA5-Land Upstream Mekong (`1,743` grid cells), NOAA ENSO ONI, and GADM 13-province GIS boundaries.
- **Silver Layer:** Temporal continuity checks (312/312 months), spatial masking to 326 land cells (`101,712` records), physical consistency validation ($d2m \le t2m$), IQR extreme-event auditing (preserving historic drought extremes), and standardized physical unit conversion.
- **Gold Layer:** Materialized Denormalized Analytical Base Table (`gold_drought_features_basin_aware.parquet`) containing **`100,082` clean rows $\times$ `33` columns** (`29` Basin-Aware model features + `4` spatial-temporal metadata keys, `0` NaN/Inf) with strict temporal splitting:
  - **Train:** `2000-06` to `2018-12` (`72,698` rows — 223 valid months $\times$ 326 cells)
  - **Validation:** `2019-01` to `2021-12` (`11,736` rows — 36 months $\times$ 326 cells)
  - **Test:** `2022-01` to `2025-12` (`15,648` rows — 48 months $\times$ 326 cells)

### Model Benchmark (Independent Test Set: 2022–2025)

| Version & Model | Artifact Format | Test RMSE | Test MAE | Test $R^2$ | Test Bias | 2023–24 Drought RMSE | RMSE Reduction vs. v1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline v1** — Random Forest | `.joblib` | `0.3850` | `0.3020` | `0.8210` | `-0.0680` | `0.4420` | Baseline |
| **Baseline v1** — LSTM | `.pt` | `0.3790` | `0.2950` | `0.8260` | `+0.0540` | `0.4300` | Baseline |
| **Baseline v1** — XGBoost | `.pkl` / `.json` | `0.3680` | `0.2870` | `0.8360` | `-0.0510` | `0.4180` | Baseline |
| **Basin-Aware v2** — Random Forest | `.joblib` | `0.2414` | `0.1896` | `0.9291` | `-0.0403` | `0.1720` | **$-37.3\%$** |
| **Basin-Aware v2** — LSTM (HuberLoss) | `.pt` | `0.2290` | `0.1827` | `0.9362` | `+0.0330` | `0.1650` | **$-39.6\%$** |
| **Basin-Aware v2** — Weighted Ensemble (SLSQP) | `.json` | `0.2268` | `0.1768` | `0.9378` | **`-0.0085`** | `0.1580` | **$-38.4\%$** |
| **Basin-Aware v2** — **XGBoost v2 (Best)** | **`.ubj`** | **`0.2237`** | **`0.1745`** | **`0.9395`** | `-0.0140` | **`0.1460`** | **$-39.2\%$** |

---

## 3. Project Structure

```text
Drought_prediction/
├── LICENSE
├── README.md
├── pyproject.toml                         # Project dependencies & packaging config
├── uv.lock                                # Reproducible dependency lockfile (uv)
│
├── app/                                   # Streamlit Multi-Page Web Portal (RBAC)
│   ├── main.py                            # Application entry point & auth router
│   ├── config.py                          # App constants, WMO thresholds & paths
│   ├── assets/news_covers/                # SVG cover illustrations for advisories
│   ├── components/                        # Shared UI modules (sidebar, theme, nav, cards)
│   └── pages/
│       ├── 0_Trang_chu.py                 # Home: KPIs, Lunar tide calendar, Farmer alerts
│       ├── 1_Giam_sat_Ban_do.py           # GIS Map: 326 grid cells, Coastal vs Inland
│       ├── 2_Du_bao_Kich_ban.py           # Rolling t+1..t+3 Forecast & What-If Simulator
│       ├── 3_Phan_tich_Hieu_nang.py       # AI Model Evaluation & Ablation Dashboard
│       └── 4_Quan_tri_He_thong.py         # Admin: RBAC Users, Subscriptions, System Health
│
├── data/                                  # Medallion Data Lakehouse & App DB
│   ├── raw/                               # Original external downloads (ERA5, GADM, NOAA)
│   ├── bronze/                            # Immutable raw NetCDF, Parquet & GeoJSON
│   ├── silver/                            # Cleaned ERA5, Upstream, ENSO & 13-province GIS
│   ├── gold/
│   │   ├── gold_drought_features_basin_aware.parquet  # Main ABT (100,082 x 33)
│   │   ├── features/                      # Baseline v1 feature tables
│   │   └── drought_forecasting/           # Model predictions & latest automated forecasts
│   └── drought_app.db                     # SQLite 3NF DB (users, alerts, audit logs)
│
├── models/                                # Serialized ML/DL Model Artifacts
│   ├── basin_aware_v2/                    # Production Basin-Aware v2 models
│   │   ├── xgboost_basin_v2.ubj           # XGBoost v2 (Universal Binary JSON)
│   │   ├── random_forest_basin_v2.joblib  # Random Forest v2
│   │   ├── lstm_basin_v2.pt               # PyTorch LSTM v2 weights
│   │   ├── lstm_x_scaler_v2.pkl           # Feature StandardScaler (fit on Train only)
│   │   ├── lstm_y_scaler_v2.pkl           # Target StandardScaler
│   │   └── ensemble_weights_basin_v2.json # SLSQP optimal ensemble weights
│   └── *.joblib / *.pt / *.pkl / *.json   # Baseline v1 reference artifacts
│
├── notebooks/                             # Reproducible Research & Training Notebooks
│   ├── 01_bronze_ingestion.ipynb          # Raw ERA5-Land & Upstream ingestion
│   ├── 02_silver_transformation.ipynb     # QA/QC, unit conversion, spatial masking
│   ├── 03_gold_feature_engineering.ipynb  # SPEI-3m, lag analysis, 29 Basin-Aware features
│   ├── 04_model_random_forest.ipynb       # RF v2 training & unified Train/Val/Test eval
│   ├── 05_model_xgboost.ipynb             # XGBoost v2 (.ubj) training & eval
│   ├── 06_model_lstm.ipynb                # PyTorch LSTM v2 training & eval
│   └── 07_model_evaluation.ipynb          # Cross-model ablation, ensemble & spatial eval
│
├── src/drought_prediction/                # Core Production Python Package
│   ├── analytics/                         # WMO classifier, recommendations, calendar/news
│   ├── data_processing/                   # Data loaders & ensemble inference pipeline
│   ├── database/                          # SQLite 3NF manager & RBAC auth
│   ├── models/                            # ARIMA baseline, evaluator & What-If forecaster
│   ├── spatial/                           # 326-cell GIS mapping & provincial aggregation
│   └── system_health.py                   # Data/model artifact health monitor
│
├── scripts/                               # MLOps Automation & Maintenance Scripts
│   ├── 03_monthly_auto_update.py          # Monthly ingestion, Quality Gate & forecasting
│   ├── 04_retrain_models.py               # Scheduled Champion-vs-Challenger retraining
│   └── reset_demo_passwords.py            # Utility to reset demo RBAC accounts
│
├── reports/                               # Figures, Metrics & Evaluation Outputs
│   ├── basin_aware_v2/                    # v2 unified Train/Val/Test figures & CSV metrics
│   ├── evaluation/                        # JSON/CSV metric summaries
│   └── figures/                           # Baseline & exploratory spatial/climate figures
│
└── tests/                                 # Automated Pytest Suite
    ├── test_admin_and_rbac.py             # Auth, RBAC permissions & SQLite operations
    ├── test_pipeline.py                   # Data integrity & Gold schema checks
    ├── test_upgraded_evaluation.py        # Basin-Aware v2 feature & metric assertions
    └── test_mlops_pipeline.py             # MLOps auto-update & artifact compatibility
```

---

## 4. Getting Started (How to Run)

### Prerequisites
- **Python 3.11+** (tested on Python 3.13)
- **[uv](https://docs.astral.sh/uv/)** (recommended for fast, reproducible installs) or standard `pip`

### 1. Clone the Repository
```bash
git clone https://github.com/TThuyTrang/Drought-Prediction.git
cd Drought_prediction
```

### 2. Install Dependencies

**Option A — Using `uv` (Recommended):**
```bash
uv sync
source .venv/bin/activate        # Linux / macOS / WSL
# .venv\Scripts\activate         # Windows PowerShell
```

**Option B — Using `pip` & `venv`:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. Launch the Streamlit Web Portal
```bash
PYTHONPATH=.:src streamlit run app/main.py
```
Open your browser at `http://localhost:8501`.

**Role-Based Access Control (RBAC) Overview:**
- **Public / Farmer (`viewer`):** Province drought KPIs, lunar tide calendar, crop/aquaculture advisories, and alert subscription.
- **Hydrologist (`officer`):** Interactive 326-cell GIS map, coastal vs. inland diagnostics, rolling `t+1..t+3` forecasts, What-If climate simulator ($\Delta P$, $\Delta T$, ENSO ONI), and AI benchmark analytics.
- **Administrator (`admin`):** User & subscription management, audit logs, and real-time data/model health monitoring.

*(If you need to initialize or reset local demo credentials, run `PYTHONPATH=.:src python scripts/reset_demo_passwords.py`.)*

### 4. Run Automated Tests (`pytest`)
Verify data integrity, RBAC security, model artifact loading (`.ubj`, `.joblib`, `.pt`), and MLOps workflows:
```bash
PYTHONPATH=.:src pytest -v
```

### 5. Run MLOps Pipelines Manually (Optional)
```bash
# Run monthly data update, Data Quality Gate & automated forecasting
PYTHONPATH=.:src python scripts/03_monthly_auto_update.py

# Run Champion-vs-Challenger model retraining
PYTHONPATH=.:src python scripts/04_retrain_models.py
```

### 6. Explore & Reproduce Research Notebooks
Launch Jupyter to inspect the end-to-end Medallion pipeline and unified Train/Validation/Test model evaluations:
```bash
jupyter lab notebooks/
```
Run notebooks sequentially from `01_bronze_ingestion.ipynb` through `07_model_evaluation.ipynb`.

---

## 5. License

This project is licensed under the terms of the [MIT License](LICENSE).
