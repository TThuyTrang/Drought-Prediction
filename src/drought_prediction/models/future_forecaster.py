"""Engine suy luận thời gian thực mô hình Basin-Aware v2 (XGBoost, RF, LSTM & Weighted Ensemble)."""

from __future__ import annotations

import json
import pickle
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from xgboost import XGBRegressor
from xgboost.core import XGBoostError

from drought_prediction.analytics.recommendations import COASTAL_PROVINCES

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "basin_aware_v2"
DEFAULT_GOLD_PARQUET = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"

# Đúng 29 đặc trưng đầu vào khớp 100% với notebooks/05_model_xgboost.ipynb & 06_model_lstm.ipynb
BASIN_V2_FEATURES: list[str] = [
    "latitude",
    "longitude",
    "temp_mean_celsius",
    "precip_monthly_mm",
    "water_balance_mm",
    "soil_moisture_surface",
    "soil_moisture_rootzone",
    "spi_3m",
    "spei_3m",
    "precip_lag_1m",
    "precip_lag_2m",
    "spei_3m_lag_1m",
    "spei_3m_lag_2m",
    "upstream_precip_mm",
    "upstream_pet_mm",
    "upstream_swvl1",
    "upstream_spei_3m",
    "upstream_precip_lag_1m",
    "upstream_precip_lag_2m",
    "upstream_precip_lag_3m",
    "upstream_spei_3m_lag_1m",
    "upstream_spei_3m_lag_2m",
    "enso_oni",
    "enso_oni_lag_1m",
    "enso_oni_lag_2m",
    "hydro_sin",
    "hydro_cos",
    "is_dry_inflow_season",
    "is_coastal_zone",
]

DRY_INFLOW_MONTHS = {2, 3, 4, 5}
LSTM_WINDOW = 12
TARGET_COL = "spei_3m"

# Chuẩn hóa tên mô hình đầu vào
MODEL_ALIASES: dict[str, str] = {
    "weighted ensemble": "Weighted Ensemble v2",
    "weighted ensemble v2": "Weighted Ensemble v2",
    "ensemble": "Weighted Ensemble v2",
    "ensemble v2": "Weighted Ensemble v2",
    "xgboost": "XGBoost v2",
    "xgboost v2": "XGBoost v2",
    "xgb": "XGBoost v2",
    "random forest": "Random Forest v2",
    "random forest v2": "Random Forest v2",
    "rf": "Random Forest v2",
    "lstm": "LSTM v2",
    "lstm v2": "LSTM v2",
}

AVAILABLE_MODELS: list[str] = [
    "Weighted Ensemble v2",
    "Random Forest v2",
    "XGBoost v2",
    "LSTM v2",
]


class BasinLSTMv2Forecaster(nn.Module):
    """Kiến trúc LSTM 2 tầng (64 -> 32, dropout=0.35) dự báo phần dư ΔSPEI khớp 06_model_lstm.ipynb."""

    def __init__(
        self,
        input_size: int = 29,
        hidden_1: int = 64,
        hidden_2: int = 32,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_1, num_layers=1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_1, hidden_2, num_layers=1, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_2, hidden_2 // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2 // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])
        return self.head(out).squeeze(-1)


def _is_streamlit_running() -> bool:
    try:
        import streamlit as st
        return bool(st.runtime.exists())
    except Exception:
        return False


def _load_basin_v2_models_impl(models_dir_str: str) -> dict[str, Any]:
    """Nạp toàn bộ 6 tệp trọng số, scaler và cấu hình Ensemble Basin-Aware v2."""
    mdir = Path(models_dir_str)
    xgb_path = mdir / "xgboost_basin_v2.ubj"
    legacy_xgb_path = mdir / "xgboost_basin_v2.pkl"
    if not xgb_path.is_file() and legacy_xgb_path.is_file():
        xgb_path = legacy_xgb_path
    rf_path = mdir / "random_forest_basin_v2.joblib"
    lstm_path = mdir / "lstm_basin_v2.pt"
    sx_path = mdir / "lstm_x_scaler_v2.pkl"
    sy_path = mdir / "lstm_y_scaler_v2.pkl"
    ens_path = mdir / "ensemble_weights_basin_v2.json"

    for p in (xgb_path, rf_path, lstm_path, sx_path, sy_path, ens_path):
        if not p.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp mô hình Basin-Aware v2: {p}")

    if xgb_path.suffix == ".pkl":
        try:
            with xgb_path.open("rb") as f:
                xgb_model = pickle.load(f)
        except XGBoostError as exc:
            raise RuntimeError(
                f"Không thể nạp snapshot XGBoost cũ {xgb_path}. "
                "Hãy khôi phục mô hình bằng phiên bản XGBoost đã dùng khi lưu "
                "và xuất lại bằng save_model sang xgboost_basin_v2.ubj."
            ) from exc
    else:
        xgb_model = XGBRegressor()
        xgb_model.load_model(xgb_path)

    rf_model = joblib.load(rf_path)
    x_scaler = joblib.load(sx_path)
    y_scaler = joblib.load(sy_path)

    ckpt = torch.load(lstm_path, map_location="cpu", weights_only=False)
    lstm_features = list(ckpt.get("features", BASIN_V2_FEATURES))
    if lstm_features != BASIN_V2_FEATURES:
        raise ValueError(
            f"Danh sách 29 đặc trưng LSTM không khớp chuẩn: {len(lstm_features)} cột."
        )

    lstm_model = BasinLSTMv2Forecaster(
        input_size=int(ckpt.get("input_size", len(BASIN_V2_FEATURES))),
        hidden_1=int(ckpt.get("hidden_1", 64)),
        hidden_2=int(ckpt.get("hidden_2", 32)),
        dropout=float(ckpt.get("dropout", 0.35)),
    )
    lstm_model.load_state_dict(ckpt["state_dict"])
    lstm_model.eval()

    with ens_path.open("r", encoding="utf-8") as f:
        ensemble_config = json.load(f)

    return {
        "xgb": xgb_model,
        "rf": rf_model,
        "lstm": lstm_model,
        "lstm_x_scaler": x_scaler,
        "lstm_y_scaler": y_scaler,
        "lstm_window": int(ckpt.get("window", LSTM_WINDOW)),
        "lstm_meta": {k: v for k, v in ckpt.items() if k != "state_dict"},
        "ensemble_config": ensemble_config,
        "weights": ensemble_config["weights"],
        "features": list(BASIN_V2_FEATURES),
        "models_dir": str(mdir),
    }


@lru_cache(maxsize=2)
def _load_models_lru(models_dir_str: str) -> dict[str, Any]:
    return _load_basin_v2_models_impl(models_dir_str)


def _load_gold_data_impl(parquet_path_str: str) -> pd.DataFrame:
    path = Path(parquet_path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu Gold Basin-Aware: {path}")
    df = pd.read_parquet(path)
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df = df.sort_values(["latitude", "longitude", "valid_time"]).reset_index(drop=True)
    return df


@lru_cache(maxsize=2)
def _load_gold_data_lru(parquet_path_str: str) -> pd.DataFrame:
    return _load_gold_data_impl(parquet_path_str)


def load_basin_v2_models(models_dir: str | Path = DEFAULT_MODELS_DIR) -> dict[str, Any]:
    """Nạp trọn bộ mô hình Basin-Aware v2 với cache tự động (Streamlit cache_resource hoặc LRU)."""
    mdir_str = str(Path(models_dir).resolve())
    if _is_streamlit_running():
        import streamlit as st

        @st.cache_resource(show_spinner="Đang nạp bộ mô hình Basin-Aware v2...")
        def _st_cached_models(path_key: str) -> dict[str, Any]:
            return _load_basin_v2_models_impl(path_key)

        return _st_cached_models(mdir_str)
    return _load_models_lru(mdir_str)


def load_basin_gold_data(parquet_path: str | Path = DEFAULT_GOLD_PARQUET) -> pd.DataFrame:
    """Nạp bảng dữ liệu Gold Basin-Aware (100,082 dòng × 33 cột) có cache."""
    path_str = str(Path(parquet_path).resolve())
    if _is_streamlit_running():
        import streamlit as st

        @st.cache_data(show_spinner="Đang nạp dữ liệu khí tượng thủy văn ĐBSCL...")
        def _st_cached_gold(path_key: str) -> pd.DataFrame:
            return _load_gold_data_impl(path_key)

        return _st_cached_gold(path_str)
    return _load_gold_data_lru(path_str)


def normalize_model_name(model_name: str) -> str:
    """Chuẩn hóa tên mô hình sang định danh chính thức."""
    key = str(model_name).strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(
        f"Mô hình '{model_name}' không được hỗ trợ. Chọn một trong: {AVAILABLE_MODELS}"
    )


def ensure_basin_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Đảm bảo DataFrame có đầy đủ 29 đặc trưng chuẩn theo đúng thứ tự của Basin-Aware v2."""
    out = df.copy()
    if "valid_time" in out.columns:
        out["valid_time"] = pd.to_datetime(out["valid_time"])
        if "month" not in out.columns:
            out["month"] = out["valid_time"].dt.month.astype("int32")
        if "year" not in out.columns:
            out["year"] = out["valid_time"].dt.year.astype("int32")

    if "month" in out.columns:
        if "hydro_sin" not in out.columns:
            out["hydro_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
        if "hydro_cos" not in out.columns:
            out["hydro_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
        if "is_dry_inflow_season" not in out.columns:
            out["is_dry_inflow_season"] = out["month"].isin(DRY_INFLOW_MONTHS).astype("int8")

    if "is_coastal_zone" not in out.columns and "province" in out.columns:
        out["is_coastal_zone"] = out["province"].isin(COASTAL_PROVINCES).astype("int8")

    missing = [c for c in BASIN_V2_FEATURES if c not in out.columns]
    if missing:
        raise ValueError(f"Thiếu {len(missing)} đặc trưng đầu vào Basin-Aware v2: {missing}")
    return out


def _apply_scenario_perturbations(
    df_month: pd.DataFrame,
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
    upstream_wb_3m_std: float = 340.0,
) -> pd.DataFrame:
    """Áp dụng biến động kịch bản thượng nguồn Mê Kông, ENSO ONI và bốc thoát hơi (PET) có nhất quán vật lý."""
    df = df_month.copy()
    up_pct = float(upstream_precip_pct or 0.0)
    p_pct = float(pet_pct or 0.0)

    if up_pct == 0.0 and p_pct == 0.0 and enso_oni_override is None:
        return df

    # 1. Biến động lượng mưa thượng nguồn Mê Kông (%)
    delta_up_precip = np.zeros(len(df), dtype=np.float64)
    if up_pct != 0.0:
        up_factor = max(0.0, 1.0 + up_pct / 100.0)
        lag1_factor = max(0.0, 1.0 + 0.75 * up_pct / 100.0)
        lag2_factor = max(0.0, 1.0 + 0.50 * up_pct / 100.0)
        lag3_factor = max(0.0, 1.0 + 0.25 * up_pct / 100.0)

        old_up_p = df["upstream_precip_mm"].to_numpy(dtype=np.float64)
        new_up_p = old_up_p * up_factor
        delta_up_precip = new_up_p - old_up_p

        df["upstream_precip_mm"] = new_up_p
        df["upstream_precip_lag_1m"] = df["upstream_precip_lag_1m"].to_numpy(dtype=np.float64) * lag1_factor
        df["upstream_precip_lag_2m"] = df["upstream_precip_lag_2m"].to_numpy(dtype=np.float64) * lag2_factor
        df["upstream_precip_lag_3m"] = df["upstream_precip_lag_3m"].to_numpy(dtype=np.float64) * lag3_factor

        # Độ ẩm đất thượng nguồn phản ứng nhẹ theo lượng mưa thượng nguồn
        df["upstream_swvl1"] = np.clip(
            df["upstream_swvl1"].to_numpy(dtype=np.float64) * (1.0 + 0.18 * up_pct / 100.0),
            0.05,
            0.55,
        )

    # 2. Biến động bốc thoát hơi tiềm năng PET (%)
    delta_up_pet = np.zeros(len(df), dtype=np.float64)
    if p_pct != 0.0:
        pet_factor = max(0.1, 1.0 + p_pct / 100.0)
        old_up_pet = df["upstream_pet_mm"].to_numpy(dtype=np.float64)
        new_up_pet = old_up_pet * pet_factor
        delta_up_pet = new_up_pet - old_up_pet
        df["upstream_pet_mm"] = new_up_pet

        # Cập nhật cân bằng nước tại chỗ ĐBSCL (water_balance = precip - local_pet)
        local_pet_est = np.maximum(
            df["precip_monthly_mm"].to_numpy(dtype=np.float64)
            - df["water_balance_mm"].to_numpy(dtype=np.float64),
            10.0,
        )
        delta_local_pet = local_pet_est * (p_pct / 100.0)
        df["water_balance_mm"] = df["water_balance_mm"].to_numpy(dtype=np.float64) - delta_local_pet

        # Nhiệt độ trung bình và độ ẩm đất tầng mặt/rễ phản ứng nhất quán với PET
        df["temp_mean_celsius"] = df["temp_mean_celsius"].to_numpy(dtype=np.float64) + 0.035 * p_pct
        df["soil_moisture_surface"] = np.clip(
            df["soil_moisture_surface"].to_numpy(dtype=np.float64) * (1.0 - 0.12 * p_pct / 100.0),
            0.05,
            0.55,
        )
        df["soil_moisture_rootzone"] = np.clip(
            df["soil_moisture_rootzone"].to_numpy(dtype=np.float64) * (1.0 - 0.08 * p_pct / 100.0),
            0.05,
            0.55,
        )

    # Cập nhật nhất quán chỉ số SPEI-3 thượng nguồn khi mưa hoặc PET thượng nguồn thay đổi
    if up_pct != 0.0 or p_pct != 0.0:
        # Cân bằng nước 3 tháng thượng nguồn thay đổi xấp xỉ 2.25 * delta_1m (do cộng dồn lag 0, 1, 2)
        delta_up_spei = (2.25 * (delta_up_precip - delta_up_pet)) / max(upstream_wb_3m_std, 1.0)
        df["upstream_spei_3m"] = np.clip(
            df["upstream_spei_3m"].to_numpy(dtype=np.float64) + delta_up_spei,
            -3.5,
            3.5,
        )
        df["upstream_spei_3m_lag_1m"] = np.clip(
            df["upstream_spei_3m_lag_1m"].to_numpy(dtype=np.float64) + 0.65 * delta_up_spei,
            -3.5,
            3.5,
        )
        df["upstream_spei_3m_lag_2m"] = np.clip(
            df["upstream_spei_3m_lag_2m"].to_numpy(dtype=np.float64) + 0.35 * delta_up_spei,
            -3.5,
            3.5,
        )

    # 3. Ghi đè chỉ số ENSO ONI (El Niño / La Niña)
    if enso_oni_override is not None:
        oni_target = float(np.clip(enso_oni_override, -3.0, 3.0))
        oni_shift = oni_target - df["enso_oni"].to_numpy(dtype=np.float64)
        df["enso_oni"] = oni_target
        df["enso_oni_lag_1m"] = np.clip(
            df["enso_oni_lag_1m"].to_numpy(dtype=np.float64) + 0.70 * oni_shift,
            -3.0,
            3.0,
        )
        df["enso_oni_lag_2m"] = np.clip(
            df["enso_oni_lag_2m"].to_numpy(dtype=np.float64) + 0.40 * oni_shift,
            -3.0,
            3.0,
        )

    return df


def _build_lstm_sequences(
    df_month_perturbed: pd.DataFrame,
    x_scaler: Any,
    window: int = LSTM_WINDOW,
    history_df: pd.DataFrame | None = None,
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
) -> np.ndarray:
    """Xây dựng tensor cửa sổ 12 tháng `(N, 12, 29)` chuẩn hóa cho LSTM v2."""
    n_rows = len(df_month_perturbed)
    n_feats = len(BASIN_V2_FEATURES)
    cur_scaled = x_scaler.transform(
        df_month_perturbed[BASIN_V2_FEATURES].to_numpy(dtype=np.float64)
    ).astype(np.float32)

    if history_df is None and DEFAULT_GOLD_PARQUET.is_file():
        history_df = load_basin_gold_data(DEFAULT_GOLD_PARQUET)

    if history_df is None or history_df.empty or "valid_time" not in df_month_perturbed.columns:
        return np.repeat(cur_scaled[:, None, :], window, axis=1)

    target_times = pd.to_datetime(df_month_perturbed["valid_time"])
    max_t = target_times.max()
    min_t = target_times.min() - pd.DateOffset(months=window - 1)

    hist_sub = history_df.loc[
        (history_df["valid_time"] >= min_t) & (history_df["valid_time"] < max_t)
    ].copy()

    if hist_sub.empty:
        return np.repeat(cur_scaled[:, None, :], window, axis=1)

    # Khi có kịch bản biến động, lan truyền biên độ giảm dần vào 2 tháng gần nhất trong cửa sổ LSTM
    has_scenario = (upstream_precip_pct != 0.0) or (pet_pct != 0.0) or (enso_oni_override is not None)
    hist_sub["lat_key"] = hist_sub["latitude"].round(4)
    hist_sub["lon_key"] = hist_sub["longitude"].round(4)
    hist_sub = hist_sub.sort_values(["lat_key", "lon_key", "valid_time"]).reset_index(drop=True)

    hist_scaled_all = x_scaler.transform(
        hist_sub[BASIN_V2_FEATURES].to_numpy(dtype=np.float64)
    ).astype(np.float32)

    # Nhóm chỉ số lịch sử theo từng tọa độ ô lưới
    hist_groups: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
    for (lat_k, lon_k), grp in hist_sub.groupby(["lat_key", "lon_key"], sort=False):
        idx = grp.index.to_numpy()
        hist_groups[(float(lat_k), float(lon_k))] = (
            grp["valid_time"].to_numpy(),
            hist_scaled_all[idx],
        )

    seqs = np.empty((n_rows, window, n_feats), dtype=np.float32)
    lats = df_month_perturbed["latitude"].round(4).to_numpy()
    lons = df_month_perturbed["longitude"].round(4).to_numpy()
    times_np = target_times.to_numpy()

    for i in range(n_rows):
        key = (float(lats[i]), float(lons[i]))
        cur_vec = cur_scaled[i]
        entry = hist_groups.get(key)
        if entry is None:
            seqs[i] = np.repeat(cur_vec[None, :], window, axis=0)
            continue

        g_times, g_feats = entry
        prev_mask = g_times < times_np[i]
        prev_feats = g_feats[prev_mask]

        if len(prev_feats) >= window - 1:
            hist_part = prev_feats[-(window - 1) :].copy()
        elif len(prev_feats) > 0:
            pad_n = (window - 1) - len(prev_feats)
            pad_block = np.repeat(prev_feats[0:1], pad_n, axis=0)
            hist_part = np.vstack([pad_block, prev_feats])
        else:
            hist_part = np.repeat(cur_vec[None, :], window - 1, axis=0)

        if has_scenario and len(hist_part) >= 2:
            # Nội suy mượt kịch bản cho 2 bước gần kề t-2 và t-1 để LSTM nhạy với chế độ thời tiết mới
            base_last = prev_feats[-1] if len(prev_feats) > 0 else cur_vec
            delta_vec = cur_vec - base_last
            hist_part[-1] = hist_part[-1] + 0.55 * delta_vec
            hist_part[-2] = hist_part[-2] + 0.25 * delta_vec

        seqs[i, : window - 1, :] = hist_part
        seqs[i, window - 1, :] = cur_vec

    return seqs


@torch.no_grad()
def _predict_delta_for_model(
    df_features: pd.DataFrame,
    canonical_model: str,
    bundle: dict[str, Any],
    history_df: pd.DataFrame | None = None,
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
) -> dict[str, np.ndarray]:
    """Suy luận phần dư `pred_delta_spei` cho mô hình được yêu cầu (và các thành phần nếu là Ensemble)."""
    X_tab = df_features[BASIN_V2_FEATURES]
    results: dict[str, np.ndarray] = {}

    need_xgb = canonical_model in ("XGBoost v2", "Weighted Ensemble v2")
    need_rf = canonical_model in ("Random Forest v2", "Weighted Ensemble v2")
    need_lstm = canonical_model in ("LSTM v2", "Weighted Ensemble v2")

    if need_xgb:
        results["delta_xgb"] = np.asarray(bundle["xgb"].predict(X_tab), dtype=np.float64)

    if need_rf:
        results["delta_rf"] = np.asarray(bundle["rf"].predict(X_tab), dtype=np.float64)

    if need_lstm:
        X_seq = _build_lstm_sequences(
            df_features,
            x_scaler=bundle["lstm_x_scaler"],
            window=bundle["lstm_window"],
            history_df=history_df,
            upstream_precip_pct=upstream_precip_pct,
            enso_oni_override=enso_oni_override,
            pet_pct=pet_pct,
        )
        lstm_model: BasinLSTMv2Forecaster = bundle["lstm"]
        preds_scaled: list[np.ndarray] = []
        batch_size = 1024
        for start in range(0, len(X_seq), batch_size):
            xb = torch.from_numpy(X_seq[start : start + batch_size])
            preds_scaled.append(lstm_model(xb).cpu().numpy())
        pred_scaled = np.concatenate(preds_scaled).astype(np.float64)
        y_scaler = bundle["lstm_y_scaler"]
        results["delta_lstm"] = pred_scaled * float(y_scaler.scale_[0]) + float(y_scaler.mean_[0])

    if canonical_model == "Weighted Ensemble v2":
        w = bundle["weights"]
        results["delta_ensemble"] = (
            float(w.get("w_rf", 0.0)) * results["delta_rf"]
            + float(w.get("w_xgb", 0.0)) * results["delta_xgb"]
            + float(w.get("w_lstm", 0.0)) * results["delta_lstm"]
        )

    return results


def _classify_wmo_code(val: float) -> tuple[str, str]:
    if pd.isna(val):
        return ("N/A", "Chưa có dữ liệu")
    if val > -0.5:
        return ("D0", "Bình thường / Ẩm")
    if val > -1.0:
        return ("D1", "Hạn nhẹ")
    if val > -1.5:
        return ("D2", "Hạn vừa")
    if val > -2.0:
        return ("D3", "Hạn nặng")
    return ("D4", "Hạn cực đoan")


def run_scenario_forecast(
    df_month: pd.DataFrame,
    model_name: str = "Weighted Ensemble v2",
    upstream_precip_pct: float = 0.0,
    enso_oni_override: float | None = None,
    pet_pct: float = 0.0,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Chạy suy luận dự báo SPEI-3 tháng kế tiếp (`t+1`) theo kịch bản thượng nguồn Mê Kông & ENSO.

    Mô hình suy luận phần dư ``pred_delta_spei`` trên 29 đặc trưng Basin-Aware v2 và hoàn nguyên:
    ``pred_spei_3m = spei_3m + pred_delta_spei``.

    Parameters
    ----------
    df_month : pd.DataFrame
        Dữ liệu đầu vào của tháng cơ sở (thường gồm 326 ô lưới ĐBSCL trích từ bảng Gold).
    model_name : str
        Tên mô hình: ``Weighted Ensemble v2``, ``XGBoost v2``, ``Random Forest v2``, ``LSTM v2``
        (chấp nhận cả tên rút gọn như ``ensemble``, ``xgboost``, ``rf``, ``lstm``).
    upstream_precip_pct : float, default 0.0
        Phần trăm biến động lượng mưa thượng nguồn Mê Kông (VD: ``-30.0`` là giảm 30%).
    enso_oni_override : float | None, default None
        Ghi đè giá trị chỉ số ENSO ONI (VD: ``+1.8`` El Niño mạnh, ``-1.2`` La Niña).
    pet_pct : float, default 0.0
        Phần trăm biến động bốc thoát hơi tiềm năng PET (VD: ``+15.0`` là tăng 15%).
    models_dir : str | Path
        Thư mục chứa 6 tệp mô hình ``Basin-Aware v2``.
    history_df : pd.DataFrame | None
        Bảng lịch sử Gold để dựng cửa sổ 12 tháng cho LSTM (tự động nạp có cache nếu bỏ trống).

    Returns
    -------
    pd.DataFrame
        Bảng kết quả dự báo theo từng ô lưới gồm ``pred_delta_spei``, ``pred_spei_3m``,
        ``baseline_pred_spei_3m``, ``scenario_impact_spei``, phân cấp WMO ``wmo_code`` / ``wmo_level``.
    """
    if df_month is None or df_month.empty:
        return pd.DataFrame()

    canonical_model = normalize_model_name(model_name)
    bundle = load_basin_v2_models(models_dir=models_dir)
    base_df = ensure_basin_v2_features(df_month).reset_index(drop=True)

    # Suy luận baseline (không biến động kịch bản)
    base_deltas = _predict_delta_for_model(
        base_df,
        canonical_model=canonical_model,
        bundle=bundle,
        history_df=history_df,
    )

    is_perturbed = (
        float(upstream_precip_pct or 0.0) != 0.0
        or float(pet_pct or 0.0) != 0.0
        or enso_oni_override is not None
    )

    if is_perturbed:
        scen_df = _apply_scenario_perturbations(
            base_df,
            upstream_precip_pct=upstream_precip_pct,
            enso_oni_override=enso_oni_override,
            pet_pct=pet_pct,
        )
        scen_deltas = _predict_delta_for_model(
            scen_df,
            canonical_model=canonical_model,
            bundle=bundle,
            history_df=history_df,
            upstream_precip_pct=float(upstream_precip_pct or 0.0),
            enso_oni_override=enso_oni_override,
            pet_pct=float(pet_pct or 0.0),
        )
    else:
        scen_df = base_df
        scen_deltas = base_deltas

    delta_key_map = {
        "Weighted Ensemble v2": "delta_ensemble",
        "XGBoost v2": "delta_xgb",
        "Random Forest v2": "delta_rf",
        "LSTM v2": "delta_lstm",
    }
    sel_key = delta_key_map[canonical_model]

    cur_spei = base_df[TARGET_COL].to_numpy(dtype=np.float64)
    base_pred_delta = base_deltas[sel_key]
    scen_pred_delta = scen_deltas[sel_key]

    # Hoàn nguyên SPEI-3 tháng t+1: pred_spei_3m = spei_3m + pred_delta_spei
    base_pred_spei = cur_spei + base_pred_delta
    scen_pred_spei = cur_spei + scen_pred_delta

    keep_cols = [
        c
        for c in [
            "valid_time",
            "year",
            "month",
            "latitude",
            "longitude",
            "province",
            "is_coastal_zone",
            "spei_3m",
            "temp_mean_celsius",
            "precip_monthly_mm",
            "upstream_precip_mm",
            "upstream_pet_mm",
            "upstream_spei_3m",
            "enso_oni",
        ]
        if c in scen_df.columns
    ]
    result = scen_df[keep_cols].copy()
    if "valid_time" in result.columns:
        result["target_time"] = pd.to_datetime(result["valid_time"]) + pd.offsets.MonthBegin(1)

    result["model_name"] = canonical_model
    result["baseline_pred_delta_spei"] = base_pred_delta
    result["baseline_pred_spei_3m"] = base_pred_spei
    result["pred_delta_spei"] = scen_pred_delta
    result["pred_spei_3m"] = scen_pred_spei
    result["scenario_impact_spei"] = scen_pred_spei - base_pred_spei

    # Đính kèm dự báo chi tiết của các mô hình con nếu có (như khi chạy Ensemble)
    for sub_name, dkey in [("pred_rf", "delta_rf"), ("pred_xgb", "delta_xgb"), ("pred_lstm", "delta_lstm")]:
        if dkey in scen_deltas:
            result[sub_name] = cur_spei + scen_deltas[dkey]

    wmo_classified = [_classify_wmo_code(v) for v in scen_pred_spei]
    result["wmo_code"] = [x[0] for x in wmo_classified]
    result["wmo_level"] = [x[1] for x in wmo_classified]
    return result


def summarize_scenario_result(forecast_df: pd.DataFrame) -> dict[str, Any]:
    """Tổng hợp các chỉ số KPI toàn vùng và cấp tỉnh từ kết quả `run_scenario_forecast`."""
    if forecast_df is None or forecast_df.empty:
        return {
            "avg_pred_spei": float("nan"),
            "avg_baseline_spei": float("nan"),
            "avg_impact_spei": 0.0,
            "drought_provinces_count": 0,
            "severe_cells_count": 0,
            "total_cells": 0,
            "province_summary": pd.DataFrame(),
        }

    avg_pred = float(forecast_df["pred_spei_3m"].mean())
    avg_base = float(forecast_df["baseline_pred_spei_3m"].mean())
    avg_impact = float(forecast_df["scenario_impact_spei"].mean())
    severe_cells = int((forecast_df["pred_spei_3m"] <= -1.5).sum())

    if "province" in forecast_df.columns:
        prov_df = (
            forecast_df.groupby("province", as_index=False)
            .agg(
                current_spei=("spei_3m", "mean"),
                baseline_spei=("baseline_pred_spei_3m", "mean"),
                pred_spei=("pred_spei_3m", "mean"),
                impact_spei=("scenario_impact_spei", "mean"),
                grid_cells=("pred_spei_3m", "count"),
            )
            .sort_values("pred_spei", ascending=True)
            .reset_index(drop=True)
        )
        prov_wmo = [_classify_wmo_code(v) for v in prov_df["pred_spei"]]
        prov_df["wmo_code"] = [x[0] for x in prov_wmo]
        prov_df["wmo_level"] = [x[1] for x in prov_wmo]
        drought_provinces = int((prov_df["pred_spei"] <= -0.5).sum())
    else:
        prov_df = pd.DataFrame()
        drought_provinces = 0

    return {
        "avg_pred_spei": avg_pred,
        "avg_baseline_spei": avg_base,
        "avg_impact_spei": avg_impact,
        "drought_provinces_count": drought_provinces,
        "severe_cells_count": severe_cells,
        "total_cells": int(len(forecast_df)),
        "province_summary": prov_df,
    }


def generate_future_forecasts(
    gold_df: pd.DataFrame | None = None,
    grid_provinces: pd.DataFrame | None = None,
    target_year: int = 2026,
    months_ahead: int = 1,
    model_name: str = "Weighted Ensemble v2",
) -> pd.DataFrame:
    """Hàm tương thích ngược: chạy dự báo tháng kế tiếp từ tháng mới nhất trong bảng Gold Basin-Aware."""
    df = gold_df if (gold_df is not None and not gold_df.empty) else load_basin_gold_data()
    if df.empty:
        return pd.DataFrame()
    latest_time = pd.to_datetime(df["valid_time"]).max()
    df_latest = df[pd.to_datetime(df["valid_time"]) == latest_time].copy()
    return run_scenario_forecast(df_latest, model_name=model_name, history_df=df)
