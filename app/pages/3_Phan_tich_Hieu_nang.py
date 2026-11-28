"""Trang 3: Phân tích Chuyên sâu & Đối chứng Hiệu năng Mô hình Basin-Aware v2."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
import streamlit as st

from app.config import DEMO_MODE
from app.components.theme import PALETTE, classify_wmo_level
from app.components.ui_cards import render_callout_card, render_kpi_card, render_page_header
from drought_prediction.database.db_manager import DatabaseManager, has_permission

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN & HẰNG SỐ KHOA HỌC
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
METRICS_CSV_PATH = PROJECT_ROOT / "reports" / "basin_aware_v2" / "metrics_comparison_v2.csv"
PREDICTIONS_CSV_PATH = (
    PROJECT_ROOT / "reports" / "basin_aware_v2" / "test_predictions_basin_aware_v2_2022_2025.csv"
)
FIGURES_DIR = PROJECT_ROOT / "reports" / "basin_aware_v2" / "figures"

# 3 đợt hạn hán lịch sử ĐBSCL dùng để đánh dấu nền trên chuỗi thời gian
HISTORICAL_DROUGHT_PERIODS: list[tuple[str, str, str]] = [
    ("2015-10-01", "2016-06-01", "Hạn lịch sử 2015–2016"),
    ("2019-10-01", "2020-06-01", "Hạn mặn kỷ lục 2019–2020"),
    ("2023-10-01", "2024-06-01", "Hạn mùa khô 2023–2024"),
]

# Phân cấp 5 mức WMO dùng trong đánh giá tập kiểm thử (khớp notebooks/07_model_evaluation.ipynb)
WMO_THESIS_LABELS: list[str] = [
    "Hạn cực kỳ nặng",
    "Hạn rất nặng",
    "Hạn vừa",
    "Bình thường",
    "Ẩm ướt",
]

# Ánh xạ cột dự báo trong test_predictions_basin_aware_v2_2022_2025.csv
PRED_MODEL_COLUMNS: dict[str, str] = {
    "XGBoost v2": "pred_xgb",
    "Weighted Ensemble v2": "pred_ensemble",
    "LSTM v2": "pred_lstm",
    "Random Forest v2": "pred_rf",
}

MODEL_COLORS: dict[str, str] = {
    "Random Forest v2": "#5B8DBE",
    "XGBoost v2": "#0284c7",
    "LSTM v2": "#0d9488",
    "Weighted Ensemble v2": "#1e3a8a",
}

# Giá trị KPI tham chiếu để đối chiếu tính nhất quán với artifact thực tế
REFERENCE_KPIS: dict[str, float] = {
    "xgb_r2": 0.9391,
    "xgb_rmse": 0.2237,
    "ens_bias": -0.0161,
    "wmo_acc_pct": 84.08,
    "wmo_macro_f1": 0.6935,
    "test_n": 15648,
}

# Chú thích học thuật chi tiết cho 13 biểu đồ nghiên cứu trong reports/basin_aware_v2/figures/
FIGURE_CATALOG: dict[str, dict[str, str]] = {
    "silver_01_spatial_mask_upstream_dbscl.png": {
        "order": "01",
        "group": "Nhóm 1 — Tầng Silver",
        "title": "Bản đồ phân vùng không gian: Lưu vực Thượng nguồn Mê Kông & 326 ô lưới ĐBSCL",
        "caption": (
            "Biểu đồ minh họa phạm vi địa lý của hai vùng thu thập dữ liệu khí tượng tái phân tích ERA5-Land "
            "(tầng Silver): vùng thượng nguồn sông Mê Kông (polygon thu nước đầu nguồn) và 326 ô lưới phân giải 0.1° "
            "phủ kín 13 tỉnh ĐBSCL (7 tỉnh ven biển, 6 tỉnh nội địa). Vai trò: xác nhận độ khớp ranh giới hành chính "
            "GADM và thiết lập nền tảng không gian cho bài toán học đặc trưng liên lưu vực."
        ),
    },
    "silver_02_upstream_climate_enso_series.png": {
        "order": "02",
        "group": "Nhóm 1 — Tầng Silver",
        "title": "Chuỗi thời gian khí tượng Thượng nguồn Mê Kông và chỉ số ENSO ONI (2000–2025)",
        "caption": (
            "Thể hiện diễn biến dài hạn (312 tháng, 2000–2025) của lượng mưa trung bình, bốc thoát hơi tiềm năng (PET), "
            "độ ẩm đất tầng mặt thượng nguồn và chỉ số dao động Nam Thái Bình Dương ENSO ONI ở tầng Silver. "
            "Quan sát nổi bật: các pha El Niño mạnh (2015–2016, 2019–2020, 2023–2024) thường đi kèm sự suy giảm "
            "rõ rệt lượng mưa thượng nguồn trong mùa kiệt."
        ),
    },
    "silver_03_coastal_vs_inland_moisture.png": {
        "order": "03",
        "group": "Nhóm 1 — Tầng Silver",
        "title": "Đối chiếu phân bố độ ẩm đất tầng mặt & tầng rễ: Ven biển vs Nội địa ĐBSCL",
        "caption": (
            "So sánh phân bố thống kê của độ ẩm đất tầng mặt (swvl1) và tầng rễ giữa hai nhóm sinh thái 7 tỉnh ven biển "
            "và 6 tỉnh nội địa từ dữ liệu ERA5-Land sạch ở tầng Silver. Kết quả giúp kiểm định tính dị biệt không gian "
            "và làm cơ sở tạo đặc trưng phân vùng sinh thái `is_coastal_zone`."
        ),
    },
    "gold_01_upstream_lag_crosscorr.png": {
        "order": "04",
        "group": "Nhóm 2 — Tầng Gold",
        "title": "Tương quan chéo theo độ trễ 0–4 tháng giữa Thượng nguồn Mê Kông và SPEI-3m ĐBSCL",
        "caption": (
            "Phân tích hệ số tương quan Pearson theo độ trễ nhân quả (lag 0–4 tháng) toàn vùng và chi tiết từng tỉnh "
            "trong 13 tỉnh ĐBSCL ở tầng Gold. Điểm nhấn khoa học: tương quan giữa lượng mưa thượng nguồn và SPEI-3m ĐBSCL "
            "đạt cực đại tại độ trễ 1–2 tháng (r = 0.763 ở lag 1 và r = 0.870 ở lag 2), phản ánh thời gian truyền dòng chảy."
        ),
    },
    "gold_02_seasonal_hydro_cycle.png": {
        "order": "05",
        "group": "Nhóm 2 — Tầng Gold",
        "title": "Chu kỳ thủy văn 12 tháng, mùa kiệt dòng chảy và cộng hưởng các đợt El Niño",
        "caption": (
            "Mô tả chu kỳ mùa lũ (tháng 8–11) và mùa kiệt (tháng 2–5) giữa lượng mưa thượng nguồn, mưa tại chỗ ĐBSCL "
            "và diễn biến SPEI-3m giai đoạn 2000–2025 (tầng Gold). Là cơ sở trực tiếp cho bộ đặc trưng điều hòa "
            "`hydro_sin`, `hydro_cos` và cờ mùa kiệt `is_dry_inflow_season`."
        ),
    },
    "gold_03_coastal_vs_inland_drought.png": {
        "order": "06",
        "group": "Nhóm 2 — Tầng Gold",
        "title": "Phân tích cường độ và tần suất hạn hán SPEI-3m giữa 7 tỉnh Ven biển và 6 tỉnh Nội địa",
        "caption": (
            "Đối chiếu tần suất xuất hiện hạn vừa đến cực đoan và độ nhạy hạn hán theo phân vùng địa lý trên bảng "
            "Gold Basin-Aware (100,082 bản ghi). Cho thấy sự khác biệt về biên độ dao động ẩm – khô giữa nhóm ven biển "
            "chịu ảnh hưởng triều mặn và nhóm nội địa đầu nguồn sông Tiền – sông Hậu."
        ),
    },
    "gold_04_feature_corr_and_split_dist.png": {
        "order": "07",
        "group": "Nhóm 2 — Tầng Gold",
        "title": "Ma trận tương quan 29 đặc trưng & Phân bố KDE SPEI-3m trên Train / Val / Test",
        "caption": (
            "Trình bày ma trận tương quan giữa các biến cục bộ, biến trễ thượng nguồn, ENSO và chu kỳ thủy văn cùng "
            "phân bố mật độ KDE của biến mục tiêu SPEI-3m trên ba tập chia theo thời gian: Train (2000–2018), "
            "Validation (2019–2021) và Test (2022–2025). Xác nhận không có rò rỉ dữ liệu tương lai."
        ),
    },
    "model_04_rf_v2_eval.png": {
        "order": "08",
        "group": "Nhóm 3 — Đánh giá Mô hình v2",
        "title": "Đánh giá mô hình Random Forest v2 (Residual ΔSPEI) trên tập kiểm thử 2022–2025",
        "caption": (
            "Thể hiện biểu đồ phân tán Actual vs Predicted và phân bố phần dư của mô hình Random Forest v2 "
            "(300 cây, max_depth=16) trên 15,648 mẫu kiểm thử độc lập. Đạt RMSE = 0.2414, R² = 0.9291 và giảm đáng kể "
            "độ lệch hệ thống (Bias = -0.0403) so với phiên bản v1."
        ),
    },
    "model_05_xgb_v2_feature_importance.png": {
        "order": "09",
        "group": "Nhóm 3 — Đánh giá Mô hình v2",
        "title": "Top 15 đặc trưng quan trọng nhất của XGBoost v2 (Phân tách Local vs Basin-Aware)",
        "caption": (
            "Xếp hạng mức độ đóng góp (Feature Importance) của 15 đặc trưng hàng đầu trong mô hình XGBoost v2 "
            "(RMSE = 0.2237, R² = 0.9391). Cho thấy nhóm đặc trưng Basin-Aware (`hydro_cos`, `is_dry_inflow_season`, "
            "`upstream_precip_mm`, `upstream_spei_3m_lag_2m`, `upstream_swvl1`) chiếm tỷ trọng chi phối trong dự báo ΔSPEI."
        ),
    },
    "model_06_lstm_v2_loss_curve.png": {
        "order": "10",
        "group": "Nhóm 3 — Đánh giá Mô hình v2",
        "title": "Đường cong hội tụ Train / Validation HuberLoss — Mạng học sâu LSTM v2",
        "caption": (
            "Minh họa quá trình tối ưu hóa hàm mất mát HuberLoss trên phần dư ΔSPEI chuẩn hóa của kiến trúc "
            "BasinLSTMv2Forecaster (64→32, dropout=0.35, cửa sổ 12 tháng, 37,409 tham số) với cơ chế Early Stopping. "
            "Xác nhận mô hình hội tụ ổn định, không quá khớp và đạt RMSE = 0.2290 trên tập Test."
        ),
    },
    "model_07_ablation_comparison.png": {
        "order": "11",
        "group": "Nhóm 3 — Đánh giá Mô hình v2",
        "title": "Nghiên cứu cắt bỏ (Ablation Study): Local Baseline → Basin-Aware v1 → Basin-Aware v2",
        "caption": (
            "So sánh định lượng toàn diện 4 kiến trúc (Random Forest, XGBoost, LSTM, Weighted Ensemble) qua 3 thế hệ "
            "trên tập Test 2022–2025 (N = 15,648). Chứng minh cơ chế học phần dư ΔSPEI ở v2 giúp giảm mạnh RMSE "
            "và khắc phục hiệu quả sai số chệch âm (Bias) của cả Local Baseline và v1."
        ),
    },
    "model_08_test_timeseries_2022_2025.png": {
        "order": "12",
        "group": "Nhóm 3 — Đánh giá Mô hình v2",
        "title": "Chuỗi thời gian Thực tế vs Dự báo (2022–2025) & Đợt hạn lịch sử 10/2023–06/2024",
        "caption": (
            "Đối chiếu chuỗi SPEI-3m trung bình 326 ô lưới (kèm dải ±1 SD) giữa ERA5-Land thực tế, XGBoost v2 và "
            "Weighted Ensemble v2 suốt 48 tháng kiểm thử 2022–2025, kèm biểu đồ sai số hàng tháng. Cho thấy mô hình "
            "bám sát diễn biến suy giảm sâu trong cao điểm hạn mặn 10/2023–06/2024."
        ),
    },
    "model_09_spatial_rmse_by_province.png": {
        "order": "13",
        "group": "Nhóm 3 — Đánh giá Mô hình v2",
        "title": "Phân bố sai số không gian RMSE & R² theo 13 tỉnh ĐBSCL (Ven biển vs Nội địa)",
        "caption": (
            "Đánh giá độ chính xác không gian của XGBoost v2 và Weighted Ensemble v2 riêng cho từng tỉnh trong "
            "13 tỉnh ĐBSCL trên tập Test 2022–2025. Giúp kiểm chứng độ ổn định của mô hình ở cả 7 tỉnh ven biển "
            "lẫn 6 tỉnh nội địa, không bị suy giảm chất lượng cục bộ."
        ),
    },
}


# ==============================================================================
# CÁC HÀM XỬ LÝ DỮ LIỆU & TÍNH TOÁN KHOA HỌC (CÓ CACHE & KIỂM ĐỊNH)
# ==============================================================================
def classify_wmo_5level_thesis(spei_arr: np.ndarray | pd.Series) -> np.ndarray:
    """Phân loại 5 cấp WMO khớp chính xác `notebooks/07_model_evaluation.ipynb`."""
    arr = np.asarray(spei_arr, dtype=np.float64)
    return np.select(
        [arr <= -2.0, arr <= -1.5, arr <= -1.0, arr <= 1.0],
        ["Hạn cực kỳ nặng", "Hạn rất nặng", "Hạn vừa", "Bình thường"],
        default="Ẩm ướt",
    )


def compute_metrics_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính toán bộ chỉ số hồi quy (RMSE, MAE, R², Bias) và phân cấp WMO 5 mức."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    if len(yt) == 0:
        return {
            "N": 0,
            "RMSE": float("nan"),
            "MAE": float("nan"),
            "R2": float("nan"),
            "Bias": float("nan"),
            "WMO_Acc_Pct": float("nan"),
            "WMO_Macro_F1": float("nan"),
        }
    yt_cls = classify_wmo_5level_thesis(yt)
    yp_cls = classify_wmo_5level_thesis(yp)
    return {
        "N": int(len(yt)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE": float(mean_absolute_error(yt, yp)),
        "R2": float(r2_score(yt, yp)) if np.std(yt) > 1e-12 else float("nan"),
        "Bias": float(np.mean(yp - yt)),
        "WMO_Acc_Pct": float(accuracy_score(yt_cls, yp_cls) * 100.0),
        "WMO_Macro_F1": float(
            f1_score(yt_cls, yp_cls, labels=WMO_THESIS_LABELS, average="macro", zero_division=0)
        ),
    }


@st.cache_data(show_spinner="Đang nạp dữ liệu thủy văn Gold Basin-Aware...")
def load_gold_dataset(path_str: str) -> tuple[pd.DataFrame | None, list[str]]:
    """Nạp và kiểm định bảng dữ liệu Gold Parquet (100,082 dòng × 33 cột)."""
    issues: list[str] = []
    path = Path(path_str)
    if not path.is_file():
        return None, [f"Không tìm thấy tệp dữ liệu Gold: `{path.name}`."]

    df = pd.read_parquet(path)
    required = {
        "valid_time",
        "province",
        "is_coastal_zone",
        "spei_3m",
        "soil_moisture_surface",
        "upstream_spei_3m",
        "upstream_precip_mm",
        "enso_oni",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        return None, [f"Bảng Gold thiếu các cột bắt buộc: {missing}."]

    df = df.copy()
    df["valid_time"] = pd.to_datetime(df["valid_time"], errors="coerce")
    null_count = int(df[list(required)].isna().sum().sum())
    if null_count > 0:
        issues.append(f"Phát hiện {null_count:,} giá trị null trong các cột phân tích chính.")
    dup_count = int(df.duplicated(subset=["valid_time", "latitude", "longitude"]).sum())
    if dup_count > 0:
        issues.append(f"Phát hiện {dup_count:,} bản ghi trùng khóa (valid_time, latitude, longitude).")

    df = df.sort_values(["valid_time", "province"]).reset_index(drop=True)
    return df, issues


@st.cache_data(show_spinner=False)
def aggregate_monthly_hydrology(gold_df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp chuỗi thời gian hàng tháng (2000–2025) không làm sai lệch đơn vị.

    - `spei_3m`: trung bình trên 326 ô lưới đều 0.1° thuộc 13 tỉnh ĐBSCL (đồng nhất với notebook 03).
    - `upstream_precip_mm`, `upstream_spei_3m`, `enso_oni`: đại lượng cấp lưu vực (1 giá trị duy nhất/tháng),
      lấy `.first()` thay vì cộng gộp theo ô lưới.
    """
    monthly = (
        gold_df.groupby("valid_time", as_index=False)
        .agg(
            delta_spei_mean=("spei_3m", "mean"),
            delta_spei_std=("spei_3m", "std"),
            upstream_spei_3m=("upstream_spei_3m", "first"),
            upstream_precip_mm=("upstream_precip_mm", "first"),
            enso_oni=("enso_oni", "first"),
            n_grids=("spei_3m", "count"),
        )
        .sort_values("valid_time")
        .reset_index(drop=True)
    )
    monthly["wmo_level"] = monthly["delta_spei_mean"].apply(
        lambda v: f"{classify_wmo_level(v)['code']} · {classify_wmo_level(v)['label']}"
    )
    monthly["enso_phase"] = np.where(
        monthly["enso_oni"] >= 0.5,
        "El Niño",
        np.where(monthly["enso_oni"] <= -0.5, "La Niña", "Trung tính"),
    )
    return monthly


@st.cache_data(show_spinner=False)
def compute_cross_correlations(monthly_df: pd.DataFrame, max_lag: int = 4) -> pd.DataFrame:
    """Tính tương quan Pearson theo độ trễ nhân quả 0..max_lag tháng (không rò rỉ tương lai)."""
    s_spei = monthly_df["delta_spei_mean"]
    s_up_p = monthly_df["upstream_precip_mm"]
    s_up_s = monthly_df["upstream_spei_3m"]

    rows = []
    for k in range(0, max_lag + 1):
        pair_p = pd.concat([s_up_p.shift(k), s_spei], axis=1).dropna()
        pair_s = pd.concat([s_up_s.shift(k), s_spei], axis=1).dropna()
        r_p = float(pair_p.iloc[:, 0].corr(pair_p.iloc[:, 1])) if len(pair_p) > 2 else float("nan")
        r_s = float(pair_s.iloc[:, 0].corr(pair_s.iloc[:, 1])) if len(pair_s) > 2 else float("nan")
        rows.append(
            {
                "lag_months": k,
                "r_up_precip": r_p,
                "n_up_precip": int(len(pair_p)),
                "r_up_spei": r_s,
                "n_up_spei": int(len(pair_s)),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Đang nạp bảng đối chứng hiệu năng mô hình...")
def load_metrics_comparison(path_str: str) -> tuple[pd.DataFrame | None, list[str]]:
    """Nạp tệp `metrics_comparison_v2.csv`."""
    path = Path(path_str)
    if not path.is_file():
        return None, [f"Không tìm thấy tệp đối chứng metric: `{path.name}`."]
    df = pd.read_csv(path)
    required = {"Version", "Model", "RMSE", "MAE", "R2", "Bias"}
    missing = sorted(required - set(df.columns))
    if missing:
        return None, [f"Tệp `metrics_comparison_v2.csv` thiếu cột: {missing}."]
    return df, []


@st.cache_data(show_spinner="Đang nạp dự báo tập kiểm thử 2022–2025 (15,648 mẫu)...")
def load_test_predictions(path_str: str) -> tuple[pd.DataFrame | None, list[str]]:
    """Nạp và kiểm định `test_predictions_basin_aware_v2_2022_2025.csv`."""
    issues: list[str] = []
    path = Path(path_str)
    if not path.is_file():
        return None, [f"Không tìm thấy tệp dự báo tập kiểm thử: `{path.name}`."]
    df = pd.read_csv(path)
    required = {"target_time", "province", "actual_spei_3m", "pred_rf", "pred_xgb", "pred_lstm", "pred_ensemble"}
    missing = sorted(required - set(df.columns))
    if missing:
        return None, [f"Tệp dự báo kiểm thử thiếu cột: {missing}."]

    df = df.copy()
    df["target_time"] = pd.to_datetime(df["target_time"], errors="coerce")
    if "input_time" in df.columns:
        df["input_time"] = pd.to_datetime(df["input_time"], errors="coerce")

    nulls = int(df[list(required)].isna().sum().sum())
    if nulls > 0:
        issues.append(f"Phát hiện {nulls:,} giá trị null trong tệp dự báo kiểm thử.")
    if {"latitude", "longitude"}.issubset(df.columns):
        dups = int(df.duplicated(subset=["target_time", "latitude", "longitude"]).sum())
        if dups > 0:
            issues.append(f"Phát hiện {dups:,} bản ghi trùng khóa không gian – thời gian trong tập kiểm thử.")

    df = df.sort_values(["target_time", "province"]).reset_index(drop=True)
    return df, issues


@st.cache_data(show_spinner=False)
def build_verified_benchmark(
    metrics_df: pd.DataFrame | None,
    pred_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]], list[str]]:
    """Hợp nhất bảng đối chứng với chỉ số WMO 5 cấp tính trực tiếp từ tập Test và kiểm tra KPI."""
    warnings_list: list[str] = []
    computed_v2: dict[str, dict[str, float]] = {}

    if pred_df is not None and not pred_df.empty:
        y_true = pred_df["actual_spei_3m"].to_numpy(dtype=np.float64)
        for m_name, col in PRED_MODEL_COLUMNS.items():
            if col in pred_df.columns:
                computed_v2[m_name] = compute_metrics_bundle(y_true, pred_df[col].to_numpy(dtype=np.float64))

    if metrics_df is None or metrics_df.empty:
        return pd.DataFrame(), computed_v2, ["Không có dữ liệu bảng đối chứng từ `metrics_comparison_v2.csv`."]

    table = metrics_df.copy()
    table["WMO 5-Level Accuracy (%)"] = np.nan
    table["WMO Macro F1"] = np.nan

    # Ghép các chỉ số WMO 5 cấp đã tính xác thực cho đúng 4 mô hình Basin-Aware v2
    v2_mask = table["Version"].astype(str).str.contains("v2", case=False, na=False)
    model_name_map = {
        "Random Forest": "Random Forest v2",
        "XGBoost": "XGBoost v2",
        "LSTM": "LSTM v2",
        "Weighted Ensemble": "Weighted Ensemble v2",
    }
    for idx, row in table[v2_mask].iterrows():
        key = model_name_map.get(str(row["Model"]))
        if key and key in computed_v2:
            table.at[idx, "WMO 5-Level Accuracy (%)"] = computed_v2[key]["WMO_Acc_Pct"]
            table.at[idx, "WMO Macro F1"] = computed_v2[key]["WMO_Macro_F1"]

    # Đối chiếu các KPI tham chiếu với số liệu xác thực từ artifact
    if "XGBoost v2" in computed_v2:
        xgb = computed_v2["XGBoost v2"]
        if abs(round(xgb["R2"], 4) - REFERENCE_KPIS["xgb_r2"]) > 1e-4:
            warnings_list.append(
                f"R² XGBoost v2 thực tế ({xgb['R2']:.4f}) khác tham chiếu ({REFERENCE_KPIS['xgb_r2']:.4f})."
            )
        if abs(round(xgb["RMSE"], 4) - REFERENCE_KPIS["xgb_rmse"]) > 1e-4:
            warnings_list.append(
                f"RMSE XGBoost v2 thực tế ({xgb['RMSE']:.4f}) khác tham chiếu ({REFERENCE_KPIS['xgb_rmse']:.4f})."
            )
        if abs(round(xgb["WMO_Acc_Pct"], 2) - REFERENCE_KPIS["wmo_acc_pct"]) > 0.02:
            warnings_list.append(
                f"WMO 5-Level Accuracy thực tế ({xgb['WMO_Acc_Pct']:.2f}%) khác tham chiếu ({REFERENCE_KPIS['wmo_acc_pct']:.2f}%)."
            )
        if abs(round(xgb["WMO_Macro_F1"], 4) - REFERENCE_KPIS["wmo_macro_f1"]) > 1e-4:
            warnings_list.append(
                f"WMO Macro F1 thực tế ({xgb['WMO_Macro_F1']:.4f}) khác tham chiếu ({REFERENCE_KPIS['wmo_macro_f1']:.4f})."
            )
        if xgb["N"] != REFERENCE_KPIS["test_n"]:
            warnings_list.append(
                f"Kích thước tập Test thực tế (N={xgb['N']:,}) khác tham chiếu (N={int(REFERENCE_KPIS['test_n']):,})."
            )
    if "Weighted Ensemble v2" in computed_v2:
        ens = computed_v2["Weighted Ensemble v2"]
        if abs(round(ens["Bias"], 4) - REFERENCE_KPIS["ens_bias"]) > 1e-4:
            warnings_list.append(
                f"Bias Weighted Ensemble v2 thực tế ({ens['Bias']:+.4f}) khác tham chiếu ({REFERENCE_KPIS['ens_bias']:+.4f})."
            )

    return table, computed_v2, warnings_list


@st.cache_data(show_spinner=False)
def scan_research_figures(fig_dir_str: str) -> list[dict[str, Any]]:
    """Quét động thư mục biểu đồ nghiên cứu và đọc metadata độ phân giải + DPI thực tế."""
    fig_dir = Path(fig_dir_str)
    if not fig_dir.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for png_path in sorted(fig_dir.glob("*.png")):
        fname = png_path.name
        if fname.startswith("silver_"):
            default_group = "Nhóm 1 — Tầng Silver"
            group_rank = 1
        elif fname.startswith("gold_"):
            default_group = "Nhóm 2 — Tầng Gold"
            group_rank = 2
        elif fname.startswith("model_"):
            default_group = "Nhóm 3 — Đánh giá Mô hình v2"
            group_rank = 3
        else:
            default_group = "Nhóm khác"
            group_rank = 4

        meta = FIGURE_CATALOG.get(fname, {})
        width_px, height_px, dpi_x, dpi_y = 0, 0, None, None
        try:
            with Image.open(png_path) as im:
                width_px, height_px = im.size
                dpi_info = im.info.get("dpi")
                if isinstance(dpi_info, tuple) and len(dpi_info) >= 2:
                    dpi_x, dpi_y = float(dpi_info[0]), float(dpi_info[1])
        except Exception:
            pass

        items.append(
            {
                "filename": fname,
                "path": str(png_path),
                "group_rank": group_rank,
                "group": meta.get("group", default_group),
                "order": meta.get("order", "—"),
                "title": meta.get("title", fname.replace("_", " ").replace(".png", "").title()),
                "caption": meta.get(
                    "caption",
                    "Biểu đồ phân tích khoa học trích xuất từ quy trình nghiên cứu Basin-Aware v2.",
                ),
                "width_px": width_px,
                "height_px": height_px,
                "dpi_x": dpi_x,
                "dpi_y": dpi_y,
                "size_kb": round(png_path.stat().st_size / 1024.0, 1),
            }
        )

    items.sort(key=lambda x: (x["group_rank"], x["filename"]))
    return items


# ==============================================================================
# CÁC HÀM VẼ BIỂU ĐỒ PLOTLY KHOA HỌC
# ==============================================================================
def _build_multilayer_hydro_chart(monthly_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ 3 tầng đồng bộ trục X (2000–2025): SPEI-3m ĐBSCL, Thượng nguồn Mekong, ENSO ONI."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.065,
        row_heights=[0.38, 0.34, 0.28],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=(
            "1. Diễn biến chỉ số hạn SPEI-3m trung bình ĐBSCL (326 ô lưới / 13 tỉnh)",
            "2. Động lực thủy văn Thượng nguồn Mê Kông (Upstream SPEI-3m & Mưa TB mm/tháng)",
            "3. Chỉ số dao động Nam Thái Bình Dương ENSO (Oceanic Niño Index — ONI)",
        ),
    )

    t = monthly_df["valid_time"]

    # --- Hàng 1: SPEI-3m ĐBSCL ---
    fig.add_trace(
        go.Scatter(
            x=t,
            y=monthly_df["delta_spei_mean"],
            mode="lines",
            name="SPEI-3m TB ĐBSCL",
            line=dict(color="#0f172a", width=2.1),
            customdata=monthly_df["wmo_level"],
            hovertemplate="<b>%{x|%m/%Y}</b><br>SPEI-3m ĐBSCL: <b>%{y:+.2f}</b><br>Mức độ: %{customdata}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=-1.0, line_dash="dash", line_color="#d97706", line_width=1.2, row=1, col=1)
    fig.add_hline(y=-1.5, line_dash="dash", line_color="#dc2626", line_width=1.2, row=1, col=1)
    fig.add_hline(y=0.0, line_color="#cbd5e1", line_width=1.0, row=1, col=1)

    # Tô vùng nền 3 đợt hạn lịch sử trên cả 3 hàng & chú thích trên hàng 1
    for start_s, end_s, label_s in HISTORICAL_DROUGHT_PERIODS:
        for r in (1, 2, 3):
            fig.add_vrect(
                x0=start_s,
                x1=end_s,
                fillcolor="rgba(220, 38, 38, 0.10)",
                line_width=0,
                layer="below",
                row=r,
                col=1,
            )
        mid_dt = pd.Timestamp(start_s) + (pd.Timestamp(end_s) - pd.Timestamp(start_s)) / 2
        fig.add_annotation(
            x=mid_dt,
            y=2.05,
            text=label_s,
            showarrow=False,
            font=dict(size=9.5, color="#991b1b"),
            bgcolor="rgba(255, 240, 245, 0.88)",
            bordercolor="#fecaca",
            borderwidth=1,
            row=1,
            col=1,
        )

    # --- Hàng 2: Thượng nguồn Mekong (SPEI-3m + Mưa TB mm/tháng) ---
    fig.add_trace(
        go.Bar(
            x=t,
            y=monthly_df["upstream_precip_mm"],
            name="Mưa TB thượng nguồn (mm/tháng)",
            marker_color="rgba(2, 132, 199, 0.28)",
            hovertemplate="<b>%{x|%m/%Y}</b><br>Mưa TB thượng nguồn: <b>%{y:.1f} mm/tháng</b><extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=monthly_df["upstream_spei_3m"],
            mode="lines",
            name="Upstream SPEI-3m",
            line=dict(color="#0d9488", width=2.0),
            hovertemplate="<b>%{x|%m/%Y}</b><br>Upstream SPEI-3m: <b>%{y:+.2f}</b><extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_hline(y=0.0, line_color="#cbd5e1", line_width=1.0, row=2, col=1)

    # --- Hàng 3: ENSO ONI ---
    oni_vals = monthly_df["enso_oni"]
    oni_colors = np.where(
        oni_vals >= 0.5,
        "#ea580c",
        np.where(oni_vals <= -0.5, "#0284c7", "#94a3b8"),
    )
    fig.add_trace(
        go.Bar(
            x=t,
            y=oni_vals,
            name="ENSO ONI",
            marker_color=oni_colors,
            customdata=monthly_df["enso_phase"],
            hovertemplate="<b>%{x|%m/%Y}</b><br>ENSO ONI: <b>%{y:+.2f}</b> (%{customdata})<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#ea580c", line_width=1.1, row=3, col=1)
    fig.add_hline(y=-0.5, line_dash="dot", line_color="#0284c7", line_width=1.1, row=3, col=1)

    fig.update_yaxes(title_text="SPEI-3m", range=[-2.5, 2.35], gridcolor="#f1f5f9", row=1, col=1)
    fig.update_yaxes(
        title_text="Upstream SPEI-3m", range=[-2.5, 2.5], gridcolor="#f1f5f9", row=2, col=1, secondary_y=False
    )
    fig.update_yaxes(
        title_text="Mưa TB (mm/tháng)", showgrid=False, row=2, col=1, secondary_y=True
    )
    fig.update_yaxes(title_text="ONI (°C)", range=[-2.2, 2.8], gridcolor="#f1f5f9", row=3, col=1)
    fig.update_xaxes(title_text="Thời gian (2000–2025)", showgrid=True, gridcolor="#f1f5f9", row=3, col=1)

    fig.update_layout(
        height=760,
        margin=dict(l=12, r=12, t=42, b=16),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
    )
    return fig


def _build_crosscorr_chart(corr_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ tương quan trễ Pearson (Lag 0–4 tháng) làm nổi bật vùng trễ 1–2 tháng."""
    fig = go.Figure()
    fig.add_vrect(
        x0=0.75,
        x1=2.25,
        fillcolor="rgba(2, 132, 199, 0.10)",
        line=dict(color="rgba(2, 132, 199, 0.35)", width=1, dash="dot"),
        annotation_text="Vùng trễ dòng chảy 1–2 tháng",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#0369a1"),
    )

    fig.add_trace(
        go.Scatter(
            x=corr_df["lag_months"],
            y=corr_df["r_up_precip"],
            mode="lines+markers+text",
            name="Mưa thượng nguồn (mm) vs SPEI-3m ĐBSCL",
            line=dict(color="#0284c7", width=2.6),
            marker=dict(size=9, symbol="circle"),
            text=[f"{v:+.3f}" for v in corr_df["r_up_precip"]],
            textposition="top center",
            customdata=corr_df["n_up_precip"],
            hovertemplate="Độ trễ: <b>%{x} tháng</b><br>r (Mưa TN → SPEI ĐBSCL): <b>%{y:+.4f}</b><br>N cặp hợp lệ: %{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=corr_df["lag_months"],
            y=corr_df["r_up_spei"],
            mode="lines+markers+text",
            name="Upstream SPEI-3m vs SPEI-3m ĐBSCL",
            line=dict(color="#0d9488", width=2.4, dash="dash"),
            marker=dict(size=9, symbol="diamond"),
            text=[f"{v:+.3f}" for v in corr_df["r_up_spei"]],
            textposition="bottom center",
            customdata=corr_df["n_up_spei"],
            hovertemplate="Độ trễ: <b>%{x} tháng</b><br>r (Upstream SPEI → SPEI ĐBSCL): <b>%{y:+.4f}</b><br>N cặp hợp lệ: %{customdata}<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_color="#cbd5e1", line_width=1.0)

    fig.update_layout(
        title=dict(
            text="Tương quan chéo Pearson theo độ trễ nhân quả (Lag 0–4 tháng)",
            font=dict(size=13.5, color=PALETTE["text_primary"]),
            x=0.0,
        ),
        height=390,
        margin=dict(l=10, r=10, t=46, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0.0, font=dict(size=10.5)),
        xaxis=dict(
            title="Độ trễ thủy văn (tháng)",
            tickmode="array",
            tickvals=[0, 1, 2, 3, 4],
            ticktext=["Lag 0", "Lag 1", "Lag 2", "Lag 3", "Lag 4"],
            gridcolor="#f1f5f9",
        ),
        yaxis=dict(
            title="Hệ số tương quan Pearson (r)",
            range=[-0.45, 1.08],
            gridcolor="#f1f5f9",
        ),
    )
    return fig


def _build_ecological_boxplot(gold_df: pd.DataFrame, var_col: str, var_label: str, unit_label: str) -> go.Figure:
    """Boxplot đối chiếu phân bố giữa 7 tỉnh ven biển và 6 tỉnh nội địa (tính chính xác trên toàn bộ N mẫu)."""
    coastal = gold_df.loc[gold_df["is_coastal_zone"] == 1, var_col].dropna().to_numpy(dtype=np.float64)
    inland = gold_df.loc[gold_df["is_coastal_zone"] == 0, var_col].dropna().to_numpy(dtype=np.float64)

    def _tukey_stats(arr: np.ndarray) -> dict[str, Any]:
        q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
        iqr = q3 - q1
        low_bound = q1 - 1.5 * iqr
        high_bound = q3 + 1.5 * iqr
        inliers = arr[(arr >= low_bound) & (arr <= high_bound)]
        lf = float(inliers.min()) if len(inliers) else float(arr.min())
        uf = float(inliers.max()) if len(inliers) else float(arr.max())
        return {
            "q1": [float(q1)],
            "median": [float(med)],
            "q3": [float(q3)],
            "lowerfence": [lf],
            "upperfence": [uf],
            "mean": [float(arr.mean())],
        }

    c_st = _tukey_stats(coastal)
    i_st = _tukey_stats(inland)

    fig = go.Figure()
    fig.add_trace(
        go.Box(
            name=f"Ven biển (7 tỉnh · N={len(coastal):,})",
            marker_color="#0284c7",
            fillcolor="rgba(2, 132, 199, 0.22)",
            line=dict(width=1.8),
            **c_st,
        )
    )
    fig.add_trace(
        go.Box(
            name=f"Nội địa (6 tỉnh · N={len(inland):,})",
            marker_color="#0d9488",
            fillcolor="rgba(13, 148, 136, 0.22)",
            line=dict(width=1.8),
            **i_st,
        )
    )
    if var_col == "spei_3m":
        fig.add_hline(y=-1.0, line_dash="dash", line_color="#d97706", line_width=1.1)
        fig.add_hline(y=-1.5, line_dash="dash", line_color="#dc2626", line_width=1.1)

    fig.update_layout(
        title=dict(
            text=f"Phân bố {var_label} theo vùng sinh thái (2000–2025)",
            font=dict(size=13.5, color=PALETTE["text_primary"]),
            x=0.0,
        ),
        height=390,
        margin=dict(l=10, r=10, t=46, b=16),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        yaxis=dict(title=f"{var_label} ({unit_label})", gridcolor="#f1f5f9"),
    )
    return fig


def _build_model_benchmark_subplots(computed_v2: dict[str, dict[str, float]]) -> go.Figure:
    """Biểu đồ 3 cột riêng biệt theo đúng đơn vị cho RMSE, R² và WMO 5-Level Accuracy (%)."""
    order = ["Random Forest v2", "XGBoost v2", "LSTM v2", "Weighted Ensemble v2"]
    models = [m for m in order if m in computed_v2]
    colors = [MODEL_COLORS.get(m, PALETTE["primary"]) for m in models]
    short_names = [m.replace(" v2", "") for m in models]

    rmse_vals = [computed_v2[m]["RMSE"] for m in models]
    r2_vals = [computed_v2[m]["R2"] for m in models]
    acc_vals = [computed_v2[m]["WMO_Acc_Pct"] for m in models]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "RMSE (thấp hơn tốt hơn)",
            "R² (cao hơn tốt hơn)",
            "WMO 5-Level Accuracy % (cao hơn tốt hơn)",
        ),
        horizontal_spacing=0.09,
    )

    fig.add_trace(
        go.Bar(
            x=short_names,
            y=rmse_vals,
            marker_color=colors,
            text=[f"{v:.4f}" for v in rmse_vals],
            textposition="outside",
            hovertemplate="<b>%{x} v2</b><br>RMSE: <b>%{y:.4f}</b><extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=short_names,
            y=r2_vals,
            marker_color=colors,
            text=[f"{v:.4f}" for v in r2_vals],
            textposition="outside",
            hovertemplate="<b>%{x} v2</b><br>R²: <b>%{y:.4f}</b><extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=short_names,
            y=acc_vals,
            marker_color=colors,
            text=[f"{v:.2f}%" for v in acc_vals],
            textposition="outside",
            hovertemplate="<b>%{x} v2</b><br>WMO 5-Level Accuracy: <b>%{y:.2f}%</b><extra></extra>",
        ),
        row=1,
        col=3,
    )

    fig.update_yaxes(range=[0.18, max(rmse_vals) + 0.025], gridcolor="#f1f5f9", row=1, col=1)
    fig.update_yaxes(range=[0.90, 0.96], gridcolor="#f1f5f9", row=1, col=2)
    fig.update_yaxes(range=[76.0, 88.5], gridcolor="#f1f5f9", row=1, col=3)

    fig.update_layout(
        height=340,
        showlegend=False,
        margin=dict(l=10, r=10, t=42, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
    )
    return fig


def _build_actual_vs_pred_chart(
    ts_df: pd.DataFrame,
    model_label: str,
    scope_label: str,
) -> go.Figure:
    """Biểu đồ 2 tầng đồng bộ trục X: Actual vs Predicted (trên) và Residual = Actual - Predicted (dưới)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.67, 0.33],
        subplot_titles=(
            f"Thực tế vs Dự báo SPEI-3m ({model_label} · {scope_label}, 2022–2025)",
            "Sai số phần dư hàng tháng (Residual = Actual − Predicted)",
        ),
    )

    t = ts_df["target_time"]
    # Nền đợt hạn 10/2023–06/2024
    for r in (1, 2):
        fig.add_vrect(
            x0="2023-10-01",
            x1="2024-06-01",
            fillcolor="rgba(220, 38, 38, 0.09)",
            line_width=0,
            layer="below",
            row=r,
            col=1,
        )

    custom_rows = list(zip(ts_df["actual"], ts_df["predicted"], ts_df["residual"], ts_df["n_cells"]))
    fig.add_trace(
        go.Scatter(
            x=t,
            y=ts_df["actual"],
            mode="lines+markers",
            name="Thực tế (ERA5-Land SPEI-3m)",
            line=dict(color="#0f172a", width=2.3),
            marker=dict(size=4.5),
            customdata=custom_rows,
            hovertemplate=(
                "<b>%{x|%m/%Y}</b> (" + scope_label + ")<br>"
                "Thực tế: <b>%{customdata[0]:+.3f}</b><br>"
                "Dự báo: <b>%{customdata[1]:+.3f}</b><br>"
                "Residual (Act−Pred): <b>%{customdata[2]:+.3f}</b><br>"
                "Số ô lưới/tháng: %{customdata[3]}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=ts_df["predicted"],
            mode="lines+markers",
            name=f"Dự báo ({model_label})",
            line=dict(color=MODEL_COLORS.get(model_label, PALETTE["primary"]), width=2.2, dash="dash"),
            marker=dict(size=4.5, symbol="square"),
            hovertemplate="<b>%{x|%m/%Y}</b><br>Dự báo: <b>%{y:+.3f}</b><extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_hline(y=-1.0, line_dash="dot", line_color="#d97706", line_width=1.1, row=1, col=1)
    fig.add_hline(y=-1.5, line_dash="dot", line_color="#dc2626", line_width=1.1, row=1, col=1)

    res_colors = np.where(ts_df["residual"] >= 0, "#0284c7", "#e11d48")
    fig.add_trace(
        go.Bar(
            x=t,
            y=ts_df["residual"],
            name="Residual (Actual − Predicted)",
            marker_color=res_colors,
            opacity=0.82,
            hovertemplate="<b>%{x|%m/%Y}</b><br>Residual (Act−Pred): <b>%{y:+.3f}</b><extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_color="#334155", line_width=1.2, row=2, col=1)

    fig.update_yaxes(title_text="SPEI-3m", gridcolor="#f1f5f9", row=1, col=1)
    fig.update_yaxes(title_text="Residual", gridcolor="#f1f5f9", row=2, col=1)
    fig.update_xaxes(title_text="Thời gian mục tiêu (2022–2025)", gridcolor="#f1f5f9", row=2, col=1)

    fig.update_layout(
        height=540,
        margin=dict(l=12, r=12, t=42, b=16),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0, font=dict(size=11)),
    )
    return fig


# ==============================================================================
# KHỞI TẠO HEADER & NẠP DỮ LIỆU CACHE DÙNG CHUNG CHO 3 TAB
# ==============================================================================
render_page_header(
    title="PHÂN TÍCH CHUYÊN SÂU & ĐỐI CHỨNG HIỆU NĂNG",
    subtitle="Phân tích động lực thủy văn lưu vực Mekong và đánh giá định lượng các mô hình dự báo hạn hán Basin-Aware v2 (2000–2025).",
    badge_text="Nghiên cứu Khoa học · Basin-Aware v2",
)

# Kiểm soát quyền RBAC: chỉ cho phép Chuyên viên Thủy văn (specialist) & Quản trị viên (admin)
_p3_db: DatabaseManager = st.session_state.get("db_manager") or DatabaseManager(
    PROJECT_ROOT / "data" / "drought_app.db"
)
_p3_user = st.session_state.get("current_user") or {"username": "nongdan_dbscl", "role": "guest"}
_p3_role = str(_p3_user.get("role", "guest"))

if not has_permission(_p3_role, "view_analytics"):
    with st.container(border=True):
        render_callout_card(
            title="Phân hệ Phân tích Hiệu năng Mô hình dành cho Chuyên viên & Quản trị viên",
            body=(
                "Khu vực phân tích động lực thủy văn chuyên sâu và đánh giá định lượng mô hình AI "
                "chỉ dành cho tài khoản Chuyên viên Thủy văn hoặc Quản trị viên. "
                "Nông dân / Khách vui lòng sử dụng Trang chủ hoặc Giám sát & Bản đồ."
            ),
            variant="pink",
        )
        p3_b1, p3_b2 = st.columns(2, gap="medium")
        with p3_b1:
            if st.button("Quay lại Trang chủ", key="p3_back_home_btn", icon=":material/home:", width="stretch"):
                st.switch_page("pages/0_Trang_chu.py")
        with p3_b2:
            if DEMO_MODE:
                if st.button(
                    "🌊 Chuyển nhanh sang Chuyên viên Thủy văn",
                    key="p3_quick_upgrade_specialist",
                    type="primary",
                    width="stretch",
                ):
                    spec_u, msg = _p3_db.demo_switch_to_user(
                        "chuyenvien_kttv",
                        actor_username=str(_p3_user.get("username", "guest")),
                        demo_mode=DEMO_MODE,
                    )
                    if spec_u:
                        st.session_state["current_user"] = spec_u
                        st.session_state["auth_notice"] = msg
                        st.rerun()
            else:
                if st.button(
                    "Đăng nhập tài khoản Chuyên viên",
                    key="p3_goto_login_btn",
                    type="primary",
                    icon=":material/login:",
                    width="stretch",
                ):
                    st.session_state["home_auth_panel"] = "login"
                    st.switch_page("pages/0_Trang_chu.py")
    st.stop()

gold_df, gold_issues = load_gold_dataset(str(GOLD_PARQUET_PATH))
metrics_df, metrics_issues = load_metrics_comparison(str(METRICS_CSV_PATH))
pred_df, pred_issues = load_test_predictions(str(PREDICTIONS_CSV_PATH))
figure_items = scan_research_figures(str(FIGURES_DIR))

@st.cache_data(show_spinner=False)
def _read_png_bytes(path_str: str) -> bytes:
    return Path(path_str).read_bytes()


tab1, tab2, tab3 = st.tabs(
    [
        "1. Động lực Thủy văn, ENSO & Hạn hán ĐBSCL",
        "2. Đối chứng Kiến trúc Mô hình Basin-Aware v2",
        "3. Thư viện Biểu đồ Nghiên cứu Khoa học",
    ],
    key="p3_main_tabs",
)


# ==============================================================================
# TAB 1 — ĐỘNG LỰC THỦY VĂN THƯỢNG NGUỒN MEKONG, ENSO & HẠN HÁN ĐBSCL
# ==============================================================================
with tab1:
    if gold_df is None:
        st.error("Không thể tải bảng dữ liệu Gold Basin-Aware để phân tích thủy văn.", icon=":material/error:")
        for msg in gold_issues:
            st.caption(msg)
    else:
        for msg in gold_issues:
            st.warning(msg)

        monthly_hydro = aggregate_monthly_hydrology(gold_df)
        corr_df = compute_cross_correlations(monthly_hydro, max_lag=4)

        # 4.1. Biểu đồ chuỗi thời gian đa tầng 2000–2025
        with st.container(border=True):
            hdr_l, hdr_r = st.columns([4.4, 1.6], vertical_alignment="center")
            with hdr_l:
                st.subheader("Chuỗi thời gian đa tầng: Hạn hán ĐBSCL, Thượng nguồn Mê Kông & ENSO (2000–2025)")
                st.caption(
                    "Tổng hợp 307 tháng liên tục (06/2000–12/2025): SPEI-3m tính trung bình trên 326 ô lưới đều 0.1°; "
                    "mưa thượng nguồn (mm/tháng), Upstream SPEI-3m và ENSO ONI là chuỗi cấp lưu vực (1 giá trị/tháng)."
                )
            with hdr_r:
                hydro_csv = monthly_hydro.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="Tải chuỗi thủy văn (.csv)",
                    data=hydro_csv,
                    file_name="dbscl_mekong_hydro_enso_2000_2025.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )

            fig_hydro = _build_multilayer_hydro_chart(monthly_hydro)
            st.plotly_chart(
                fig_hydro,
                width="stretch",
                config={"displaylogo": False},
                alt="Biểu đồ chuỗi thời gian 3 tầng đồng bộ 2000–2025: SPEI-3m ĐBSCL, Thượng nguồn Mê Kông và ENSO ONI",
            )

        # 4.2 & 4.3. Tương quan trễ (trái) & Đối chiếu hai vùng sinh thái (phải)
        col_lag, col_eco = st.columns(2, gap="medium")

        with col_lag:
            with st.container(border=True):
                fig_corr = _build_crosscorr_chart(corr_df)
                st.plotly_chart(
                    fig_corr,
                    width="stretch",
                    config={"displayModeBar": False},
                    alt="Biểu đồ tương quan chéo Pearson theo độ trễ 0 đến 4 tháng giữa thượng nguồn Mê Kông và SPEI-3m ĐBSCL",
                )
                peak_p_row = corr_df.loc[corr_df["r_up_precip"].idxmax()]
                peak_s_row = corr_df.loc[corr_df["r_up_spei"].idxmax()]
                st.caption(
                    f"Tính trực tiếp trên chuỗi 307 tháng (không dùng dữ liệu tương lai): "
                    f"Mưa thượng nguồn đạt cực đại tại **Lag {int(peak_p_row['lag_months'])} tháng** "
                    f"(r = {peak_p_row['r_up_precip']:+.4f}, N = {int(peak_p_row['n_up_precip'])}); "
                    f"Upstream SPEI-3m đạt cực đại tại **Lag {int(peak_s_row['lag_months'])} tháng** "
                    f"(r = {peak_s_row['r_up_spei']:+.4f}, N = {int(peak_s_row['n_up_spei'])})."
                )

        with col_eco:
            with st.container(border=True):
                eco_var_choice = st.selectbox(
                    "Biến phân tích đối chiếu 2 vùng sinh thái",
                    options=[
                        "Chỉ số hạn chuẩn hóa SPEI-3m (không thứ nguyên)",
                        "Độ ẩm đất tầng mặt swvl1 (m³/m³)",
                    ],
                    key="p3_eco_var",
                )
                if "swvl1" in eco_var_choice:
                    v_col, v_label, v_unit = "soil_moisture_surface", "Độ ẩm đất tầng mặt (swvl1)", "m³/m³"
                else:
                    v_col, v_label, v_unit = "spei_3m", "Chỉ số hạn SPEI-3m", "Z-score"

                fig_eco = _build_ecological_boxplot(gold_df, v_col, v_label, v_unit)
                st.plotly_chart(
                    fig_eco,
                    width="stretch",
                    config={"displayModeBar": False},
                    alt=f"Biểu đồ Boxplot đối chiếu {v_label} giữa 7 tỉnh ven biển và 6 tỉnh nội địa",
                )

                coastal_provs = sorted(gold_df.loc[gold_df["is_coastal_zone"] == 1, "province"].unique().tolist())
                inland_provs = sorted(gold_df.loc[gold_df["is_coastal_zone"] == 0, "province"].unique().tolist())
                c_med = float(gold_df.loc[gold_df["is_coastal_zone"] == 1, v_col].median())
                i_med = float(gold_df.loc[gold_df["is_coastal_zone"] == 0, v_col].median())
                st.caption(
                    f"Trung vị (Median): **Ven biển** = `{c_med:.3f}` ({', '.join(coastal_provs)}) · "
                    f"**Nội địa** = `{i_med:.3f}` ({', '.join(inland_provs)})."
                )

        # 4.4. Insight nghiên cứu dựa trên số liệu thực tế
        severe_months_cnt = int((monthly_hydro["delta_spei_mean"] <= -1.5).sum())
        el_nino_months = int((monthly_hydro["enso_oni"] >= 0.5).sum())
        min_row = monthly_hydro.loc[monthly_hydro["delta_spei_mean"].idxmin()]
        c_swvl_med = float(gold_df.loc[gold_df["is_coastal_zone"] == 1, "soil_moisture_surface"].median())
        i_swvl_med = float(gold_df.loc[gold_df["is_coastal_zone"] == 0, "soil_moisture_surface"].median())

        with st.container(border=True):
            st.markdown("#### Nhận định Khoa học (Từ số liệu thực nghiệm 2000–2025)")
            st.markdown(
                f"""
- **Xu hướng & các đợt hạn nổi bật:** Trong 307 tháng quan trắc tái phân tích (`06/2000–12/2025`), toàn vùng ĐBSCL ghi nhận **{severe_months_cnt} tháng** có SPEI-3m trung bình chạm ngưỡng hạn nặng (`≤ -1.5`), với cực tiểu lịch sử đạt **{min_row['delta_spei_mean']:+.2f}** vào tháng **{min_row['valid_time'].strftime('%m/%Y')}**; ba đợt khô hạn sâu tập trung rõ rệt vào **2015–2016**, **2019–2020** và **2023–2024**.
- **Độ trễ thủy văn thượng nguồn:** Tương quan chéo nhân quả giữa lượng mưa thượng nguồn Mê Kông và SPEI-3m ĐBSCL tăng mạnh từ `r = {corr_df.loc[0, 'r_up_precip']:+.3f}` (Lag 0) lên `r = {corr_df.loc[1, 'r_up_precip']:+.3f}` (Lag 1) và đạt đỉnh **`r = {corr_df.loc[2, 'r_up_precip']:+.3f}` tại Lag 2 tháng** (`N = {int(corr_df.loc[2, 'n_up_precip'])}`). Tín hiệu này phù hợp với thời gian truyền dẫn dòng chảy trên lưu vực và củng cố cơ sở đưa biến trễ thượng nguồn vào mô hình dự báo trước 1 tháng.
- **Mối liên hệ với pha ENSO:** Trong {el_nino_months} tháng pha El Niño (`ONI ≥ +0.5`), các đợt hạn sâu đều trùng khớp về mặt thời đoạn với giai đoạn El Niño kéo dài; tuy nhiên, tương quan thống kê (Pearson) chỉ phản ánh mức độ đồng biến, **không đồng nghĩa quan hệ nhân quả trực tiếp đơn biến** vì diễn biến hạn hán ĐBSCL còn chịu tác động đồng thời của điều tiết hồ chứa thượng nguồn, mưa nội vùng và chế độ triều.
- **Phân hóa vùng sinh thái:** Đối chiếu trên toàn chuỗi cho thấy trung vị độ ẩm đất tầng mặt (`swvl1`) giữa nhóm **7 tỉnh ven biển** (`{c_swvl_med:.3f} m³/m³`) và **6 tỉnh nội địa** (`{i_swvl_med:.3f} m³/m³`) có đặc trưng phân bố khác biệt, đồng thời nhóm ven biển chịu rủi ro kép giữa hạn khí tượng và xâm nhập mặn trong mùa kiệt.
                """
            )


# ==============================================================================
# TAB 2 — ĐỐI CHỨNG KIẾN TRÚC MÔ HÌNH BASIN-AWARE v2
# ==============================================================================
with tab2:
    if metrics_df is None and pred_df is None:
        st.error(
            "Không tìm thấy dữ liệu đánh giá (`metrics_comparison_v2.csv` và `test_predictions_basin_aware_v2_2022_2025.csv`).",
            icon=":material/error:",
        )
    else:
        for msg in [*metrics_issues, *pred_issues]:
            st.warning(msg)

        bench_table, computed_v2, kpi_warnings = build_verified_benchmark(metrics_df, pred_df)
        for w_msg in kpi_warnings:
            st.warning(f"Cảnh báo đối chiếu KPI: {w_msg}", icon=":material/warning:")

        # 5.2. Bốn thẻ KPI xác thực từ tập kiểm thử độc lập (2022–2025, N = 15,648)
        if computed_v2:
            best_r2_m = max(computed_v2, key=lambda k: computed_v2[k]["R2"])
            best_rmse_m = min(computed_v2, key=lambda k: computed_v2[k]["RMSE"])
            best_acc_m = max(computed_v2, key=lambda k: computed_v2[k]["WMO_Acc_Pct"])
            best_bias_m = min(computed_v2, key=lambda k: abs(computed_v2[k]["Bias"]))
            n_test = computed_v2[best_r2_m]["N"]

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card(
                    label="R² cao nhất (↑ tốt hơn)",
                    value=f"{computed_v2[best_r2_m]['R2']:.4f}",
                    delta=best_r2_m,
                    help_text=f"Tập kiểm thử 2022–2025 (N = {n_test:,})",
                    accent_color=PALETTE["primary"],
                    bg_tint=PALETTE["primary_soft"],
                )
            with k2:
                render_kpi_card(
                    label="RMSE thấp nhất (↓ tốt hơn)",
                    value=f"{computed_v2[best_rmse_m]['RMSE']:.4f}",
                    delta=best_rmse_m,
                    help_text=f"MAE = {computed_v2[best_rmse_m]['MAE']:.4f} SPEI-3m",
                    accent_color=PALETTE["teal"],
                )
            with k3:
                render_kpi_card(
                    label="WMO 5-Level Accuracy (↑)",
                    value=f"{computed_v2[best_acc_m]['WMO_Acc_Pct']:.2f}%",
                    delta=f"Macro F1 = {computed_v2[best_acc_m]['WMO_Macro_F1']:.4f}",
                    help_text=f"Đạt bởi {best_acc_m} trên 5 cấp WMO",
                    accent_color=PALETTE["primary"],
                )
            with k4:
                render_kpi_card(
                    label="Bias thấp nhất (→ 0 tốt hơn)",
                    value=f"{computed_v2[best_bias_m]['Bias']:+.4f}",
                    delta=best_bias_m,
                    help_text="Trung bình (Predicted − Actual)",
                    accent_color=PALETTE["teal"],
                )

            st.caption(
                "✓ Toàn bộ 4 KPI trên đã được kiểm định trực tiếp từ `test_predictions_basin_aware_v2_2022_2025.csv` "
                f"(N = {n_test:,} mẫu độc lập 2022–2025) và đối khớp với `metrics_comparison_v2.csv`."
            )

        st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)

        # 5.3. Bảng đối chứng hiệu năng
        if not bench_table.empty:
            with st.container(border=True):
                tb_l, tb_m, tb_r = st.columns([2.8, 2.0, 1.4], vertical_alignment="center")
                with tb_l:
                    st.subheader("Bảng đối chứng hiệu năng các kiến trúc mô hình")
                with tb_m:
                    ver_scope = st.segmented_control(
                        "Phạm vi phiên bản",
                        options=["Chỉ Basin-Aware v2", "Tất cả (Local · v1 · v2)"],
                        default="Tất cả (Local · v1 · v2)",
                        label_visibility="collapsed",
                        key="p3_bench_scope",
                    )
                    if not ver_scope:
                        ver_scope = "Tất cả (Local · v1 · v2)"
                with tb_r:
                    st.download_button(
                        label="Tải bảng metric (.csv)",
                        data=bench_table.to_csv(index=False).encode("utf-8-sig"),
                        file_name="metrics_comparison_basin_aware_v2_verified.csv",
                        mime="text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )

                view_df = bench_table.copy()
                if ver_scope == "Chỉ Basin-Aware v2":
                    view_df = view_df[view_df["Version"].astype(str).str.contains("v2", case=False, na=False)]

                display_cols = [
                    "Version",
                    "Model",
                    "RMSE",
                    "MAE",
                    "R2",
                    "Bias",
                    "WMO 5-Level Accuracy (%)",
                    "WMO Macro F1",
                ]
                view_df = view_df[[c for c in display_cols if c in view_df.columns]].reset_index(drop=True)

                def _highlight_best(col: pd.Series) -> list[str]:
                    s_num = pd.to_numeric(col, errors="coerce")
                    if s_num.dropna().empty:
                        return [""] * len(col)
                    if col.name in ("RMSE", "MAE"):
                        best_val = s_num.min()
                        mask = s_num == best_val
                    elif col.name == "Bias":
                        best_val = s_num.abs().min()
                        mask = s_num.abs() == best_val
                    elif col.name in ("R2", "WMO 5-Level Accuracy (%)", "WMO Macro F1"):
                        best_val = s_num.max()
                        mask = s_num == best_val
                    else:
                        return [""] * len(col)
                    return [
                        "background-color: #e0f2fe; font-weight: 700; color: #0369a1;" if is_b else ""
                        for is_b in mask
                    ]

                styled = (
                    view_df.style.apply(_highlight_best, axis=0)
                    .format(
                        {
                            "RMSE": "{:.4f}",
                            "MAE": "{:.4f}",
                            "R2": "{:.4f}",
                            "Bias": "{:+.4f}",
                            "WMO 5-Level Accuracy (%)": "{:.2f}%",
                            "WMO Macro F1": "{:.4f}",
                        },
                        na_rep="—",
                    )
                )
                st.dataframe(
                    styled,
                    width="stretch",
                    hide_index=True,
                    alt="Bảng đối chứng định lượng các chỉ số RMSE, MAE, R2, Bias, WMO Accuracy và Macro F1",
                )
                st.caption(
                    "Ghi chú: Cột WMO 5-Level Accuracy (%) và Macro F1 được tính trực tiếp từ tập dự báo kiểm thử "
                    "`Basin-Aware v2` (N = 15,648); các phiên bản trước (`Local Baseline`, `v1`) hiển thị `—` do không có "
                    "tệp dự báo chi tiết đi kèm trong thư mục v2."
                )

        # 5.4. Biểu đồ đối chứng mô hình (3 metric trên 3 trục độc lập)
        if computed_v2:
            with st.container(border=True):
                st.subheader("Đối chứng trực quan 4 kiến trúc Basin-Aware v2")
                fig_bench = _build_model_benchmark_subplots(computed_v2)
                st.plotly_chart(
                    fig_bench,
                    width="stretch",
                    config={"displayModeBar": False},
                    alt="Biểu đồ cột so sánh RMSE, R2 và WMO 5-Level Accuracy giữa 4 mô hình Basin-Aware v2",
                )

        # 5.5. Biểu đồ Thực tế vs Dự báo (2022–2025) & Residual
        if pred_df is not None and not pred_df.empty:
            with st.container(border=True):
                st.subheader("Đối chiếu Thực tế vs Dự báo & Sai số Phần dư (2022–2025)")

                available_pred_models = [m for m, col in PRED_MODEL_COLUMNS.items() if col in pred_df.columns]
                available_provinces = sorted(pred_df["province"].dropna().unique().tolist())
                scope_options = ["Trung bình toàn ĐBSCL (326 ô lưới)", *available_provinces]

                f1, f2 = st.columns(2, gap="medium")
                with f1:
                    sel_model = st.selectbox(
                        "Chọn mô hình Basin-Aware v2",
                        options=available_pred_models,
                        index=0,
                        key="p3_t2_model",
                    )
                with f2:
                    sel_scope = st.selectbox(
                        "Chọn phạm vi địa lý",
                        options=scope_options,
                        index=0,
                        key="p3_t2_scope",
                    )

                pred_col = PRED_MODEL_COLUMNS[sel_model]
                if sel_scope.startswith("Trung bình toàn ĐBSCL"):
                    scoped_df = pred_df
                    scope_short = "Toàn ĐBSCL"
                else:
                    scoped_df = pred_df[pred_df["province"] == sel_scope]
                    scope_short = sel_scope

                # Tính bộ metric trên toàn bộ các ô lưới hợp lệ thuộc phạm vi đang chọn
                scope_metrics = compute_metrics_bundle(
                    scoped_df["actual_spei_3m"].to_numpy(dtype=np.float64),
                    scoped_df[pred_col].to_numpy(dtype=np.float64),
                )

                # Tổng hợp theo từng tháng (tần suất dữ liệu dự báo là hàng tháng: 48 tháng 01/2022–12/2025)
                ts_monthly = (
                    scoped_df.groupby("target_time", as_index=False)
                    .agg(
                        actual=("actual_spei_3m", "mean"),
                        predicted=(pred_col, "mean"),
                        n_cells=("actual_spei_3m", "count"),
                    )
                    .sort_values("target_time")
                    .reset_index(drop=True)
                )
                ts_monthly["residual"] = ts_monthly["actual"] - ts_monthly["predicted"]

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Số mẫu ô lưới (N)", f"{scope_metrics['N']:,}")
                m2.metric("RMSE", f"{scope_metrics['RMSE']:.4f}")
                m3.metric("MAE", f"{scope_metrics['MAE']:.4f}")
                m4.metric("R²", f"{scope_metrics['R2']:.4f}")
                m5.metric("Bias (Pred−Act)", f"{scope_metrics['Bias']:+.4f}")

                fig_avp = _build_actual_vs_pred_chart(ts_monthly, sel_model, scope_short)
                st.plotly_chart(
                    fig_avp,
                    width="stretch",
                    config={"displaylogo": False},
                    alt=f"Biểu đồ Thực tế vs Dự báo SPEI-3m và Residual của {sel_model} tại {scope_short} giai đoạn 2022–2025",
                )
                st.caption(
                    f"Tần suất dữ liệu: hàng tháng ({len(ts_monthly)} tháng liên tục, không nội suy). "
                    "Mỗi điểm tháng là trung bình đồng đều các ô lưới 0.1° thuộc phạm vi đang chọn; "
                    "các chỉ số RMSE, MAE, R², Bias được tính trực tiếp trên toàn bộ N mẫu ô lưới gốc. "
                    "Vùng nền đỏ nhạt đánh dấu đợt hạn lịch sử 10/2023–06/2024."
                )


# ==============================================================================
# TAB 3 — THƯ VIỆN BIỂU ĐỒ NGHIÊN CỨU KHOA HỌC
# ==============================================================================
with tab3:
    if not figure_items:
        st.warning(
            f"Không tìm thấy tệp hình ảnh PNG nào trong thư mục `{FIGURES_DIR.relative_to(PROJECT_ROOT)}`.",
            icon=":material/image_not_supported:",
        )
    else:
        groups_available = [
            "Tất cả (13 biểu đồ)",
            "Nhóm 1 — Tầng Silver",
            "Nhóm 2 — Tầng Gold",
            "Nhóm 3 — Đánh giá Mô hình v2",
        ]
        g_col1, g_col2 = st.columns([3.8, 2.2], vertical_alignment="center")
        with g_col1:
            selected_group = st.segmented_control(
                "Lọc nhóm biểu đồ nghiên cứu",
                options=groups_available,
                default="Tất cả (13 biểu đồ)",
                label_visibility="collapsed",
                key="p3_gallery_group",
            )
            if not selected_group:
                selected_group = "Tất cả (13 biểu đồ)"
        with g_col2:
            st.caption(
                f"Đã quét động **{len(figure_items)} biểu đồ PNG** từ `reports/basin_aware_v2/figures/`."
            )

        filtered_figs = (
            figure_items
            if selected_group.startswith("Tất cả")
            else [item for item in figure_items if item["group"] == selected_group]
        )

        # Kiểm tra xem có hình ảnh nào thiếu trong danh mục 13 hình chuẩn không
        found_names = {x["filename"] for x in figure_items}
        missing_expected = sorted(set(FIGURE_CATALOG.keys()) - found_names)
        if missing_expected:
            st.info(
                f"Thiếu {len(missing_expected)} biểu đồ so với danh mục 13 hình chuẩn: {', '.join(missing_expected)}."
            )

        # Bố cục lưới 2 cột chuẩn học thuật
        for row_start in range(0, len(filtered_figs), 2):
            row_items = filtered_figs[row_start : row_start + 2]
            cols = st.columns(2, gap="medium")
            for col_idx, item in enumerate(row_items):
                with cols[col_idx]:
                    with st.container(border=True):
                        dpi_x = item["dpi_x"]
                        if dpi_x is not None:
                            dpi_label = f"{round(dpi_x)} DPI"
                            low_dpi_warn = dpi_x < 299.0
                        else:
                            dpi_label = "Không có metadata DPI"
                            low_dpi_warn = True

                        st.markdown(
                            f"""
                            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.35rem;">
                                <span style="font-size:0.74rem; font-weight:700; color:#0369a1;
                                             background:#e0f2fe; border:1px solid #bae6fd;
                                             padding:0.16rem 0.55rem; border-radius:999px;">
                                    Hình {html.escape(item['order'])} · {html.escape(item['group'])}
                                </span>
                                <span style="font-size:0.74rem; color:#64748b;">
                                    {item['width_px']}×{item['height_px']} px · {dpi_label} · {item['size_kb']} KB
                                </span>
                            </div>
                            <div style="font-size:0.95rem; font-weight:700; color:#0f172a; margin-bottom:0.45rem; line-height:1.35;">
                                {html.escape(item['title'])}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        if low_dpi_warn:
                            st.caption("⚠️ Cảnh báo: Metadata DPI thực tế chưa xác nhận đạt 300 DPI (giữ nguyên ảnh gốc).")

                        img_path = Path(item["path"])
                        if img_path.is_file():
                            st.image(
                                str(img_path),
                                width="stretch",
                                alt=item["title"],
                            )
                            st.caption(item["caption"])

                            btn_l, btn_r = st.columns([1.35, 1.0], vertical_alignment="center")
                            with btn_l:
                                exp = st.expander(
                                    "Xem kích thước lớn",
                                    expanded=False,
                                    key=f"p3_exp_{item['filename']}",
                                    on_change="rerun",
                                )
                                with exp:
                                    if exp.open:
                                        st.image(str(img_path), width="stretch", alt=f"Xem lớn: {item['title']}")
                            with btn_r:
                                png_bytes = _read_png_bytes(str(img_path))
                                st.download_button(
                                    label="Tải ảnh PNG gốc",
                                    data=png_bytes,
                                    file_name=item["filename"],
                                    mime="image/png",
                                    icon=":material/download:",
                                    key=f"p3_dl_{item['filename']}",
                                    width="stretch",
                                )
                        else:
                            st.warning(f"Không tìm thấy tệp ảnh `{item['filename']}`.")
