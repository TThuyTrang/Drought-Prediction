"""Step 03: Pipeline Cập nhật Dữ liệu, Kiểm định, Suy luận Định kỳ & Phát Cảnh báo Nông dân (MLOps).

Kiến trúc 5 bước chuẩn sản xuất (lũy đẳng + ghi nguyên tử):
    1. Incremental Data Ingestion (`live` qua Copernicus CDS API + NOAA ONI hoặc `simulate` kiểm thử).
    2. Feature Engineering & Data Quality Gate (326 ô lưới, 0 NaN/Inf, SPEI-3m ∈ [-4.5, 4.5]).
    3. Batch Inference với bộ mô hình Champion (`models/basin_aware_v2/` qua `future_forecaster.py`).
    4. Alert Matching & Dispatch Queue đối chiếu `farmer_subscriptions` -> `alert_dispatches`.
    5. Structured Logging & Observability ghi bảng `pipeline_runs` trong `data/drought_app.db`.

Usage:
    uv run python scripts/03_monthly_auto_update.py --mode simulate --dry-run
    uv run python scripts/03_monthly_auto_update.py --mode simulate
    uv run python scripts/03_monthly_auto_update.py --mode live
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for entry in (str(PROJECT_ROOT), str(SRC_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from drought_prediction.analytics.recommendations import (  # noqa: E402
    COASTAL_PROVINCES,
    format_province_name,
    get_farmer_advisory,
)
from drought_prediction.analytics.vietnam_calendar_news import (  # noqa: E402
    get_vietnam_calendar_info,
)
from drought_prediction.database.db_manager import DatabaseManager  # noqa: E402
from drought_prediction.models.future_forecaster import (  # noqa: E402
    BASIN_V2_FEATURES,
    DEFAULT_GOLD_PARQUET,
    DEFAULT_MODELS_DIR,
    DRY_INFLOW_MONTHS,
    run_scenario_forecast,
)

EXPECTED_GRID_CELLS = 326
SPEI_MIN_BOUND = -4.5
SPEI_MAX_BOUND = 4.5

DEFAULT_FORECAST_DIR = PROJECT_ROOT / "data" / "gold" / "drought_forecasting"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "drought_app.db"
LEGACY_GOLD_PARQUET = PROJECT_ROOT / "data" / "gold" / "features" / "gold_drought_features.parquet"
LEGACY_GOLD_CSV = PROJECT_ROOT / "data" / "gold" / "features" / "gold_drought_features.csv"
UPSTREAM_POLY_PATH = PROJECT_ROOT / "data" / "silver" / "boundaries" / "mekong_upstream_polygon.geojson"
NOAA_ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
CDS_DATASET = "reanalysis-era5-land-monthly-means"
CDS_AREA = [23.5, 97.5, 8.0, 108.5]  # [North, West, South, East] bao trùm ĐBSCL + Thượng nguồn Mê Kông
CDS_VARIABLES = [
    "2m_temperature",
    "total_precipitation",
    "potential_evaporation",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_3",
]
HISTORICAL_REF_CUTOFF = pd.Timestamp("2026-01-01")
NOAA_SEASON_TO_MONTH: dict[str, int] = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12,
}


class CDSLicenceNotAcceptedError(RuntimeError):
    """Ngoại lệ khi tài khoản CDS chưa bấm Accept Terms of Use cho bộ dữ liệu ERA5-Land."""


class CDSDataUnavailableError(RuntimeError):
    """Ngoại lệ khi tháng mục tiêu chưa được công bố trên Copernicus CDS."""
LEGACY_GOLD_COLS: list[str] = [
    "valid_time",
    "year",
    "month",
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
]


def _get_catch_up_end_month() -> pd.Timestamp:
    """Xác định tháng chốt gần nhất so với thời gian thực hiện tại."""
    now = datetime.now()
    if now.day >= 25:
        return pd.Timestamp(year=now.year, month=now.month, day=1)
    prev_m = 12 if now.month == 1 else now.month - 1
    prev_y = now.year - 1 if now.month == 1 else now.year
    return pd.Timestamp(year=prev_y, month=prev_m, day=1)


def _sync_gold_files_atomically(working_gold: pd.DataFrame, gold_path: Path) -> None:
    """Ghi đồng bộ nguyên tử cả Gold Basin-Aware và Gold features (parquet + csv) nếu tồn tại."""
    _atomic_write_parquet(working_gold, Path(gold_path))
    # Chỉ đồng bộ các file legacy trong data/gold/features/ khi đang ghi vào đường dẫn Gold chính thức
    if Path(gold_path).resolve() == DEFAULT_GOLD_PARQUET.resolve():
        available_legacy_cols = [c for c in LEGACY_GOLD_COLS if c in working_gold.columns]
        legacy_df = working_gold[available_legacy_cols].copy()
        if LEGACY_GOLD_PARQUET.parent.is_dir():
            _atomic_write_parquet(legacy_df, LEGACY_GOLD_PARQUET)
            if LEGACY_GOLD_CSV.exists():
                _atomic_write_csv(legacy_df, LEGACY_GOLD_CSV)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("03_monthly_auto_update")


def _atomic_write_parquet(df: pd.DataFrame, target_path: Path) -> None:
    """Ghi file Parquet nguyên tử qua file `.tmp` rồi thay thế bằng `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, target_path)


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    """Ghi file CSV (UTF-8-SIG) nguyên tử qua file `.tmp`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    os.replace(tmp_path, target_path)


def _parse_target_month(latest_ts: pd.Timestamp, target_month_arg: str | None) -> pd.Timestamp:
    if target_month_arg and target_month_arg.strip():
        return pd.Timestamp(f"{target_month_arg.strip()}-01")
    return latest_ts + pd.offsets.MonthBegin(1)


def _has_cdsapi_credentials() -> bool:
    if os.environ.get("CDSAPI_KEY"):
        return True
    rc_path = Path.home() / ".cdsapirc"
    if rc_path.is_file():
        content = rc_path.read_text(encoding="utf-8", errors="ignore")
        return "key:" in content
    return False


def _fetch_noaa_oni_table(timeout: int = 30) -> dict[pd.Timestamp, float]:
    """Tải bảng chỉ số ENSO ONI thật từ NOAA CPC (oni.ascii.txt)."""
    req = urllib.request.Request(
        NOAA_ONI_URL,
        headers={"User-Agent": "DroughtLens-MLOps/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_text = resp.read().decode("utf-8", errors="ignore")

    oni_map: dict[pd.Timestamp, float] = {}
    for line in raw_text.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[0] == "SEAS":
            continue
        seas, yr_str, anom_str = parts[0].strip(), parts[1].strip(), parts[3].strip()
        m_num = NOAA_SEASON_TO_MONTH.get(seas)
        if m_num is None:
            continue
        try:
            ts = pd.Timestamp(year=int(yr_str), month=m_num, day=1)
            val = float(anom_str)
            if math.isfinite(val):
                oni_map[ts] = val
        except ValueError:
            continue
    return oni_map


def _resolve_oni_for_month(
    target_ts: pd.Timestamp,
    oni_table: dict[pd.Timestamp, float],
    fallback_oni: float,
) -> float:
    """Lấy giá trị NOAA ONI của tháng mục tiêu; nếu NOAA trễ 1 tháng thì carry-forward giá trị mới nhất."""
    if target_ts in oni_table:
        return float(oni_table[target_ts])
    prior_dates = sorted(ts for ts in oni_table if ts < target_ts)
    if prior_dates:
        latest_pub = prior_dates[-1]
        val = float(oni_table[latest_pub])
        logger.warning(
            "[NOAA ONI] Tháng %s chưa có trên NOAA CPC; sử dụng giá trị công bố gần nhất (%s: %+.2f).",
            target_ts.strftime("%Y-%m"),
            latest_pub.strftime("%Y-%m"),
            val,
        )
        return val
    logger.warning(
        "[NOAA ONI] Không đọc được bảng NOAA CPC cho tháng %s; giữ nguyên ONI tháng liền trước (%+.2f).",
        target_ts.strftime("%Y-%m"),
        fallback_oni,
    )
    return float(fallback_oni)


def _download_and_extract_era5_month(
    target_ts: pd.Timestamp,
    grid_ref_df: pd.DataFrame,
) -> dict[str, Any]:
    """Tải ERA5-Land monthly thật qua Copernicus CDS API cho 1 tháng và quy đổi đơn vị vật lý."""
    import cdsapi
    import geopandas as gpd
    import regionmask
    import xarray as xr

    target_str = target_ts.strftime("%Y-%m")
    days_in_month = int(target_ts.days_in_month)
    request_payload = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": CDS_VARIABLES,
        "year": [f"{target_ts.year:04d}"],
        "month": [f"{target_ts.month:02d}"],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": CDS_AREA,
    }

    with tempfile.TemporaryDirectory(prefix="era5_live_") as tmpdir:
        tmp_path = Path(tmpdir)
        download_path = tmp_path / f"era5_land_{target_ts.strftime('%Y_%m')}.nc"
        logger.info("[CDS API] Đang tải ERA5-Land monthly tháng %s (area=%s)...", target_str, CDS_AREA)
        try:
            client = cdsapi.Client(quiet=True)
            client.retrieve(CDS_DATASET, request_payload, str(download_path))
        except Exception as exc:
            err_lower = str(exc).lower()
            if "403" in err_lower or "licence" in err_lower or "license" in err_lower or "terms" in err_lower:
                raise CDSLicenceNotAcceptedError(
                    f"Copernicus CDS trả về lỗi 403 / chưa chấp nhận điều khoản sử dụng (Required licences not accepted): {exc}. "
                    "Vui lòng mở https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means?tab=download#manage-licences "
                    "và bấm Accept Terms rồi chạy lại."
                ) from exc
            if any(
                tok in err_lower
                for tok in ("400", "404", "no data", "not available", "empty", "no matching", "invalid request", "bad request")
            ):
                raise CDSDataUnavailableError(
                    f"Dữ liệu ERA5-Land monthly tháng {target_str} chưa được công bố trên Copernicus CDS ({exc})."
                ) from exc
            raise CDSDataUnavailableError(
                f"Không thể tải ERA5-Land tháng {target_str} từ Copernicus CDS ({exc})."
            ) from exc

        if not download_path.is_file() or download_path.stat().st_size == 0:
            raise CDSDataUnavailableError(f"Tệp tải về từ CDS cho tháng {target_str} rỗng hoặc không tồn tại.")

        # Xử lý dự phòng nếu CDS đóng gói thành tệp zip chứa .nc
        nc_file = download_path
        if zipfile.is_zipfile(download_path):
            with zipfile.ZipFile(download_path, "r") as zf:
                nc_members = [m for m in zf.namelist() if m.endswith(".nc")]
                if not nc_members:
                    raise CDSDataUnavailableError(f"Gói zip từ CDS tháng {target_str} không chứa tệp NetCDF.")
                zf.extract(nc_members[0], path=tmp_path)
                nc_file = tmp_path / nc_members[0]

        with xr.open_dataset(nc_file, engine="netcdf4") as ds:
            # Chuẩn hóa tên chiều thời gian và chọn lát cắt đầu tiên
            time_dim = "valid_time" if "valid_time" in ds.dims else ("time" if "time" in ds.dims else None)
            ds_slice = ds.isel({time_dim: 0}) if time_dim is not None else ds
            if "expver" in ds_slice.dims:
                ds_slice = ds_slice.isel(expver=0)

            lat_name = "latitude" if "latitude" in ds_slice.coords else "lat"
            lon_name = "longitude" if "longitude" in ds_slice.coords else "lon"

            # Quy đổi đơn vị vật lý khớp 100% với notebooks/02_silver_transformation.ipynb
            temp_c = ds_slice["t2m"] - 273.15
            precip_mm = xr.where(ds_slice["tp"] * 1000.0 * days_in_month > 0.0, ds_slice["tp"] * 1000.0 * days_in_month, 0.0)
            pet_mm = xr.where(np.abs(ds_slice["pev"]) * 1000.0 * days_in_month > 0.0, np.abs(ds_slice["pev"]) * 1000.0 * days_in_month, 0.0)
            wb_mm = precip_mm - pet_mm
            swvl1 = ds_slice["swvl1"]
            swvl3 = ds_slice["swvl3"]

            # 1) Trích xuất đúng 326 cặp (latitude, longitude) của ĐBSCL bằng .sel(..., method="nearest")
            lats_da = xr.DataArray(grid_ref_df["latitude"].to_numpy(dtype=np.float64), dims="points")
            lons_da = xr.DataArray(grid_ref_df["longitude"].to_numpy(dtype=np.float64), dims="points")
            sel_kw = {lat_name: lats_da, lon_name: lons_da, "method": "nearest"}

            grid_temp = temp_c.sel(**sel_kw).to_numpy().astype(np.float64)
            grid_precip = precip_mm.sel(**sel_kw).to_numpy().astype(np.float64)
            grid_pet = pet_mm.sel(**sel_kw).to_numpy().astype(np.float64)
            grid_wb = wb_mm.sel(**sel_kw).to_numpy().astype(np.float64)
            grid_swvl1 = swvl1.sel(**sel_kw).to_numpy().astype(np.float64)
            grid_swvl3 = swvl3.sel(**sel_kw).to_numpy().astype(np.float64)

            # Kiểm tra NaN cho các ô ven biển (nếu có thì nội suy từ ô đất liền lân cận gần nhất)
            nan_mask = (
                np.isnan(grid_temp)
                | np.isnan(grid_precip)
                | np.isnan(grid_wb)
                | np.isnan(grid_swvl1)
                | np.isnan(grid_swvl3)
            )
            if nan_mask.any():
                valid_idx = np.where(~nan_mask)[0]
                if len(valid_idx) == 0:
                    raise CDSDataUnavailableError(f"Toàn bộ 326 ô lưới ĐBSCL tháng {target_str} đều NaN trong tệp CDS.")
                ref_lats = grid_ref_df["latitude"].to_numpy(dtype=np.float64)
                ref_lons = grid_ref_df["longitude"].to_numpy(dtype=np.float64)
                for bad_i in np.where(nan_mask)[0]:
                    dists = (ref_lats[valid_idx] - ref_lats[bad_i]) ** 2 + (ref_lons[valid_idx] - ref_lons[bad_i]) ** 2
                    nn = valid_idx[int(np.argmin(dists))]
                    grid_temp[bad_i] = grid_temp[nn]
                    grid_precip[bad_i] = grid_precip[nn]
                    grid_pet[bad_i] = grid_pet[nn]
                    grid_wb[bad_i] = grid_wb[nn]
                    grid_swvl1[bad_i] = grid_swvl1[nn]
                    grid_swvl3[bad_i] = grid_swvl3[nn]
                logger.warning(
                    "[CDS API] Đã nội suy %d ô ven biển có NaN từ ô đất liền lân cận (tháng %s).",
                    int(nan_mask.sum()),
                    target_str,
                )

            # 2) Thượng nguồn Mê Kông: cắt theo đa giác regionmask (fallback bounding box Lat [10,23], Lon [98,108])
            if UPSTREAM_POLY_PATH.is_file():
                up_gdf = gpd.read_file(UPSTREAM_POLY_PATH)
                up_gdf = up_gdf.set_crs("EPSG:4326") if up_gdf.crs is None else up_gdf.to_crs("EPSG:4326")
                up_mask = regionmask.mask_geopandas(up_gdf, ds_slice[lon_name], ds_slice[lat_name]) == 0
                up_precip_mean = float(precip_mm.where(up_mask).mean(skipna=True).item())
                up_pet_mean = float(pet_mm.where(up_mask).mean(skipna=True).item())
                up_swvl1_mean = float(swvl1.where(up_mask).mean(skipna=True).item())
            else:
                logger.warning("[CDS API] Không thấy %s; dùng fallback bounding box thượng nguồn.", UPSTREAM_POLY_PATH)
                lat_c = ds_slice[lat_name]
                lon_c = ds_slice[lon_name]
                bbox_mask = (lat_c >= 10.0) & (lat_c <= 23.0) & (lon_c >= 98.0) & (lon_c <= 108.0)
                up_precip_mean = float(precip_mm.where(bbox_mask).mean(skipna=True).item())
                up_pet_mean = float(pet_mm.where(bbox_mask).mean(skipna=True).item())
                up_swvl1_mean = float(swvl1.where(bbox_mask).mean(skipna=True).item())

    return {
        "temp_mean_celsius": grid_temp,
        "precip_monthly_mm": grid_precip,
        "pet_monthly_mm": grid_pet,
        "water_balance_mm": grid_wb,
        "soil_moisture_surface": grid_swvl1,
        "soil_moisture_rootzone": grid_swvl3,
        "upstream_precip_mm": up_precip_mean,
        "upstream_pet_mm": up_pet_mean,
        "upstream_swvl1": up_swvl1_mean,
    }


def _build_live_gold_month_rows(
    working_gold: pd.DataFrame,
    target_ts: pd.Timestamp,
    era5_data: dict[str, Any],
    oni_val: float,
) -> pd.DataFrame:
    """Tính đầy đủ 33 cột tầng Gold chuẩn (Z-score SPI/SPEI-3m theo lịch sử thật, lags 1-3, mùa vụ)."""
    ref_df = (
        working_gold[working_gold["valid_time"] <= HISTORICAL_REF_CUTOFF]
        .sort_values(["latitude", "longitude", "valid_time"])
        .copy()
    )
    if ref_df.empty:
        ref_df = working_gold.sort_values(["latitude", "longitude", "valid_time"]).copy()

    # Tham số chuẩn hóa Z-score 3 tháng theo từng ô lưới trên chuỗi lịch sử thật
    ref_grp = ref_df.groupby(["latitude", "longitude"], sort=False)
    ref_df["_pr_roll3"] = ref_grp["precip_monthly_mm"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    ref_df["_wb_roll3"] = ref_grp["water_balance_mm"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    grid_stats = (
        ref_df.groupby(["latitude", "longitude"], as_index=False)
        .agg(
            pr_mean=("_pr_roll3", "mean"),
            pr_std=("_pr_roll3", "std"),
            wb_mean=("_wb_roll3", "mean"),
            wb_std=("_wb_roll3", "std"),
        )
    )

    # Tham số chuẩn hóa Z-score 3 tháng cho Thượng nguồn Mê Kông
    up_ref = (
        ref_df.drop_duplicates(subset=["valid_time"])
        .sort_values("valid_time")
        .reset_index(drop=True)
    )
    up_wb_roll3 = (up_ref["upstream_precip_mm"] - up_ref["upstream_pet_mm"]).rolling(3, min_periods=3).sum()
    up_wb_mean = float(up_wb_roll3.mean())
    up_wb_std = float(up_wb_roll3.std())

    # Lấy các lát cắt t-1, t-2, t-3 từ working_gold để tính cửa sổ trượt 3 tháng & biến trễ nhân quả
    t_m1 = target_ts - pd.offsets.MonthBegin(1)
    t_m2 = target_ts - pd.offsets.MonthBegin(2)
    t_m3 = target_ts - pd.offsets.MonthBegin(3)

    s_m1 = working_gold[working_gold["valid_time"] == t_m1].sort_values(["latitude", "longitude"]).reset_index(drop=True)
    s_m2 = working_gold[working_gold["valid_time"] == t_m2].sort_values(["latitude", "longitude"]).reset_index(drop=True)
    s_m3 = working_gold[working_gold["valid_time"] == t_m3].sort_values(["latitude", "longitude"]).reset_index(drop=True)
    if len(s_m1) != EXPECTED_GRID_CELLS or len(s_m2) != EXPECTED_GRID_CELLS or len(s_m3) != EXPECTED_GRID_CELLS:
        raise ValueError(
            f"Thiếu dữ liệu liền trước ({t_m3:%Y-%m}..{t_m1:%Y-%m}) để tính biến trễ 3 tháng cho {target_ts:%Y-%m}."
        )

    out = s_m1[["latitude", "longitude", "province", "is_coastal_zone"]].copy()
    out = out.merge(grid_stats, on=["latitude", "longitude"], how="left")

    out["valid_time"] = target_ts
    out["year"] = int(target_ts.year)
    out["month"] = int(target_ts.month)
    out["temp_mean_celsius"] = era5_data["temp_mean_celsius"]
    out["precip_monthly_mm"] = era5_data["precip_monthly_mm"]
    out["water_balance_mm"] = era5_data["water_balance_mm"]
    out["soil_moisture_surface"] = era5_data["soil_moisture_surface"]
    out["soil_moisture_rootzone"] = era5_data["soil_moisture_rootzone"]

    # Tính SPI-3m và SPEI-3m tại chỗ (tổng 3 tháng: t, t-1, t-2)
    pr_roll_new = out["precip_monthly_mm"].to_numpy() + s_m1["precip_monthly_mm"].to_numpy() + s_m2["precip_monthly_mm"].to_numpy()
    wb_roll_new = out["water_balance_mm"].to_numpy() + s_m1["water_balance_mm"].to_numpy() + s_m2["water_balance_mm"].to_numpy()
    out["spi_3m"] = (pr_roll_new - out["pr_mean"].to_numpy()) / (out["pr_std"].to_numpy() + 1e-6)
    out["spei_3m"] = (wb_roll_new - out["wb_mean"].to_numpy()) / (out["wb_std"].to_numpy() + 1e-6)

    # Biến trễ nhân quả tại chỗ (1m, 2m)
    out["precip_lag_1m"] = s_m1["precip_monthly_mm"].to_numpy()
    out["precip_lag_2m"] = s_m2["precip_monthly_mm"].to_numpy()
    out["spei_3m_lag_1m"] = s_m1["spei_3m"].to_numpy()
    out["spei_3m_lag_2m"] = s_m2["spei_3m"].to_numpy()

    # Thượng nguồn Mê Kông & upstream_spei_3m
    up_p_t = float(era5_data["upstream_precip_mm"])
    up_pet_t = float(era5_data["upstream_pet_mm"])
    up_sw_t = float(era5_data["upstream_swvl1"])
    up_wb_t = up_p_t - up_pet_t
    up_wb_m1 = float(s_m1["upstream_precip_mm"].iloc[0]) - float(s_m1["upstream_pet_mm"].iloc[0])
    up_wb_m2 = float(s_m2["upstream_precip_mm"].iloc[0]) - float(s_m2["upstream_pet_mm"].iloc[0])
    up_spei_t = (up_wb_t + up_wb_m1 + up_wb_m2 - up_wb_mean) / (up_wb_std + 1e-6)

    out["upstream_precip_mm"] = up_p_t
    out["upstream_pet_mm"] = up_pet_t
    out["upstream_swvl1"] = up_sw_t
    out["upstream_spei_3m"] = float(up_spei_t)
    out["upstream_precip_lag_1m"] = float(s_m1["upstream_precip_mm"].iloc[0])
    out["upstream_precip_lag_2m"] = float(s_m2["upstream_precip_mm"].iloc[0])
    out["upstream_precip_lag_3m"] = float(s_m3["upstream_precip_mm"].iloc[0])
    out["upstream_spei_3m_lag_1m"] = float(s_m1["upstream_spei_3m"].iloc[0])
    out["upstream_spei_3m_lag_2m"] = float(s_m2["upstream_spei_3m"].iloc[0])

    # ENSO ONI & biến trễ (1m, 2m)
    out["enso_oni"] = float(oni_val)
    out["enso_oni_lag_1m"] = float(s_m1["enso_oni"].iloc[0])
    out["enso_oni_lag_2m"] = float(s_m2["enso_oni"].iloc[0])

    # Đặc trưng mùa vụ thủy văn
    m_num = int(target_ts.month)
    out["hydro_sin"] = float(np.sin(2.0 * np.pi * m_num / 12.0))
    out["hydro_cos"] = float(np.cos(2.0 * np.pi * m_num / 12.0))
    out["is_dry_inflow_season"] = 1 if m_num in DRY_INFLOW_MONTHS else 0

    out = out.drop(columns=["pr_mean", "pr_std", "wb_mean", "wb_std"])

    # Khớp chính xác thứ tự 33 cột & dtypes với working_gold
    ordered = out[list(working_gold.columns)].copy()
    for col in working_gold.columns:
        try:
            if pd.api.types.is_integer_dtype(working_gold[col].dtype):
                ordered[col] = ordered[col].astype(working_gold[col].dtype)
            elif pd.api.types.is_float_dtype(working_gold[col].dtype):
                ordered[col] = ordered[col].astype(working_gold[col].dtype)
        except Exception:
            pass
    return ordered.reset_index(drop=True)


def _simulate_next_month_rows(gold_df: pd.DataFrame, target_ts: pd.Timestamp) -> pd.DataFrame:
    """Tạo bản ghi mô phỏng vật lý cho tháng kế tiếp dựa trên xu thế gần nhất + chu kỳ mùa vụ."""
    latest_ts = gold_df["valid_time"].max()
    last_slice = gold_df[gold_df["valid_time"] == latest_ts].copy()
    same_month_hist = gold_df[gold_df["month"] == int(target_ts.month)]

    rng = np.random.default_rng(seed=int(target_ts.strftime("%Y%m")))
    sim = last_slice.copy()
    sim["valid_time"] = target_ts
    sim["year"] = int(target_ts.year)
    sim["month"] = int(target_ts.month)

    # Trộn nhẹ xu thế tháng gần nhất (65%) + trung bình khí hậu cùng tháng (35%) để giữ tính mùa vụ
    if not same_month_hist.empty:
        clim = (
            same_month_hist.groupby(["latitude", "longitude"], as_index=False)
            .agg(
                clim_temp=("temp_mean_celsius", "mean"),
                clim_precip=("precip_monthly_mm", "mean"),
                clim_swvl1=("soil_moisture_surface", "mean"),
                clim_swvl_root=("soil_moisture_rootzone", "mean"),
                clim_wb=("water_balance_mm", "mean"),
                clim_up_precip=("upstream_precip_mm", "mean"),
                clim_up_pet=("upstream_pet_mm", "mean"),
                clim_up_swvl1=("upstream_swvl1", "mean"),
            )
        )
        sim = sim.merge(clim, on=["latitude", "longitude"], how="left")
        sim["temp_mean_celsius"] = (
            0.65 * sim["temp_mean_celsius"] + 0.35 * sim["clim_temp"].fillna(sim["temp_mean_celsius"])
            + rng.normal(0.0, 0.15, size=len(sim))
        )
        sim["precip_monthly_mm"] = np.clip(
            0.60 * sim["precip_monthly_mm"] + 0.40 * sim["clim_precip"].fillna(sim["precip_monthly_mm"])
            + rng.normal(0.0, 4.0, size=len(sim)),
            0.0,
            None,
        )
        sim["soil_moisture_surface"] = np.clip(
            0.65 * sim["soil_moisture_surface"] + 0.35 * sim["clim_swvl1"].fillna(sim["soil_moisture_surface"]),
            0.05,
            0.55,
        )
        sim["soil_moisture_rootzone"] = np.clip(
            0.65 * sim["soil_moisture_rootzone"] + 0.35 * sim["clim_swvl_root"].fillna(sim["soil_moisture_rootzone"]),
            0.05,
            0.55,
        )
        sim["water_balance_mm"] = (
            0.65 * sim["water_balance_mm"] + 0.35 * sim["clim_wb"].fillna(sim["water_balance_mm"])
        )
        sim["upstream_precip_mm"] = float(
            max(
                0.0,
                0.60 * float(sim["upstream_precip_mm"].iloc[0])
                + 0.40 * float(sim["clim_up_precip"].mean()),
            )
        )
        sim["upstream_pet_mm"] = float(
            max(
                10.0,
                0.65 * float(sim["upstream_pet_mm"].iloc[0])
                + 0.35 * float(sim["clim_up_pet"].mean()),
            )
        )
        sim["upstream_swvl1"] = float(
            np.clip(
                0.65 * float(sim["upstream_swvl1"].iloc[0])
                + 0.35 * float(sim["clim_up_swvl1"].mean()),
                0.05,
                0.55,
            )
        )
        sim = sim.drop(
            columns=[
                "clim_temp",
                "clim_precip",
                "clim_swvl1",
                "clim_swvl_root",
                "clim_wb",
                "clim_up_precip",
                "clim_up_pet",
                "clim_up_swvl1",
            ]
        )

    # Cập nhật biến trễ nhân quả (lags) từ tháng liền trước
    sim["precip_lag_2m"] = last_slice["precip_lag_1m"].to_numpy()
    sim["precip_lag_1m"] = last_slice["precip_monthly_mm"].to_numpy()
    sim["spei_3m_lag_2m"] = last_slice["spei_3m_lag_1m"].to_numpy()
    sim["spei_3m_lag_1m"] = last_slice["spei_3m"].to_numpy()

    sim["upstream_precip_lag_3m"] = float(last_slice["upstream_precip_lag_2m"].iloc[0])
    sim["upstream_precip_lag_2m"] = float(last_slice["upstream_precip_lag_1m"].iloc[0])
    sim["upstream_precip_lag_1m"] = float(last_slice["upstream_precip_mm"].iloc[0])
    sim["upstream_spei_3m_lag_2m"] = float(last_slice["upstream_spei_3m_lag_1m"].iloc[0])
    sim["upstream_spei_3m_lag_1m"] = float(last_slice["upstream_spei_3m"].iloc[0])

    # Biến động nhẹ ENSO ONI theo quán tính vật lý
    prev_oni = float(last_slice["enso_oni"].iloc[0])
    sim["enso_oni_lag_2m"] = float(last_slice["enso_oni_lag_1m"].iloc[0])
    sim["enso_oni_lag_1m"] = prev_oni
    sim["enso_oni"] = float(np.clip(prev_oni * 0.92 + float(rng.normal(0.0, 0.08)), -2.5, 2.5))

    # Cập nhật đặc trưng điều hòa mùa vụ & cờ mùa kiệt
    m_num = int(target_ts.month)
    sim["hydro_sin"] = float(np.sin(2.0 * np.pi * m_num / 12.0))
    sim["hydro_cos"] = float(np.cos(2.0 * np.pi * m_num / 12.0))
    sim["is_dry_inflow_season"] = 1 if m_num in DRY_INFLOW_MONTHS else 0

    # Cập nhật SPEI-3m và SPI-3m bám sát quán tính + cán cân nước (giới hạn ngưỡng vật lý)
    wb_delta = (sim["water_balance_mm"].to_numpy() - last_slice["water_balance_mm"].to_numpy()) / 250.0
    sim["spei_3m"] = np.clip(0.82 * last_slice["spei_3m"].to_numpy() + wb_delta, -3.5, 3.5)
    sim["spi_3m"] = np.clip(0.80 * last_slice["spi_3m"].to_numpy() + wb_delta * 0.9, -3.5, 3.5)
    sim["upstream_spei_3m"] = float(
        np.clip(0.82 * float(last_slice["upstream_spei_3m"].iloc[0]) + float(wb_delta.mean()) * 0.5, -3.5, 3.5)
    )
    return sim[gold_df.columns].reset_index(drop=True)


def run_data_quality_gate(month_df: pd.DataFrame, target_month_str: str) -> tuple[bool, list[str]]:
    """Bước 2 — Data Quality Gate trước suy luận mô hình."""
    errors: list[str] = []
    if len(month_df) != EXPECTED_GRID_CELLS:
        errors.append(
            f"Số ô lưới tháng {target_month_str} là {len(month_df)} (yêu cầu đúng {EXPECTED_GRID_CELLS})."
        )

    missing_cols = [c for c in BASIN_V2_FEATURES if c not in month_df.columns]
    if missing_cols:
        errors.append(f"Thiếu cột đặc trưng bắt buộc: {missing_cols}.")
        return False, errors

    feat_vals = month_df[BASIN_V2_FEATURES].to_numpy(dtype=np.float64)
    nan_cnt = int(np.isnan(feat_vals).sum())
    inf_cnt = int(np.isinf(feat_vals).sum())
    if nan_cnt > 0 or inf_cnt > 0:
        errors.append(f"Phát hiện giá trị không hợp lệ trong 29 đặc trưng: NaN={nan_cnt}, Inf={inf_cnt}.")

    spei_min = float(month_df["spei_3m"].min())
    spei_max = float(month_df["spei_3m"].max())
    if spei_min < SPEI_MIN_BOUND or spei_max > SPEI_MAX_BOUND:
        errors.append(
            f"SPEI-3m nằm ngoài ngưỡng vật lý [{SPEI_MIN_BOUND}, {SPEI_MAX_BOUND}]: "
            f"min={spei_min:.3f}, max={spei_max:.3f}."
        )
    return len(errors) == 0, errors


def _build_dispatch_message(
    farmer_name: str,
    province: str,
    zone_label: str,
    farming_type: str,
    forecast_month_str: str,
    pred_spei: float,
    wmo_code: str,
    wmo_label: str,
    actions: list[str],
    tide_phase: str,
    tide_advice: str,
) -> str:
    lines = [
        f"[DROUGHTLENS ĐBSCL · DỰ BÁO THÁNG {forecast_month_str}]",
        f"Kính gửi bà con: {farmer_name}",
        f"Khu vực: Tỉnh {province} ({zone_label}) | Mô hình: {farming_type}",
        f"Dự báo hạn WMO: {wmo_code} - {wmo_label} (SPEI-3m: {pred_spei:+.2f})",
        f"Con nước Âm lịch: {tide_phase} — {tide_advice}",
        "Việc cần làm ngay:",
    ]
    for i, act in enumerate(actions[:3], start=1):
        lines.append(f"  {i}. {act}")
    return "\n".join(lines)


def run_monthly_pipeline(
    mode: str = "simulate",
    target_month: str | None = None,
    dry_run: bool = False,
    catch_up: bool = False,
    gold_path: Path = DEFAULT_GOLD_PARQUET,
    models_dir: Path = DEFAULT_MODELS_DIR,
    forecast_dir: Path = DEFAULT_FORECAST_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Thực thi trọn vẹn 5 bước MLOps (lũy đẳng, có Data Quality Gate, đồng bộ Gold và ghi observability)."""
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    started_dt = datetime.now()
    started_str = started_dt.strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()

    db = DatabaseManager(db_path=db_path)
    logger.info(
        "=== Bắt đầu chu kỳ MLOps [%s] | mode=%s | catch_up=%s | dry_run=%s ===",
        run_id,
        mode,
        catch_up,
        dry_run,
    )

    # ------------------------------------------------------------------
    # BƯỚC 1: INCREMENTAL DATA INGESTION
    # ------------------------------------------------------------------
    if not Path(gold_path).is_file():
        err_msg = f"Không tìm thấy tệp Gold Parquet: {gold_path}"
        logger.error(err_msg)
        finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not dry_run:
            db.record_pipeline_run(
                run_id, started_str, finished_str, time.perf_counter() - t0,
                mode, target_month or "unknown", 0, 0, 0, "FAILED", err_msg,
            )
        return {"run_id": run_id, "status": "FAILED", "message": err_msg, "exit_code": 1}

    gold_df = pd.read_parquet(gold_path)
    gold_df["valid_time"] = pd.to_datetime(gold_df["valid_time"])
    latest_ts = gold_df["valid_time"].max()
    target_ts = _parse_target_month(latest_ts, target_month)
    target_month_str = target_ts.strftime("%Y-%m")
    forecast_month_str = (target_ts + pd.offsets.MonthBegin(1)).strftime("%Y-%m")

    logger.info(
        "[Bước 1/5] Mốc Gold hiện tại: %s | Tháng mục tiêu: %s | Dự báo tới: %s",
        latest_ts.strftime("%Y-%m"),
        target_month_str,
        forecast_month_str,
    )

    working_gold = gold_df.copy()
    months_added = 0

    if mode == "live":
        if not _has_cdsapi_credentials():
            skip_msg = (
                f"Thiếu thông tin xác thực CDSAPI_KEY / ~/.cdsapirc để tải ERA5-Land tháng {target_month_str}. "
                "Bỏ qua an toàn (SKIPPED_NO_NEW_DATA), bảo toàn dữ liệu hiện hành."
            )
            logger.warning(skip_msg)
            finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if not dry_run:
                db.record_pipeline_run(
                    run_id, started_str, finished_str, time.perf_counter() - t0,
                    mode, target_month_str, 0, 0, 0, "SKIPPED_NO_NEW_DATA", skip_msg,
                )
            return {"run_id": run_id, "status": "SKIPPED_NO_NEW_DATA", "message": skip_msg, "exit_code": 0}

        # Tải bảng NOAA ONI 1 lần cho cả chu kỳ
        try:
            oni_table = _fetch_noaa_oni_table()
            logger.info("[NOAA ONI] Đã tải %d mốc ENSO ONI từ NOAA CPC (mới nhất: %s).", len(oni_table), max(oni_table).strftime("%Y-%m") if oni_table else "N/A")
        except Exception as exc:
            logger.warning("[NOAA ONI] Không thể kết nối NOAA CPC (%s); sẽ dùng carry-forward từ Gold.", exc)
            oni_table = {}

        grid_ref_df = (
            working_gold[working_gold["valid_time"] == latest_ts][["latitude", "longitude", "province", "is_coastal_zone"]]
            .sort_values(["latitude", "longitude"])
            .reset_index(drop=True)
        )

        if catch_up:
            end_ts = _parse_target_month(latest_ts, target_month) if target_month else _get_catch_up_end_month()
            cur_ts = latest_ts + pd.offsets.MonthBegin(1)
            if cur_ts > end_ts:
                skip_msg = f"Dữ liệu Gold đã bắt kịp mốc {latest_ts:%Y-%m}, không cần tải thêm (SKIPPED_NO_NEW_DATA)."
                logger.info(skip_msg)
                finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if not dry_run:
                    db.record_pipeline_run(
                        run_id, started_str, finished_str, time.perf_counter() - t0,
                        mode, latest_ts.strftime("%Y-%m"), 0, 0, 0, "SKIPPED_NO_NEW_DATA", skip_msg,
                    )
                return {"run_id": run_id, "status": "SKIPPED_NO_NEW_DATA", "message": skip_msg, "exit_code": 0}

            last_live_df = None
            last_live_ts = latest_ts
            while cur_ts <= end_ts:
                cur_m_str = cur_ts.strftime("%Y-%m")
                try:
                    era5_m = _download_and_extract_era5_month(cur_ts, grid_ref_df)
                except CDSLicenceNotAcceptedError as exc:
                    err_msg = str(exc)
                    logger.error(err_msg)
                    finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    if not dry_run:
                        db.record_pipeline_run(
                            run_id, started_str, finished_str, time.perf_counter() - t0,
                            mode, cur_m_str, 0, 0, 0, "FAILED", err_msg,
                        )
                    return {"run_id": run_id, "status": "FAILED", "message": err_msg, "exit_code": 1}
                except CDSDataUnavailableError as exc:
                    logger.warning("[Live Catch-up] Dừng cuốn chiếu tại tháng %s: %s", cur_m_str, exc)
                    break

                prev_oni = float(working_gold.loc[working_gold["valid_time"] == working_gold["valid_time"].max(), "enso_oni"].iloc[0])
                oni_m = _resolve_oni_for_month(cur_ts, oni_table, prev_oni)
                live_m = _build_live_gold_month_rows(working_gold, cur_ts, era5_m, oni_m)
                ok_m, errs_m = run_data_quality_gate(live_m, cur_m_str)
                if not ok_m:
                    err_msg = f"Data Quality Gate thất bại ở tháng live {cur_m_str}: " + " | ".join(errs_m)
                    logger.error("[Bước 2/5] %s", err_msg)
                    finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    if not dry_run:
                        db.record_pipeline_run(
                            run_id, started_str, finished_str, time.perf_counter() - t0,
                            mode, cur_m_str, len(live_m), 0, 0, "FAILED", err_msg,
                        )
                    return {"run_id": run_id, "status": "FAILED", "message": err_msg, "exit_code": 1}

                working_gold = (
                    pd.concat([working_gold, live_m], ignore_index=True)
                    .drop_duplicates(subset=["valid_time", "latitude", "longitude"], keep="last")
                    .sort_values(["valid_time", "latitude", "longitude"])
                    .reset_index(drop=True)
                )
                last_live_df = live_m
                last_live_ts = cur_ts
                months_added += 1
                cur_ts = cur_ts + pd.offsets.MonthBegin(1)

            if months_added == 0 or last_live_df is None:
                skip_msg = f"Không có tháng mới nào khả dụng trên Copernicus CDS sau mốc {latest_ts:%Y-%m} (SKIPPED_NO_NEW_DATA)."
                logger.warning(skip_msg)
                finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if not dry_run:
                    db.record_pipeline_run(
                        run_id, started_str, finished_str, time.perf_counter() - t0,
                        mode, target_month_str, 0, 0, 0, "SKIPPED_NO_NEW_DATA", skip_msg,
                    )
                return {"run_id": run_id, "status": "SKIPPED_NO_NEW_DATA", "message": skip_msg, "exit_code": 0}

            target_ts = last_live_ts
            target_month_str = target_ts.strftime("%Y-%m")
            forecast_month_str = (target_ts + pd.offsets.MonthBegin(1)).strftime("%Y-%m")
            new_month_df = last_live_df
            logger.info(
                "[Bước 1/5] Live catch-up hoàn tất: đã tải %d tháng dữ liệu THẬT tới mốc %s (tổng %d dòng Gold).",
                months_added,
                target_month_str,
                len(working_gold),
            )
        else:
            # Kiểm tra tháng mục tiêu đã tồn tại trong Gold chưa (lũy đẳng)
            if (working_gold["valid_time"] == target_ts).any():
                skip_msg = f"Dữ liệu tháng {target_month_str} đã tồn tại trong Gold. Bỏ qua tải trùng (SKIPPED_NO_NEW_DATA)."
                logger.info(skip_msg)
                finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if not dry_run:
                    db.record_pipeline_run(
                        run_id, started_str, finished_str, time.perf_counter() - t0,
                        mode, target_month_str, 0, 0, 0, "SKIPPED_NO_NEW_DATA", skip_msg,
                    )
                return {"run_id": run_id, "status": "SKIPPED_NO_NEW_DATA", "message": skip_msg, "exit_code": 0}

            try:
                era5_data = _download_and_extract_era5_month(target_ts, grid_ref_df)
            except CDSLicenceNotAcceptedError as exc:
                err_msg = str(exc)
                logger.error(err_msg)
                finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if not dry_run:
                    db.record_pipeline_run(
                        run_id, started_str, finished_str, time.perf_counter() - t0,
                        mode, target_month_str, 0, 0, 0, "FAILED", err_msg,
                    )
                return {"run_id": run_id, "status": "FAILED", "message": err_msg, "exit_code": 1}
            except CDSDataUnavailableError as exc:
                skip_msg = f"{exc} Bỏ qua an toàn (SKIPPED_NO_NEW_DATA)."
                logger.warning(skip_msg)
                finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if not dry_run:
                    db.record_pipeline_run(
                        run_id, started_str, finished_str, time.perf_counter() - t0,
                        mode, target_month_str, 0, 0, 0, "SKIPPED_NO_NEW_DATA", skip_msg,
                    )
                return {"run_id": run_id, "status": "SKIPPED_NO_NEW_DATA", "message": skip_msg, "exit_code": 0}

            prev_oni = float(working_gold.loc[working_gold["valid_time"] == latest_ts, "enso_oni"].iloc[0])
            oni_val = _resolve_oni_for_month(target_ts, oni_table, prev_oni)
            new_month_df = _build_live_gold_month_rows(working_gold, target_ts, era5_data, oni_val)
            working_gold = (
                pd.concat([working_gold, new_month_df], ignore_index=True)
                .drop_duplicates(subset=["valid_time", "latitude", "longitude"], keep="last")
                .sort_values(["valid_time", "latitude", "longitude"])
                .reset_index(drop=True)
            )
            months_added = 1
    else:
        # Chế độ `simulate`: hỗ trợ chạy 1 tháng kế tiếp hoặc `--catch-up` nối chuỗi tới tháng gần nhất hiện tại
        if catch_up:
            end_ts = _parse_target_month(latest_ts, target_month) if target_month else _get_catch_up_end_month()
            cur_ts = latest_ts + pd.offsets.MonthBegin(1)
            if cur_ts > end_ts:
                target_ts = latest_ts
                target_month_str = target_ts.strftime("%Y-%m")
                forecast_month_str = (target_ts + pd.offsets.MonthBegin(1)).strftime("%Y-%m")
                new_month_df = working_gold[working_gold["valid_time"] == target_ts].copy().reset_index(drop=True)
                logger.info("[Bước 1/5] Dữ liệu Gold đã bắt kịp mốc %s, không cần sinh thêm tháng.", target_month_str)
            else:
                last_generated = None
                while cur_ts <= end_ts:
                    cur_m_str = cur_ts.strftime("%Y-%m")
                    sim_m = _simulate_next_month_rows(working_gold, cur_ts)
                    ok_m, errs_m = run_data_quality_gate(sim_m, cur_m_str)
                    if not ok_m:
                        err_msg = f"Data Quality Gate thất bại ở tháng {cur_m_str}: " + " | ".join(errs_m)
                        logger.error("[Bước 2/5] %s", err_msg)
                        finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        if not dry_run:
                            db.record_pipeline_run(
                                run_id, started_str, finished_str, time.perf_counter() - t0,
                                mode, cur_m_str, len(sim_m), 0, 0, "FAILED", err_msg,
                            )
                        return {"run_id": run_id, "status": "FAILED", "message": err_msg, "exit_code": 1}
                    working_gold = (
                        pd.concat([working_gold, sim_m], ignore_index=True)
                        .drop_duplicates(subset=["valid_time", "latitude", "longitude"], keep="last")
                        .sort_values(["valid_time", "latitude", "longitude"])
                        .reset_index(drop=True)
                    )
                    last_generated = sim_m
                    months_added += 1
                    cur_ts = cur_ts + pd.offsets.MonthBegin(1)

                target_ts = end_ts
                target_month_str = target_ts.strftime("%Y-%m")
                forecast_month_str = (target_ts + pd.offsets.MonthBegin(1)).strftime("%Y-%m")
                new_month_df = last_generated if last_generated is not None else working_gold[working_gold["valid_time"] == target_ts].copy()
                logger.info(
                    "[Bước 1/5] Catch-up hoàn tất: đã nối thêm %d tháng mô phỏng tới mốc %s (tổng %d dòng Gold).",
                    months_added,
                    target_month_str,
                    len(working_gold),
                )
        elif (working_gold["valid_time"] == target_ts).any():
            new_month_df = working_gold[working_gold["valid_time"] == target_ts].copy().reset_index(drop=True)
        else:
            new_month_df = _simulate_next_month_rows(working_gold, target_ts)
            working_gold = (
                pd.concat([working_gold, new_month_df], ignore_index=True)
                .drop_duplicates(subset=["valid_time", "latitude", "longitude"], keep="last")
                .sort_values(["valid_time", "latitude", "longitude"])
                .reset_index(drop=True)
            )
            months_added = 1

    # ------------------------------------------------------------------
    # BƯỚC 2: FEATURE ENGINEERING & DATA QUALITY GATE
    # ------------------------------------------------------------------
    gate_ok, gate_errors = run_data_quality_gate(new_month_df, target_month_str)
    if not gate_ok:
        err_msg = "Data Quality Gate thất bại: " + " | ".join(gate_errors)
        logger.error("[Bước 2/5] %s", err_msg)
        finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not dry_run:
            db.record_pipeline_run(
                run_id, started_str, finished_str, time.perf_counter() - t0,
                mode, target_month_str, len(new_month_df), 0, 0, "FAILED", err_msg,
            )
        return {"run_id": run_id, "status": "FAILED", "message": err_msg, "exit_code": 1}

    if not dry_run and months_added > 0:
        _sync_gold_files_atomically(working_gold, Path(gold_path))
        logger.info(
            "[Bước 2/5] Đã đồng bộ nguyên tử dữ liệu Gold tới mốc %s (%d dòng, +%d tháng).",
            target_month_str,
            len(working_gold),
            months_added,
        )

    logger.info(
        "[Bước 2/5] Data Quality Gate ĐẠT: %d ô lưới, 0 NaN/Inf, SPEI-3m ∈ [%.2f, %.2f].",
        len(new_month_df),
        float(new_month_df["spei_3m"].min()),
        float(new_month_df["spei_3m"].max()),
    )

    # ------------------------------------------------------------------
    # BƯỚC 3: BATCH INFERENCE VỚI BỘ MÔ HÌNH CHAMPION (BASIN-AWARE V2)
    # ------------------------------------------------------------------
    try:
        forecast_df = run_scenario_forecast(
            df_month=new_month_df,
            model_name="Weighted Ensemble v2",
            upstream_precip_pct=0.0,
            enso_oni_override=None,
            pet_pct=0.0,
            models_dir=models_dir,
            history_df=working_gold,
        )
    except Exception as exc:
        err_msg = f"Lỗi suy luận mô hình Champion: {exc}"
        logger.error("[Bước 3/5] %s", err_msg)
        finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not dry_run:
            db.record_pipeline_run(
                run_id, started_str, finished_str, time.perf_counter() - t0,
                mode, target_month_str, len(new_month_df), 0, 0, "FAILED", err_msg,
            )
        return {"run_id": run_id, "status": "FAILED", "message": err_msg, "exit_code": 1}

    forecast_df["base_month"] = target_month_str
    forecast_df["forecast_month"] = forecast_month_str
    forecast_df["province_display"] = forecast_df["province"].map(format_province_name)
    forecast_df["run_id"] = run_id
    forecast_df["pipeline_mode"] = mode

    prov_summary = (
        forecast_df.groupby(["province_display", "is_coastal_zone"], as_index=False)
        .agg(
            current_spei=("spei_3m", "mean"),
            pred_spei_3m=("pred_spei_3m", "mean"),
            temp_mean_celsius=("temp_mean_celsius", "mean"),
            precip_monthly_mm=("precip_monthly_mm", "mean"),
        )
        .sort_values("pred_spei_3m", ascending=True)
        .reset_index(drop=True)
    )
    prov_summary["zone_label"] = prov_summary["is_coastal_zone"].map({1: "Ven biển", 0: "Nội địa"})
    alert_provinces_count = int((prov_summary["pred_spei_3m"] <= -0.5).sum())

    if not dry_run:
        _atomic_write_parquet(forecast_df, Path(forecast_dir) / "latest_automated_forecast.parquet")
        _atomic_write_csv(prov_summary, Path(forecast_dir) / "latest_automated_forecast.csv")
        logger.info(
            "[Bước 3/5] Đã xuất dự báo nguyên tử tới %s (%d ô lưới, %d/13 tỉnh cảnh báo).",
            Path(forecast_dir) / "latest_automated_forecast.parquet",
            len(forecast_df),
            alert_provinces_count,
        )
    else:
        logger.info(
            "[Bước 3/5] DRY-RUN: Suy luận thành công %d ô lưới (%d/13 tỉnh SPEI <= -0.5), bỏ qua ghi đĩa.",
            len(forecast_df),
            alert_provinces_count,
        )

    # ------------------------------------------------------------------
    # BƯỚC 4: ALERT MATCHING & DISPATCH QUEUE
    # ------------------------------------------------------------------
    subs_df = db.get_farmer_subscriptions(limit=None)
    cal = get_vietnam_calendar_info()
    dispatch_status = "QUEUED" if mode == "live" else "SIMULATED_SENT"
    prov_lookup = {str(r["province_display"]): r for _, r in prov_summary.iterrows()}

    alerts_generated = 0
    if not subs_df.empty:
        for _, sub in subs_df.iterrows():
            prov_name = format_province_name(str(sub["province"]))
            p_row = prov_lookup.get(prov_name)
            pred_val = float(p_row["pred_spei_3m"]) if p_row is not None else float(forecast_df["pred_spei_3m"].mean())
            zone_lbl = "Ven biển" if prov_name in COASTAL_PROVINCES else "Nội địa"
            adv = get_farmer_advisory(pred_val, prov_name, str(sub["farming_type"]))
            wmo_code = str(adv["wmo_code"])
            wmo_label = str(adv["wmo_label"])

            msg_text = _build_dispatch_message(
                farmer_name=str(sub["farmer_name"]),
                province=prov_name,
                zone_label=zone_lbl,
                farming_type=str(sub["farming_type"]),
                forecast_month_str=forecast_month_str,
                pred_spei=pred_val,
                wmo_code=wmo_code,
                wmo_label=wmo_label,
                actions=list(adv["immediate_actions"]),
                tide_phase=str(cal["tide_phase"]),
                tide_advice=str(cal["tide_advice"]),
            )
            if not dry_run:
                db.record_alert_dispatch(
                    run_id=run_id,
                    subscription_id=int(sub["id"]),
                    farmer_name=str(sub["farmer_name"]),
                    province=prov_name,
                    farming_type=str(sub["farming_type"]),
                    contact_channel=str(sub["contact_channel"]),
                    target_month=forecast_month_str,
                    pred_spei_3m=pred_val,
                    wmo_level=f"{wmo_code} · {wmo_label}",
                    message_content=msg_text,
                    status=dispatch_status,
                )
            alerts_generated += 1

    logger.info(
        "[Bước 4/5] Đối chiếu %d thuê bao nông dân -> sinh %d bản tin (%s).",
        len(subs_df),
        alerts_generated,
        "DRY-RUN" if dry_run else dispatch_status,
    )

    # ------------------------------------------------------------------
    # BƯỚC 5: STRUCTURED LOGGING & OBSERVABILITY
    # ------------------------------------------------------------------
    duration_sec = round(time.perf_counter() - t0, 3)
    finished_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    final_status = "SUCCESS" if mode == "live" else "SIMULATED"
    summary_msg = (
        f"Hoàn tất chu kỳ {mode} ({target_month_str} -> {forecast_month_str}): "
        f"{len(forecast_df)} ô lưới, {alert_provinces_count}/13 tỉnh cảnh báo (SPEI <= -0.5), "
        f"{alerts_generated} bản tin nông hộ."
    )
    if dry_run:
        summary_msg = "[DRY-RUN] " + summary_msg
    else:
        db.record_pipeline_run(
            run_id=run_id,
            started_at=started_str,
            finished_at=finished_str,
            duration_sec=duration_sec,
            mode=mode,
            target_month=forecast_month_str,
            rows_processed=len(forecast_df),
            alert_provinces_count=alert_provinces_count,
            alerts_generated=alerts_generated,
            status=final_status,
            message=summary_msg,
        )

    logger.info("[Bước 5/5] %s (%.2fs)", summary_msg, duration_sec)
    return {
        "run_id": run_id,
        "started_at": started_str,
        "finished_at": finished_str,
        "duration_sec": duration_sec,
        "mode": mode,
        "base_month": target_month_str,
        "target_month": forecast_month_str,
        "rows_processed": len(forecast_df),
        "alert_provinces_count": alert_provinces_count,
        "alerts_generated": alerts_generated,
        "status": final_status,
        "message": summary_msg,
        "dry_run": dry_run,
        "exit_code": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pipeline MLOps cập nhật dữ liệu, dự báo định kỳ & phát cảnh báo nông dân DroughtLens ĐBSCL."
    )
    parser.add_argument(
        "--mode",
        choices=["live", "simulate"],
        default="simulate",
        help="Chế độ chạy: live (CDS API + NOAA ONI) hoặc simulate (mô phỏng kiểm thử).",
    )
    parser.add_argument(
        "--target-month",
        default=None,
        help="Tháng gốc mục tiêu dạng YYYY-MM (tùy chọn; mặc định là tháng kế tiếp sau mốc Gold).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy toàn bộ kiểm định và suy luận nhưng không ghi đè tệp Gold, dự báo hay bảng SQLite.",
    )
    parser.add_argument(
        "--catch-up",
        action="store_true",
        help="Tự động nối chuỗi từ sau tháng cuối cùng tới tháng chốt gần nhất hiện tại (hỗ trợ cả live và simulate).",
    )
    args = parser.parse_args()

    result = run_monthly_pipeline(
        mode=args.mode,
        target_month=args.target_month,
        dry_run=args.dry_run,
        catch_up=args.catch_up,
    )
    return int(result.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
