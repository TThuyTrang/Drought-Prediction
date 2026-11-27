"""Step 02: Build Medallion Silver & Gold Basin-Aware Feature Datasets.

Official Medallion Silver & Gold transformation script for the Basin-Aware
pipeline of DroughtLens DBSCL. Clearly separates the two Medallion layers:

    1. Silver Layer (`data/silver/silver_upstream_mekong_monthly.parquet`):
       - Spatial masking of `data/bronze/era5_upstream_mekong_2000_2025.nc` using
         `data/bronze/mekong_upstream_polygon.geojson` via `regionmask.mask_geopandas`.
       - Unit conversion matching `notebooks/02_silver_transformation.ipynb`:
           precip_mm = tp * 1000.0 * days_in_month
           pet_mm    = np.abs(pev) * 1000.0 * days_in_month
           swvl1     = swvl1 (m^3/m^3)
       - Spatial mean per month across the upstream Mekong basin (312 continuous
         monthly records, 2000-01 to 2025-12, 0 NaN).

    2. Gold Layer (`data/gold/gold_drought_features_basin_aware.parquet`):
       - Computes project-consistent upstream SPEI-3 and strictly causal flow
         lag-time features (1-3m precip, 1-2m SPEI-3) from the Silver table.
       - Merges `data/bronze/noaa_oni_2000_2025.parquet` + causal lags (1m, 2m).
       - Adds harmonic seasonal cycle (`hydro_sin`, `hydro_cos`), dry inflow
         season flag (`is_dry_inflow_season`), and coastal ecological zone flag
         (`is_coastal_zone` across 7 coastal DBSCL provinces).
       - Merges onto the original Gold feature table (326 DBSCL grid cells) and
         runs strict QA & anti-leakage checks (100,082 rows x 33 cols, 0 NaN,
         exact 15,648 rows for Test 2022-2025).

Usage:
    .venv/bin/python scripts/02_build_silver_gold_basin.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import regionmask
import xarray as xr

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drought_prediction.spatial.spatial_mapping import (  # noqa: E402
    assign_provinces_to_grid,
    load_mekong_delta_boundaries,
)

# Bronze inputs
BRONZE_DIR = PROJECT_ROOT / "data" / "bronze"
UPSTREAM_ERA5_PATH = BRONZE_DIR / "era5_upstream_mekong_2000_2025.nc"
UPSTREAM_POLY_PATH = BRONZE_DIR / "mekong_upstream_polygon.geojson"
NOAA_ONI_PATH = BRONZE_DIR / "noaa_oni_2000_2025.parquet"
GADM_VNM_PATH = PROJECT_ROOT / "data" / "raw" / "gadm41_VNM.json"

# Silver output
SILVER_UPSTREAM_PATH = (
    PROJECT_ROOT / "data" / "silver" / "silver_upstream_mekong_monthly.parquet"
)

# Gold input & output
GOLD_ORIGINAL_PATH = (
    PROJECT_ROOT / "data" / "gold" / "features" / "gold_drought_features.parquet"
)
GOLD_BASIN_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
)

DRY_INFLOW_MONTHS = [2, 3, 4, 5]
COASTAL_PROVINCES = {
    "Cà Mau",
    "Bạc Liêu",
    "Sóc Trăng",
    "Trà Vinh",
    "Bến Tre",
    "Tiền Giang",
    "Kiên Giang",
}

EXPECTED_GRID_CELLS = 326
EXPECTED_TEST_MONTHS = 48  # 2022-01 to 2025-12
EXPECTED_TEST_ROWS = EXPECTED_GRID_CELLS * EXPECTED_TEST_MONTHS  # 15,648

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("02_build_silver_gold_basin")


# ---------------------------------------------------------------------------
# Project-Consistent SPEI-3 Formula (from notebooks/03_gold_feature_engineering.ipynb)
# ---------------------------------------------------------------------------
def calculate_project_spei_3m(
    precip_mm: pd.Series,
    pet_mm: pd.Series,
    scale: int = 3,
) -> pd.Series:
    """Compute SPEI-3 using the exact standardized water-balance anomaly formula
    from `notebooks/03_gold_feature_engineering.ipynb` (Cell 4).
    """
    water_balance_d = precip_mm - pet_mm
    water_balance_roll = water_balance_d.rolling(window=scale, min_periods=scale).sum()
    spei = (water_balance_roll - water_balance_roll.mean()) / (water_balance_roll.std() + 1e-6)
    return spei


# ---------------------------------------------------------------------------
# Stage 1 (Silver): Cleaned & Basin-Aggregated Upstream Mekong Monthly Table
# ---------------------------------------------------------------------------
def build_silver_upstream_monthly(
    nc_path: Path,
    poly_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Mask Bronze ERA5-Land upstream NetCDF by Mekong upstream polygon, apply
    Silver-layer unit conversions, aggregate monthly spatial means (312 months,
    2000-2025), validate, and save to Silver Parquet.
    """
    logger.info("=== Stage 1 (Silver): Building Upstream Mekong Monthly Table (2000-2025) ===")
    if not nc_path.is_file():
        raise FileNotFoundError(f"Upstream ERA5 NetCDF not found: {nc_path}")
    if not poly_path.is_file():
        raise FileNotFoundError(f"Upstream Mekong polygon not found: {poly_path}")

    upstream_gdf = gpd.read_file(poly_path)
    upstream_gdf = (
        upstream_gdf.set_crs("EPSG:4326")
        if upstream_gdf.crs is None
        else upstream_gdf.to_crs("EPSG:4326")
    )

    with xr.open_dataset(nc_path) as ds:
        # Spatial masking identical to notebooks/02_silver_transformation.ipynb
        mask = regionmask.mask_geopandas(upstream_gdf, ds["longitude"], ds["latitude"])
        inside_boundary = mask == 0
        clipped = ds.where(inside_boundary)

        valid_cells = int(clipped["tp"].notnull().any(dim="valid_time").sum().item())
        inside_cells = int(inside_boundary.sum().item())
        logger.info(
            "Upstream mask applied: %d grid cells inside polygon (%d with valid ERA5-Land data).",
            inside_cells,
            valid_cells,
        )

        # Unit conversions identical to notebooks/02_silver_transformation.ipynb (Cell 21)
        days_in_month = clipped["valid_time"].dt.days_in_month
        precip_monthly_mm = clipped["tp"] * 1000.0 * days_in_month
        pet_monthly_mm = np.abs(clipped["pev"]) * 1000.0 * days_in_month
        swvl1 = clipped["swvl1"]

        # Spatial mean across (latitude, longitude) for each month
        df_silver = pd.DataFrame(
            {
                "valid_time": pd.to_datetime(clipped["valid_time"].values),
                "upstream_precip_mm": precip_monthly_mm.mean(
                    dim=("latitude", "longitude"), skipna=True
                ).values.astype("float64"),
                "upstream_pet_mm": pet_monthly_mm.mean(
                    dim=("latitude", "longitude"), skipna=True
                ).values.astype("float64"),
                "upstream_swvl1": swvl1.mean(
                    dim=("latitude", "longitude"), skipna=True
                ).values.astype("float64"),
            }
        )

    df_silver = df_silver.sort_values("valid_time").reset_index(drop=True)
    df_silver["valid_time"] = df_silver["valid_time"].astype("datetime64[ns]")
    df_silver["year"] = df_silver["valid_time"].dt.year.astype("int32")
    df_silver["month"] = df_silver["valid_time"].dt.month.astype("int32")
    df_silver = df_silver[
        ["valid_time", "year", "month", "upstream_precip_mm", "upstream_pet_mm", "upstream_swvl1"]
    ]

    # Verify 312 continuous monthly steps (2000-01 to 2025-12) and zero NaNs
    expected_dates = pd.date_range("2000-01-01", "2025-12-01", freq="MS")
    if len(df_silver) != 312 or not (df_silver["valid_time"].values == expected_dates.values).all():
        raise ValueError(
            f"Expected 312 continuous monthly steps (2000-01..2025-12), got {len(df_silver)} rows."
        )
    if int(df_silver.isna().sum().sum()) != 0:
        raise AssertionError("Silver upstream monthly table contains unexpected NaN values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_silver.to_parquet(output_path, index=False)
    logger.info(
        "Saved Silver upstream table: %s (%d rows x %d cols, %.2f KB, 0 NaN)",
        output_path.relative_to(PROJECT_ROOT),
        df_silver.shape[0],
        df_silver.shape[1],
        output_path.stat().st_size / 1024,
    )
    return df_silver


# ---------------------------------------------------------------------------
# Stage 2 (Gold): Feature Engineering, Basin Merge & Strict QA
# ---------------------------------------------------------------------------
def engineer_upstream_features(df_silver: pd.DataFrame) -> pd.DataFrame:
    """Compute upstream SPEI-3 and strictly causal flow lag-time features (1-3m)."""
    df_up = df_silver.sort_values("valid_time").reset_index(drop=True).copy()

    # Project-consistent SPEI-3 on upstream water balance
    df_up["upstream_spei_3m"] = calculate_project_spei_3m(
        df_up["upstream_precip_mm"],
        df_up["upstream_pet_mm"],
        scale=3,
    )

    # Strictly causal flow lag-time features (shift > 0 uses past months only)
    df_up["upstream_precip_lag_1m"] = df_up["upstream_precip_mm"].shift(1)
    df_up["upstream_precip_lag_2m"] = df_up["upstream_precip_mm"].shift(2)
    df_up["upstream_precip_lag_3m"] = df_up["upstream_precip_mm"].shift(3)
    df_up["upstream_spei_3m_lag_1m"] = df_up["upstream_spei_3m"].shift(1)
    df_up["upstream_spei_3m_lag_2m"] = df_up["upstream_spei_3m"].shift(2)

    logger.info(
        "Engineered upstream features: %d months | precip [%.1f, %.1f] mm | pet [%.1f, %.1f] mm | "
        "swvl1 [%.3f, %.3f] | spei_3m [%.2f, %.2f]",
        len(df_up),
        df_up["upstream_precip_mm"].min(),
        df_up["upstream_precip_mm"].max(),
        df_up["upstream_pet_mm"].min(),
        df_up["upstream_pet_mm"].max(),
        df_up["upstream_swvl1"].min(),
        df_up["upstream_swvl1"].max(),
        df_up["upstream_spei_3m"].min(),
        df_up["upstream_spei_3m"].max(),
    )
    return df_up


def build_enso_timeseries(oni_path: Path) -> pd.DataFrame:
    """Load NOAA ONI Parquet (2000-2025) and compute strictly causal lags (1m, 2m)."""
    logger.info("Loading NOAA ONI index and computing causal lags...")
    if not oni_path.is_file():
        raise FileNotFoundError(f"NOAA ONI Parquet not found: {oni_path}")

    df_oni = pd.read_parquet(oni_path).copy()
    df_oni["valid_time"] = pd.to_datetime(df_oni["valid_time"]).astype("datetime64[ns]")
    df_oni = df_oni.sort_values("valid_time").reset_index(drop=True)

    expected_dates = pd.date_range("2000-01-01", "2025-12-01", freq="MS")
    if len(df_oni) != 312 or not (df_oni["valid_time"].values == expected_dates.values).all():
        raise ValueError(f"Expected 312 continuous ONI months, got {len(df_oni)} rows.")

    df_oni["enso_oni_lag_1m"] = df_oni["enso_oni"].shift(1)
    df_oni["enso_oni_lag_2m"] = df_oni["enso_oni"].shift(2)

    return df_oni[["valid_time", "enso_oni", "enso_oni_lag_1m", "enso_oni_lag_2m"]]


def build_grid_province_lookup(gold_df: pd.DataFrame, gadm_path: Path) -> pd.DataFrame:
    """Map the 326 DBSCL grid cells to their province and coastal ecological zone flag."""
    logger.info("Mapping 326 grid cells to 13 DBSCL provinces & coastal zone flag...")
    unique_coords = (
        gold_df[["latitude", "longitude"]]
        .drop_duplicates()
        .rename(columns={"latitude": "lat_r", "longitude": "lon_r"})
    )
    boundaries = load_mekong_delta_boundaries(str(gadm_path))
    prov_lookup = assign_provinces_to_grid(unique_coords, boundaries).rename(
        columns={"lat_r": "latitude", "lon_r": "longitude"}
    )

    prov_lookup["is_coastal_zone"] = (
        prov_lookup["province"].isin(COASTAL_PROVINCES).astype("int8")
    )

    n_coastal = int(prov_lookup["is_coastal_zone"].sum())
    n_inland = len(prov_lookup) - n_coastal
    logger.info(
        "Grid province mapping complete: %d cells (%d coastal across 7 provinces, %d inland).",
        len(prov_lookup),
        n_coastal,
        n_inland,
    )
    return prov_lookup


def validate_merged_dataset(
    merged_df: pd.DataFrame,
    orig_df: pd.DataFrame,
    upstream_df: pd.DataFrame,
    enso_df: pd.DataFrame,
) -> None:
    """Run strict data quality, schema, temporal integrity, and no-leakage checks."""
    logger.info("Running strict Gold QA & anti-leakage checks...")

    # 1. Row count & grid preservation
    if len(merged_df) != len(orig_df):
        raise AssertionError(
            f"Row count mismatch after merge: got {len(merged_df)}, expected {len(orig_df)}."
        )

    n_grids = merged_df[["latitude", "longitude"]].drop_duplicates().shape[0]
    if n_grids != EXPECTED_GRID_CELLS:
        raise AssertionError(f"Expected {EXPECTED_GRID_CELLS} grid cells, got {n_grids}.")

    # 2. Test set (2022-2025) exact sample count
    test_mask = merged_df["year"].between(2022, 2025)
    n_test_rows = int(test_mask.sum())
    n_test_months = int(merged_df.loc[test_mask, "valid_time"].nunique())
    if n_test_rows != EXPECTED_TEST_ROWS or n_test_months != EXPECTED_TEST_MONTHS:
        raise AssertionError(
            f"Test set (2022-2025) mismatch: got {n_test_rows} rows ({n_test_months} months), "
            f"expected {EXPECTED_TEST_ROWS} rows ({EXPECTED_TEST_MONTHS} months)."
        )

    # 3. Zero missing values (NaN) across all columns
    null_counts = merged_df.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        raise AssertionError(f"Found unexpected NaN values:\n{cols_with_nulls.to_dict()}")

    # 4. Strict causality / no future data leakage on lag features
    up_idx = upstream_df.set_index("valid_time")
    oni_idx = enso_df.set_index("valid_time")

    sample_times = merged_df["valid_time"].drop_duplicates().sort_values()
    merged_by_time = merged_df.drop_duplicates(subset=["valid_time"]).set_index("valid_time")

    for t in sample_times:
        for k in (1, 2, 3):
            t_prev = t - pd.DateOffset(months=k)
            expected_val = up_idx.loc[t_prev, "upstream_precip_mm"]
            actual_val = merged_by_time.loc[t, f"upstream_precip_lag_{k}m"]
            if not np.isclose(actual_val, expected_val, rtol=1e-9, atol=1e-9):
                raise AssertionError(
                    f"Leakage/alignment error in upstream_precip_lag_{k}m at {t}: "
                    f"got {actual_val}, expected {expected_val} (from {t_prev})."
                )
        for k in (1, 2):
            t_prev = t - pd.DateOffset(months=k)
            exp_spei = up_idx.loc[t_prev, "upstream_spei_3m"]
            act_spei = merged_by_time.loc[t, f"upstream_spei_3m_lag_{k}m"]
            if not np.isclose(act_spei, exp_spei, rtol=1e-9, atol=1e-9):
                raise AssertionError(
                    f"Leakage/alignment error in upstream_spei_3m_lag_{k}m at {t}: "
                    f"got {act_spei}, expected {exp_spei} (from {t_prev})."
                )
            exp_oni = oni_idx.loc[t_prev, "enso_oni"]
            act_oni = merged_by_time.loc[t, f"enso_oni_lag_{k}m"]
            if not np.isclose(act_oni, exp_oni, rtol=1e-9, atol=1e-9):
                raise AssertionError(
                    f"Leakage/alignment error in enso_oni_lag_{k}m at {t}: "
                    f"got {act_oni}, expected {exp_oni} (from {t_prev})."
                )

    # 5. Hydrological rules sanity checks
    dry_months_actual = sorted(
        merged_df.loc[merged_df["is_dry_inflow_season"] == 1, "month"].unique().tolist()
    )
    if dry_months_actual != DRY_INFLOW_MONTHS:
        raise AssertionError(
            f"is_dry_inflow_season months mismatch: {dry_months_actual} vs {DRY_INFLOW_MONTHS}"
        )

    coastal_provs_actual = set(
        merged_df.loc[merged_df["is_coastal_zone"] == 1, "province"].unique().tolist()
    )
    if coastal_provs_actual != COASTAL_PROVINCES:
        raise AssertionError(
            f"is_coastal_zone provinces mismatch: {coastal_provs_actual} vs {COASTAL_PROVINCES}"
        )

    logger.info("All Gold QA & anti-leakage checks PASSED.")


def build_gold_basin_features(
    df_silver: pd.DataFrame,
    gold_orig_path: Path,
    oni_path: Path,
    gadm_path: Path,
    output_path: Path,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Merge engineered upstream, ENSO, and hydrological rule features with original
    Gold table and export `data/gold/gold_drought_features_basin_aware.parquet`.
    """
    logger.info("=== Stage 2 (Gold): Building Basin-Aware Gold Feature Table ===")
    if not gold_orig_path.is_file():
        raise FileNotFoundError(f"Original Gold Parquet not found: {gold_orig_path}")

    gold_orig = pd.read_parquet(gold_orig_path)
    gold_orig["valid_time"] = pd.to_datetime(gold_orig["valid_time"]).astype("datetime64[ns]")
    orig_cols = list(gold_orig.columns)
    logger.info(
        "Loaded original Gold table: shape=%s, time=%s -> %s",
        gold_orig.shape,
        gold_orig["valid_time"].min().strftime("%Y-%m-%d"),
        gold_orig["valid_time"].max().strftime("%Y-%m-%d"),
    )

    upstream_df = engineer_upstream_features(df_silver)
    upstream_cols = [
        "valid_time",
        "upstream_precip_mm",
        "upstream_pet_mm",
        "upstream_swvl1",
        "upstream_spei_3m",
        "upstream_precip_lag_1m",
        "upstream_precip_lag_2m",
        "upstream_precip_lag_3m",
        "upstream_spei_3m_lag_1m",
        "upstream_spei_3m_lag_2m",
    ]

    enso_df = build_enso_timeseries(oni_path)
    prov_lookup = build_grid_province_lookup(gold_orig, gadm_path)

    # Merge onto original Gold table preserving exact row order
    merged = gold_orig.merge(
        upstream_df[upstream_cols],
        on="valid_time",
        how="left",
        validate="many_to_one",
    )
    merged = merged.merge(
        enso_df,
        on="valid_time",
        how="left",
        validate="many_to_one",
    )

    # Seasonal Hydrological Rules
    merged["hydro_sin"] = np.sin(2.0 * np.pi * merged["month"] / 12.0)
    merged["hydro_cos"] = np.cos(2.0 * np.pi * merged["month"] / 12.0)
    merged["is_dry_inflow_season"] = merged["month"].isin(DRY_INFLOW_MONTHS).astype("int8")

    # Province & Coastal Ecological Zone Flag
    merged = merged.merge(
        prov_lookup[["latitude", "longitude", "province", "is_coastal_zone"]],
        on=["latitude", "longitude"],
        how="left",
        validate="many_to_one",
    )

    validate_merged_dataset(merged, gold_orig, upstream_df, enso_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)

    new_cols = [c for c in merged.columns if c not in orig_cols]
    return merged, new_cols, prov_lookup


def main() -> None:
    # Stage 1: Silver
    df_silver = build_silver_upstream_monthly(
        nc_path=UPSTREAM_ERA5_PATH,
        poly_path=UPSTREAM_POLY_PATH,
        output_path=SILVER_UPSTREAM_PATH,
    )

    # Stage 2: Gold
    merged, new_cols, prov_lookup = build_gold_basin_features(
        df_silver=df_silver,
        gold_orig_path=GOLD_ORIGINAL_PATH,
        oni_path=NOAA_ONI_PATH,
        gadm_path=GADM_VNM_PATH,
        output_path=GOLD_BASIN_OUTPUT_PATH,
    )

    test_rows = int(merged["year"].between(2022, 2025).sum())

    print("\n" + "=" * 72)
    print("SUMMARY: Medallion Silver & Gold Basin-Aware Datasets")
    print("=" * 72)
    print(f"[Silver] Path     : {SILVER_UPSTREAM_PATH.relative_to(PROJECT_ROOT)}")
    print(
        f"[Silver] Shape    : {df_silver.shape[0]:,} rows x {df_silver.shape[1]} columns "
        f"({df_silver['valid_time'].min():%Y-%m-%d} -> {df_silver['valid_time'].max():%Y-%m-%d}, "
        f"NaN={int(df_silver.isna().sum().sum())})"
    )
    print(f"[Gold]   Path     : {GOLD_BASIN_OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"[Gold]   Size     : {GOLD_BASIN_OUTPUT_PATH.stat().st_size / (1024**2):.2f} MB")
    print(f"[Gold]   Shape    : {merged.shape[0]:,} rows x {merged.shape[1]} columns")
    print(
        f"[Gold]   Time     : {merged['valid_time'].min():%Y-%m-%d} -> "
        f"{merged['valid_time'].max():%Y-%m-%d} ({merged['valid_time'].nunique()} months)"
    )
    print(
        f"[Gold]   Grids    : {merged[['latitude', 'longitude']].drop_duplicates().shape[0]} "
        f"(coastal={int(prov_lookup['is_coastal_zone'].sum())}, "
        f"inland={len(prov_lookup) - int(prov_lookup['is_coastal_zone'].sum())})"
    )
    print(f"[Gold]   Test     : {test_rows:,} rows (326 grids x 48 months)")
    print(f"[Gold]   NaNs     : {int(merged.isna().sum().sum())}")
    print(f"\nNewly added Gold columns ({len(new_cols)}):")
    for idx, col in enumerate(new_cols, start=1):
        print(f"  {idx:2d}. {col:<26s} ({merged[col].dtype})")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
