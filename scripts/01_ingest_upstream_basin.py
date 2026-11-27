"""Step 01: Ingest Upstream Mekong Basin & ENSO ONI Bronze Data.

Official Medallion Bronze ingestion script for the Basin-Aware pipeline of
DroughtLens DBSCL. Saves all raw/ingested upstream artifacts into `data/bronze/`.

Tasks:
    1. Download ERA5-Land monthly means (2000-2025) over Middle & Lower Mekong
       Basin ([23.0, 98.0, 10.0, 108.0], 0.25 deg grid) via `cdsapi`.
    2. Download & parse NOAA PSL Oceanic Nino Index (ONI, 2000-2025) into a
       clean Parquet table with ['year', 'month', 'valid_time', 'enso_oni'].
    3. Fetch the Mekong River Basin polygon from open GIS mirrors (with
       bounding-box fallback), subtract the 13 Mekong Delta provinces from
       `data/raw/gadm41_VNM.json`, and save the upstream basin GeoJSON.

Usage:
    .venv/bin/python scripts/01_ingest_upstream_basin.py
    .venv/bin/python scripts/01_ingest_upstream_basin.py --force
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import xarray as xr
from shapely.geometry import box
from shapely.validation import make_valid

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "bronze"
GADM_VNM_PATH = PROJECT_ROOT / "data" / "raw" / "gadm41_VNM.json"

ERA5_OUT = OUTPUT_DIR / "era5_upstream_mekong_2000_2025.nc"
ONI_OUT = OUTPUT_DIR / "noaa_oni_2000_2025.parquet"
BASIN_OUT = OUTPUT_DIR / "mekong_upstream_polygon.geojson"

START_YEAR = 2000
END_YEAR = 2025

# ERA5-Land CDS API settings
ERA5_DATASET = "reanalysis-era5-land-monthly-means"
ERA5_VARIABLES = [
    "total_precipitation",
    "2m_temperature",
    "potential_evaporation",
    "volumetric_soil_water_layer_1",
]
ERA5_AREA = [23.0, 98.0, 10.0, 108.0]  # [North, West, South, East]
ERA5_GRID = [0.25, 0.25]

# NOAA PSL Oceanic Nino Index (ONI)
NOAA_ONI_URL = "https://psl.noaa.gov/data/correlation/oni.data"

# Open-source Mekong River Basin polygon mirrors (tried in order)
MEKONG_BASIN_URLS = [
    "https://raw.githubusercontent.com/Hydroviet/shapefiles/master/shapefiles/mekong_basin.geojson",
    "https://raw.githubusercontent.com/Hydroviet/shapefiles/main/shapefiles/mekong_basin.geojson",
]

# 13 Mekong Delta provinces in GADM 4.1 (`NAME_1` attribute)
MEKONG_DELTA_GADM_NAMES = {
    "AnGiang",
    "BạcLiêu",
    "BếnTre",
    "CàMau",
    "CầnThơ",
    "ĐồngTháp",
    "HậuGiang",
    "KiênGiang",
    "LongAn",
    "SócTrăng",
    "TiềnGiang",
    "TràVinh",
    "VĩnhLong",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("01_ingest_upstream_basin")


# ---------------------------------------------------------------------------
# Task 1: ERA5-Land Upstream Mekong (2000-2025)
# ---------------------------------------------------------------------------
def fetch_era5_upstream(output_path: Path, force: bool = False) -> Path:
    """Download ERA5-Land monthly means for the upstream Mekong basin via cdsapi."""
    logger.info("=== Task 1/3: ERA5-Land Upstream Mekong (%d-%d) ===", START_YEAR, END_YEAR)

    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        logger.info("File already exists, skipping download: %s", output_path)
        return output_path

    import cdsapi  # Imported lazily so Tasks 2 & 3 can still run if cdsapi is unused

    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ERA5_VARIABLES,
        "year": [str(y) for y in range(START_YEAR, END_YEAR + 1)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "time": ["00:00"],
        "area": ERA5_AREA,
        "grid": ERA5_GRID,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }

    logger.info(
        "Submitting CDS API request: dataset=%s, area=%s, grid=%s, vars=%d",
        ERA5_DATASET,
        ERA5_AREA,
        ERA5_GRID,
        len(ERA5_VARIABLES),
    )

    tmp_download = output_path.with_suffix(".nc.tmp")
    try:
        client = cdsapi.Client()
        client.retrieve(ERA5_DATASET, request).download(str(tmp_download))

        # CDS occasionally returns a zip archive even when unarchived is requested
        if zipfile.is_zipfile(tmp_download):
            logger.info("CDS returned a ZIP archive; extracting and merging NetCDF files...")
            with tempfile.TemporaryDirectory() as tmp_dir:
                with zipfile.ZipFile(tmp_download, "r") as zf:
                    zf.extractall(tmp_dir)
                nc_files = sorted(Path(tmp_dir).rglob("*.nc"))
                if not nc_files:
                    raise RuntimeError("ZIP archive from CDS contained no .nc files.")
                if len(nc_files) == 1:
                    shutil.move(str(nc_files[0]), str(output_path))
                else:
                    datasets = [xr.open_dataset(f) for f in nc_files]
                    try:
                        merged = xr.merge(datasets)
                        merged.to_netcdf(output_path)
                    finally:
                        for ds in datasets:
                            ds.close()
            tmp_download.unlink(missing_ok=True)
        else:
            shutil.move(str(tmp_download), str(output_path))

        logger.info(
            "Saved ERA5-Land upstream NetCDF: %s (%.2f MB)",
            output_path,
            output_path.stat().st_size / (1024**2),
        )
    except Exception:
        tmp_download.unlink(missing_ok=True)
        raise

    return output_path


# ---------------------------------------------------------------------------
# Task 2: NOAA PSL ENSO ONI (2000-2025)
# ---------------------------------------------------------------------------
def parse_noaa_oni_text(raw_text: str, start_year: int, end_year: int) -> pd.DataFrame:
    """Parse NOAA PSL `oni.data` plain-text format into a clean DataFrame."""
    records: list[dict[str, object]] = []
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if len(parts) != 13:
            continue
        try:
            year = int(parts[0])
        except ValueError:
            continue
        if not (start_year <= year <= end_year):
            continue

        for month_idx, val_str in enumerate(parts[1:], start=1):
            try:
                val = float(val_str)
            except ValueError:
                val = np.nan
            # NOAA PSL uses -99.9 or -99.90 as the missing value sentinel
            if val <= -99.0:
                val = np.nan
            records.append(
                {
                    "year": year,
                    "month": month_idx,
                    "valid_time": pd.Timestamp(year=year, month=month_idx, day=1),
                    "enso_oni": val,
                }
            )

    if not records:
        raise ValueError("Failed to parse any ONI rows from NOAA PSL data.")

    df = pd.DataFrame(records)
    df["year"] = df["year"].astype("int32")
    df["month"] = df["month"].astype("int32")
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df["enso_oni"] = df["enso_oni"].astype("float64")
    df = df.sort_values("valid_time").reset_index(drop=True)
    return df[["year", "month", "valid_time", "enso_oni"]]


def fetch_noaa_oni(output_path: Path, force: bool = False) -> Path:
    """Download and parse NOAA ONI index (2000-2025) to Parquet."""
    logger.info("=== Task 2/3: NOAA ENSO ONI (%d-%d) ===", START_YEAR, END_YEAR)

    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        logger.info("File already exists, skipping download: %s", output_path)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Fetching NOAA ONI from %s", NOAA_ONI_URL)

    resp = requests.get(NOAA_ONI_URL, timeout=30)
    resp.raise_for_status()

    df = parse_noaa_oni_text(resp.text, START_YEAR, END_YEAR)
    n_missing = int(df["enso_oni"].isna().sum())
    if n_missing > 0:
        logger.warning("ONI dataset contains %d missing values (NaN).", n_missing)

    df.to_parquet(output_path, index=False)
    logger.info(
        "Saved NOAA ONI Parquet: %s (%d rows, %.2f KB)",
        output_path,
        len(df),
        output_path.stat().st_size / 1024,
    )
    return output_path


# ---------------------------------------------------------------------------
# Task 3: Mekong Upstream Basin Polygon (Mekong Basin - 13 DBSCL Provinces)
# ---------------------------------------------------------------------------
def _load_dbscl_13_provinces(gadm_path: Path) -> gpd.GeoDataFrame:
    """Load and dissolve the 13 Mekong Delta provinces from GADM 4.1."""
    if not gadm_path.is_file():
        raise FileNotFoundError(f"GADM Vietnam boundary not found: {gadm_path}")

    gadm = gpd.read_file(gadm_path)
    gadm = gadm.set_crs("EPSG:4326") if gadm.crs is None else gadm.to_crs("EPSG:4326")

    if "NAME_1" not in gadm.columns:
        raise ValueError(f"Expected column 'NAME_1' in {gadm_path}, got {list(gadm.columns)}")

    dbscl = gadm[gadm["NAME_1"].isin(MEKONG_DELTA_GADM_NAMES)].copy()
    if len(dbscl) != 13:
        logger.warning("Expected 13 DBSCL provinces in GADM, found %d.", len(dbscl))

    dbscl["geometry"] = dbscl["geometry"].apply(make_valid)
    return dbscl


def _download_mekong_basin_gdf() -> tuple[gpd.GeoDataFrame | None, str]:
    """Attempt to download the Mekong River Basin GeoJSON from open mirrors."""
    for url in MEKONG_BASIN_URLS:
        try:
            logger.info("Trying Mekong Basin polygon mirror: %s", url)
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            with tempfile.NamedTemporaryFile(suffix=".geojson", delete=False) as tmp:
                tmp.write(resp.content)
                tmp_path = Path(tmp.name)
            try:
                gdf = gpd.read_file(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)

            if gdf is not None and not gdf.empty:
                gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")
                gdf["geometry"] = gdf["geometry"].apply(make_valid)
                logger.info("Downloaded Mekong Basin polygon (%d features) from %s", len(gdf), url)
                return gdf, url
        except Exception as exc:
            logger.warning("Mirror failed (%s): %s", url, exc)

    return None, "fallback_bbox"


def prepare_mekong_upstream_polygon(output_path: Path, force: bool = False) -> Path:
    """Build Mekong Upstream Basin polygon by subtracting 13 DBSCL provinces."""
    logger.info("=== Task 3/3: Mekong Upstream Basin Polygon ===")

    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        logger.info("File already exists, skipping build: %s", output_path)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    dbscl_gdf = _load_dbscl_13_provinces(GADM_VNM_PATH)
    dbscl_union = make_valid(dbscl_gdf.geometry.union_all())
    logger.info("Loaded %d DBSCL provinces from %s", len(dbscl_gdf), GADM_VNM_PATH.name)

    basin_gdf, source = _download_mekong_basin_gdf()
    is_fallback = basin_gdf is None

    if is_fallback:
        north, west, south, east = ERA5_AREA
        logger.warning(
            "All open Mekong Basin mirrors failed. Falling back to bounding box "
            "[west=%.1f, south=%.1f, east=%.1f, north=%.1f] minus 13 DBSCL provinces.",
            west,
            south,
            east,
            north,
        )
        basin_union = box(west, south, east, north)
    else:
        basin_union = make_valid(basin_gdf.geometry.union_all())

    upstream_geom = make_valid(basin_union.difference(dbscl_union))
    if upstream_geom.is_empty:
        raise RuntimeError("Resulting upstream Mekong polygon is empty after spatial difference.")

    upstream_gdf = gpd.GeoDataFrame(
        [
            {
                "name": "Mekong Upstream Basin (excluding 13 DBSCL provinces)",
                "source": source,
                "is_fallback": is_fallback,
                "subtracted_provinces": int(len(dbscl_gdf)),
                "geometry": upstream_geom,
            }
        ],
        crs="EPSG:4326",
    )

    upstream_gdf.to_file(output_path, driver="GeoJSON")
    logger.info(
        "Saved Mekong upstream polygon: %s (%.2f KB, fallback=%s)",
        output_path,
        output_path.stat().st_size / 1024,
        is_fallback,
    )
    return output_path


# ---------------------------------------------------------------------------
# Verification & Summary
# ---------------------------------------------------------------------------
def print_summary() -> None:
    """Load all 3 output artifacts and print a concise verification summary."""
    print("\n" + "=" * 72)
    print("SUMMARY: data/bronze/ (Upstream Basin & ENSO Artifacts)")
    print("=" * 72)

    # 1. ERA5-Land NetCDF
    print(f"\n[1] ERA5-Land Upstream: {ERA5_OUT.relative_to(PROJECT_ROOT)}")
    if ERA5_OUT.exists():
        size_mb = ERA5_OUT.stat().st_size / (1024**2)
        with xr.open_dataset(ERA5_OUT) as ds:
            time_coord = "valid_time" if "valid_time" in ds.coords else "time"
            t_min = pd.to_datetime(ds[time_coord].min().values)
            t_max = pd.to_datetime(ds[time_coord].max().values)
            print(f"    Size      : {size_mb:.2f} MB")
            print(f"    Dimensions: {dict(ds.sizes)}")
            print(f"    Variables : {list(ds.data_vars)}")
            print(f"    Time range: {t_min:%Y-%m-%d} -> {t_max:%Y-%m-%d}")
            print(
                f"    Lat/Lon   : lat [{float(ds.latitude.min()):.2f}, {float(ds.latitude.max()):.2f}], "
                f"lon [{float(ds.longitude.min()):.2f}, {float(ds.longitude.max()):.2f}]"
            )
    else:
        print("    Status    : NOT FOUND")

    # 2. NOAA ONI Parquet
    print(f"\n[2] NOAA ENSO ONI: {ONI_OUT.relative_to(PROJECT_ROOT)}")
    if ONI_OUT.exists():
        df_oni = pd.read_parquet(ONI_OUT)
        print(f"    Size      : {ONI_OUT.stat().st_size / 1024:.2f} KB")
        print(f"    Shape     : {df_oni.shape} | Columns: {list(df_oni.columns)}")
        print(
            f"    Time range: {df_oni['valid_time'].min():%Y-%m-%d} -> "
            f"{df_oni['valid_time'].max():%Y-%m-%d}"
        )
        print(
            f"    ONI stats : min={df_oni['enso_oni'].min():.2f}, "
            f"mean={df_oni['enso_oni'].mean():.2f}, "
            f"max={df_oni['enso_oni'].max():.2f}, "
            f"missing={int(df_oni['enso_oni'].isna().sum())}"
        )
    else:
        print("    Status    : NOT FOUND")

    # 3. Mekong Upstream GeoJSON
    print(f"\n[3] Mekong Upstream Polygon: {BASIN_OUT.relative_to(PROJECT_ROOT)}")
    if BASIN_OUT.exists():
        gdf = gpd.read_file(BASIN_OUT)
        bounds = gdf.total_bounds
        print(f"    Size      : {BASIN_OUT.stat().st_size / 1024:.2f} KB")
        print(f"    CRS       : {gdf.crs} | Features: {len(gdf)} | Geom: {gdf.geom_type.tolist()}")
        print(
            f"    Bounds    : lon [{bounds[0]:.2f}, {bounds[2]:.2f}], "
            f"lat [{bounds[1]:.2f}, {bounds[3]:.2f}]"
        )
        if "source" in gdf.columns:
            print(f"    Source    : {gdf['source'].iloc[0]} (fallback={gdf['is_fallback'].iloc[0]})")
    else:
        print("    Status    : NOT FOUND")

    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest upstream Mekong ERA5-Land, NOAA ONI, and Mekong Basin polygon into data/bronze/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing files in data/bronze/.",
    )
    parser.add_argument(
        "--skip-era5",
        action="store_true",
        help="Skip Task 1 (ERA5-Land CDS download) and run Tasks 2 & 3 only.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Output dir  : %s", OUTPUT_DIR)

    if not args.skip_era5:
        fetch_era5_upstream(ERA5_OUT, force=args.force)
    else:
        logger.info("Skipping Task 1 (--skip-era5).")

    fetch_noaa_oni(ONI_OUT, force=args.force)
    prepare_mekong_upstream_polygon(BASIN_OUT, force=args.force)
    print_summary()


if __name__ == "__main__":
    main()
