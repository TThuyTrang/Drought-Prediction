"""Kiểm thử tự động cho kiến trúc MLOps: Schema Migration, Monthly Pipeline, Idempotency & Champion/Challenger."""

from __future__ import annotations

import importlib.util
import json
import pickle
import shutil
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from xgboost import XGBRegressor
from xgboost.core import XGBoostError

from drought_prediction.database.db_manager import DatabaseManager
from drought_prediction.models.future_forecaster import (
    BASIN_V2_FEATURES,
    BasinLSTMv2Forecaster,
    _load_basin_v2_models_impl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "drought_app.db"
GOLD_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
MODELS_DIR = PROJECT_ROOT / "models" / "basin_aware_v2"


def test_bundled_xgboost_matches_saved_predictions() -> None:
    bundle = _load_basin_v2_models_impl(str(MODELS_DIR))
    reference = pd.read_csv(
        PROJECT_ROOT / "reports" / "basin_aware_v2" / "test_predictions_basin_aware_v2_2022_2025.csv",
        parse_dates=["input_time"],
        float_precision="round_trip",
    ).iloc[:100]
    gold = pd.read_parquet(GOLD_PARQUET_PATH).rename(columns={"valid_time": "input_time"})
    gold["input_time"] = pd.to_datetime(gold["input_time"])
    data = reference[["input_time", "latitude", "longitude", "pred_xgb"]].merge(
        gold, on=["input_time", "latitude", "longitude"], validate="one_to_one"
    )
    assert len(data) == len(reference)
    prediction = data["spei_3m"].to_numpy() + bundle["xgb"].predict(data[BASIN_V2_FEATURES])
    np.testing.assert_allclose(prediction, data["pred_xgb"], rtol=0, atol=1e-6)


def test_xgboost_legacy_pickle_and_portable_precedence(tmp_path: Path) -> None:
    features = np.arange(16, dtype=np.float32).reshape(8, 2)
    legacy = XGBRegressor(n_estimators=2).fit(features, np.arange(8))
    with (tmp_path / "xgboost_basin_v2.pkl").open("wb") as f:
        pickle.dump(legacy, f)
    for name in ("random_forest_basin_v2.joblib", "lstm_x_scaler_v2.pkl", "lstm_y_scaler_v2.pkl"):
        joblib.dump(None, tmp_path / name)
    torch.save({"state_dict": BasinLSTMv2Forecaster().state_dict()}, tmp_path / "lstm_basin_v2.pt")
    (tmp_path / "ensemble_weights_basin_v2.json").write_text(
        json.dumps({"weights": {}}), encoding="utf-8"
    )

    loaded = _load_basin_v2_models_impl(str(tmp_path))["xgb"]
    np.testing.assert_allclose(loaded.predict(features), legacy.predict(features))

    portable = XGBRegressor(n_estimators=2).fit(features, np.arange(8) * 2)
    portable.save_model(tmp_path / "xgboost_basin_v2.ubj")
    loaded = _load_basin_v2_models_impl(str(tmp_path))["xgb"]
    np.testing.assert_allclose(loaded.predict(features), portable.predict(features))

    (tmp_path / "xgboost_basin_v2.ubj").write_bytes(b"corrupted")
    with pytest.raises(XGBoostError):
        _load_basin_v2_models_impl(str(tmp_path))


def _load_script_module(rel_path: str, module_name: str):
    script_file = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_file)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def temp_db_path(tmp_path: Path) -> Path:
    db_copy = tmp_path / "test_mlops.db"
    if PROD_DB_PATH.exists():
        shutil.copy2(PROD_DB_PATH, db_copy)
    return db_copy


def test_mlops_schema_migration_and_rbac(temp_db_path: Path) -> None:
    """Xác minh bảng pipeline_runs và alert_dispatches được migrate an toàn và bảo vệ RBAC."""
    db = DatabaseManager(db_path=temp_db_path)
    with sqlite3.connect(temp_db_path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "pipeline_runs" in tables
    assert "alert_dispatches" in tables

    # Non-admin bị từ chối đọc lịch sử MLOps
    assert db.get_pipeline_runs(actor_username="nongdan_dbscl").empty
    assert db.get_alert_dispatches(actor_username="chuyenvien_kttv").empty


def test_monthly_pipeline_simulate_dry_run_and_quality_gate(temp_db_path: Path, tmp_path: Path) -> None:
    """Kiểm thử 03_monthly_auto_update.py --mode simulate --dry-run và Data Quality Gate."""
    mod = _load_script_module("scripts/03_monthly_auto_update.py", "test_monthly_update")
    forecast_dir = tmp_path / "forecast_out"

    res = mod.run_monthly_pipeline(
        mode="simulate",
        dry_run=True,
        gold_path=GOLD_PARQUET_PATH,
        models_dir=MODELS_DIR,
        forecast_dir=forecast_dir,
        db_path=temp_db_path,
    )
    assert res["exit_code"] == 0
    assert res["status"] == "SIMULATED"
    assert res["rows_processed"] == 326
    assert res["dry_run"] is True
    # Dry-run tuyệt đối không ghi file dự báo ra đĩa
    assert not (forecast_dir / "latest_automated_forecast.parquet").exists()

    # Kiểm thử Data Quality Gate từ chối dữ liệu lỗi (thiếu ô lưới, có NaN, SPEI ngoài [-4.5, 4.5])
    bad_df = pd.DataFrame({"spei_3m": [0.0, 6.0]})
    ok_gate, errs = mod.run_data_quality_gate(bad_df, "2026-01")
    assert ok_gate is False
    assert len(errs) >= 1


def test_monthly_pipeline_idempotency_and_live_skip(temp_db_path: Path, tmp_path: Path, monkeypatch) -> None:
    """Kiểm thử tính lũy đẳng (chạy lại nhiều lần không trùng lặp bản tin) & live skip an toàn."""
    mod = _load_script_module("scripts/03_monthly_auto_update.py", "test_monthly_idempotent")
    db = DatabaseManager(db_path=temp_db_path)

    # Đảm bảo có ít nhất 1 thuê bao nông dân để kiểm chứng alert_dispatches
    db.register_farmer_subscription(
        farmer_name="Hộ kiểm thử MLOps",
        province="Bến Tre",
        farming_type="Lúa",
        contact_channel="Zalo",
    )
    forecast_dir = tmp_path / "forecast_out"

    res1 = mod.run_monthly_pipeline(
        mode="simulate",
        target_month="2026-01",
        dry_run=False,
        gold_path=GOLD_PARQUET_PATH,
        models_dir=MODELS_DIR,
        forecast_dir=forecast_dir,
        db_path=temp_db_path,
    )
    assert res1["exit_code"] == 0
    assert (forecast_dir / "latest_automated_forecast.parquet").is_file()
    assert (forecast_dir / "latest_automated_forecast.csv").is_file()
    cnt_after_1 = len(db.get_alert_dispatches(limit=500, actor_username="admin_droughtlens"))
    assert cnt_after_1 >= 1

    # Chạy lại cùng target_month -> không sinh trùng lặp bản ghi alert_dispatches
    res2 = mod.run_monthly_pipeline(
        mode="simulate",
        target_month="2026-01",
        dry_run=False,
        gold_path=GOLD_PARQUET_PATH,
        models_dir=MODELS_DIR,
        forecast_dir=forecast_dir,
        db_path=temp_db_path,
    )
    assert res2["exit_code"] == 0
    cnt_after_2 = len(db.get_alert_dispatches(limit=500, actor_username="admin_droughtlens"))
    assert cnt_after_2 == cnt_after_1

    # Chế độ live khi thiếu CDSAPI_KEY -> SKIPPED_NO_NEW_DATA và exit_code=0
    monkeypatch.delenv("CDSAPI_KEY", raising=False)
    monkeypatch.setattr(mod, "_has_cdsapi_credentials", lambda: False)
    res_live = mod.run_monthly_pipeline(
        mode="live",
        dry_run=False,
        gold_path=GOLD_PARQUET_PATH,
        models_dir=MODELS_DIR,
        forecast_dir=forecast_dir,
        db_path=temp_db_path,
    )
    assert res_live["exit_code"] == 0
    assert res_live["status"] == "SKIPPED_NO_NEW_DATA"


def test_champion_challenger_promotion_gate_and_archival(tmp_path: Path) -> None:
    """Kiểm thử quy tắc thăng hạng Champion vs. Challenger và sao lưu trọng số cũ."""
    mod = _load_script_module("scripts/04_retrain_models.py", "test_retrain_models")

    # Đạt ngưỡng: RMSE mới <= cũ và R2 mới >= cũ - 0.005
    ok1, _ = mod.evaluate_promotion_gate(new_rmse=0.220, new_r2=0.935, old_rmse=0.227, old_r2=0.937)
    assert ok1 is True

    # Không đạt: RMSE mới cao hơn Champion cũ
    ok2, _ = mod.evaluate_promotion_gate(new_rmse=0.240, new_r2=0.940, old_rmse=0.227, old_r2=0.937)
    assert ok2 is False

    # Không đạt: R2 giảm quá 0.005
    ok3, _ = mod.evaluate_promotion_gate(new_rmse=0.220, new_r2=0.930, old_rmse=0.227, old_r2=0.937)
    assert ok3 is False

    # Force promote vượt qua gate
    ok4, _ = mod.evaluate_promotion_gate(
        new_rmse=0.300, new_r2=0.800, old_rmse=0.227, old_r2=0.937, force_promote=True
    )
    assert ok4 is True

    # Sao lưu toàn bộ 6 artifact Champion vào models/archive/basin_aware_v2_<stamp>/
    archive_root = tmp_path / "archive"
    archived_dir = mod.archive_champion_models(MODELS_DIR, archive_root)
    assert archived_dir.is_dir()
    archived_names = {p.name for p in archived_dir.iterdir()}
    assert "xgboost_basin_v2.ubj" in archived_names
    assert "random_forest_basin_v2.joblib" in archived_names
    assert "lstm_basin_v2.pt" in archived_names
    assert "ensemble_weights_basin_v2.json" in archived_names
