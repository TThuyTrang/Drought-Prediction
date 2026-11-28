"""Step 04: Pipeline Huấn luyện lại Định kỳ theo Cơ chế Champion vs. Challenger (MLOps).

Quy trình:
    1. Nạp tập Gold Basin-Aware cập nhật, tạo biến mục tiêu phần dư ΔSPEI = target_spei_3m - spei_3m
       và chia Train / Validation / Test nghiêm ngặt theo thời gian (chống rò rỉ dữ liệu tương lai).
    2. Huấn luyện lại bộ 3 mô hình Challenger: Random Forest v2, XGBoost v2, LSTM v2
       và tối ưu trọng số Weighted Ensemble bằng SLSQP trên tập Validation.
    3. Đánh giá RMSE, MAE, R² trên tập Test, so sánh trực tiếp với Champion trong
       `reports/basin_aware_v2/training_summary_v2.json`.
    4. Promotion Gate: chỉ thăng hạng khi `RMSE_new <= RMSE_old` và `R2_new >= R2_old - 0.005`
       (hoặc khi truyền `--force-promote`).
    5. Trước khi ghi đè `models/basin_aware_v2/`, tự động sao lưu Champion cũ vào
       `models/archive/basin_aware_v2_<YYYYMMDD_HHMMSS>/` và ghi nhận lịch sử vào JSON.

Usage:
    uv run python scripts/04_retrain_models.py --dry-run
    uv run python scripts/04_retrain_models.py --force-promote
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for entry in (str(PROJECT_ROOT), str(SRC_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from drought_prediction.models.future_forecaster import (  # noqa: E402
    BASIN_V2_FEATURES,
    BasinLSTMv2Forecaster,
    DEFAULT_GOLD_PARQUET,
    DEFAULT_MODELS_DIR,
    LSTM_WINDOW,
)

DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "reports" / "basin_aware_v2" / "training_summary_v2.json"
DEFAULT_ARCHIVE_DIR = PROJECT_ROOT / "models" / "archive"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("04_retrain_models")


def evaluate_promotion_gate(
    new_rmse: float,
    new_r2: float,
    old_rmse: float | None,
    old_r2: float | None,
    force_promote: bool = False,
) -> tuple[bool, str]:
    """Quy tắc thăng hạng Champion vs. Challenger."""
    if force_promote:
        return True, f"Thăng hạng bắt buộc (--force-promote): RMSE={new_rmse:.4f}, R²={new_r2:.4f}."
    if old_rmse is None or old_r2 is None:
        return True, f"Chưa có chỉ số Champion cũ — chấp nhận Challenger (RMSE={new_rmse:.4f}, R²={new_r2:.4f})."
    rmse_ok = new_rmse <= old_rmse
    r2_ok = new_r2 >= (old_r2 - 0.005)
    if rmse_ok and r2_ok:
        return (
            True,
            f"Challenger vượt Promotion Gate: RMSE {new_rmse:.4f} <= {old_rmse:.4f} "
            f"và R² {new_r2:.4f} >= {old_r2 - 0.005:.4f}.",
        )
    return (
        False,
        f"Challenger không đạt Promotion Gate: RMSE {new_rmse:.4f} vs Champion {old_rmse:.4f}, "
        f"R² {new_r2:.4f} vs ngưỡng {old_r2 - 0.005:.4f}. Giữ nguyên Champion hiện tại.",
    )


def archive_champion_models(models_dir: Path, archive_root: Path) -> Path:
    """Sao lưu toàn bộ trọng số Champion hiện tại vào `models/archive/basin_aware_v2_<YYYYMMDD_HHMMSS>/`."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = Path(archive_root) / f"basin_aware_v2_{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    for item in Path(models_dir).iterdir():
        if item.is_file():
            shutil.copy2(item, dest / item.name)
    return dest


def _prepare_supervised_dataset(gold_df: pd.DataFrame) -> pd.DataFrame:
    df = gold_df.copy()
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df = df.sort_values(["latitude", "longitude", "valid_time"]).reset_index(drop=True)
    df["target_spei_3m"] = df.groupby(["latitude", "longitude"])["spei_3m"].shift(-1)
    df["target_time"] = df.groupby(["latitude", "longitude"])["valid_time"].shift(-1)
    df["delta_spei"] = df["target_spei_3m"] - df["spei_3m"]
    df = df.dropna(subset=BASIN_V2_FEATURES + ["target_spei_3m", "delta_spei"]).reset_index(drop=True)
    return df


def _build_lstm_sequences(
    df: pd.DataFrame,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    window: int,
    split_years: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tensor chuỗi thời gian (N, window, 29) không rò rỉ dữ liệu tương lai."""
    x_scaled = x_scaler.transform(df[BASIN_V2_FEATURES].to_numpy(dtype=np.float32))
    y_scaled = y_scaler.transform(df[["delta_spei"]].to_numpy(dtype=np.float32)).ravel()

    df_work = df[["latitude", "longitude", "valid_time", "spei_3m", "target_spei_3m"]].copy()
    df_work["target_year"] = pd.to_datetime(df["target_time"]).dt.year
    df_work["row_idx"] = np.arange(len(df_work))

    seqs, targets_scaled, base_speis, true_targets = [], [], [], []
    for _, grp in df_work.groupby(["latitude", "longitude"], sort=False):
        idxs = grp["row_idx"].to_numpy()
        tyears = grp["target_year"].to_numpy()
        bspei = grp["spei_3m"].to_numpy()
        tspei = grp["target_spei_3m"].to_numpy()
        if len(idxs) < window:
            continue
        for pos in range(window - 1, len(idxs)):
            if int(tyears[pos]) in split_years:
                win_idxs = idxs[pos - window + 1 : pos + 1]
                seqs.append(x_scaled[win_idxs])
                targets_scaled.append(y_scaled[idxs[pos]])
                base_speis.append(bspei[pos])
                true_targets.append(tspei[pos])

    return (
        np.asarray(seqs, dtype=np.float32),
        np.asarray(targets_scaled, dtype=np.float32),
        np.asarray(base_speis, dtype=np.float64),
        np.asarray(true_targets, dtype=np.float64),
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Bias": float(np.mean(y_pred - y_true)),
    }


def _optimize_ensemble_weights(
    y_true: np.ndarray,
    pred_rf: np.ndarray,
    pred_xgb: np.ndarray,
    pred_lstm: np.ndarray,
) -> dict[str, float]:
    def loss_fn(w: np.ndarray) -> float:
        blend = w[0] * pred_rf + w[1] * pred_xgb + w[2] * pred_lstm
        return float(np.mean((y_true - blend) ** 2))

    res = minimize(
        loss_fn,
        x0=np.array([1 / 3, 1 / 3, 1 / 3]),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = res.x if res.success else np.array([1 / 3, 1 / 3, 1 / 3])
    return {"w_rf": float(w[0]), "w_xgb": float(w[1]), "w_lstm": float(w[2])}


def run_retraining_pipeline(
    force_promote: bool = False,
    dry_run: bool = False,
    fast_dev: bool = False,
    gold_path: Path = DEFAULT_GOLD_PARQUET,
    models_dir: Path = DEFAULT_MODELS_DIR,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
) -> dict[str, Any]:
    """Thực thi huấn luyện lại Challenger, so sánh Champion và thăng hạng có kiểm soát."""
    t0 = time.perf_counter()
    logger.info(
        "=== Bắt đầu Retrain Champion vs. Challenger | force_promote=%s | dry_run=%s | fast_dev=%s ===",
        force_promote,
        dry_run,
        fast_dev,
    )

    gold_df = pd.read_parquet(gold_path)
    sup_df = _prepare_supervised_dataset(gold_df)
    target_years = pd.to_datetime(sup_df["target_time"]).dt.year

    max_year = int(target_years.max())
    test_years = set(range(max_year - 3, max_year + 1))  # 4 năm gần nhất (VD: 2022–2025)
    val_years = set(range(max_year - 6, max_year - 3))   # 3 năm validation (VD: 2019–2021)
    train_years = set(int(y) for y in target_years.unique() if y < min(val_years))

    tr_df = sup_df[target_years.isin(train_years)].reset_index(drop=True)
    va_df = sup_df[target_years.isin(val_years)].reset_index(drop=True)
    te_df = sup_df[target_years.isin(test_years)].reset_index(drop=True)

    logger.info(
        "Chia tập theo thời gian: Train=%d (%d–%d) | Val=%d (%d–%d) | Test=%d (%d–%d)",
        len(tr_df), min(train_years), max(train_years),
        len(va_df), min(val_years), max(val_years),
        len(te_df), min(test_years), max(test_years),
    )

    X_tr = tr_df[BASIN_V2_FEATURES].to_numpy(dtype=np.float32)
    y_tr = tr_df["delta_spei"].to_numpy(dtype=np.float32)
    X_va = va_df[BASIN_V2_FEATURES].to_numpy(dtype=np.float32)
    y_va = va_df["delta_spei"].to_numpy(dtype=np.float32)
    X_te = te_df[BASIN_V2_FEATURES].to_numpy(dtype=np.float32)

    # 1. Random Forest Challenger
    rf_model = RandomForestRegressor(
        n_estimators=40 if fast_dev else 300,
        max_depth=12 if fast_dev else 16,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    rf_model.fit(X_tr, y_tr)
    va_rf = va_df["spei_3m"].to_numpy() + rf_model.predict(X_va)
    te_rf = te_df["spei_3m"].to_numpy() + rf_model.predict(X_te)

    # 2. XGBoost Challenger
    xgb_model = XGBRegressor(
        n_estimators=80 if fast_dev else 600,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    va_xgb = va_df["spei_3m"].to_numpy() + xgb_model.predict(X_va)
    te_xgb = te_df["spei_3m"].to_numpy() + xgb_model.predict(X_te)

    # 3. LSTM Challenger
    x_scaler = StandardScaler().fit(X_tr)
    y_scaler = StandardScaler().fit(y_tr.reshape(-1, 1))
    X_tr_seq, y_tr_seq, _, _ = _build_lstm_sequences(sup_df, x_scaler, y_scaler, LSTM_WINDOW, train_years)
    X_va_seq, y_va_seq, va_base_lstm, va_true_lstm = _build_lstm_sequences(sup_df, x_scaler, y_scaler, LSTM_WINDOW, val_years)
    X_te_seq, _, te_base_lstm, te_true_lstm = _build_lstm_sequences(sup_df, x_scaler, y_scaler, LSTM_WINDOW, test_years)

    torch.manual_seed(42)
    lstm_model = BasinLSTMv2Forecaster(input_size=len(BASIN_V2_FEATURES))
    optimizer = torch.optim.AdamW(lstm_model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.HuberLoss()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq)),
        batch_size=512 if fast_dev else 256,
        shuffle=True,
    )
    epochs = 2 if fast_dev else 15
    lstm_model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(lstm_model(bx), by)
            loss.backward()
            optimizer.step()

    lstm_model.eval()
    with torch.no_grad():
        va_delta_lstm = y_scaler.inverse_transform(
            lstm_model(torch.from_numpy(X_va_seq)).numpy().reshape(-1, 1)
        ).ravel()
        te_delta_lstm = y_scaler.inverse_transform(
            lstm_model(torch.from_numpy(X_te_seq)).numpy().reshape(-1, 1)
        ).ravel()
    va_lstm = va_base_lstm + va_delta_lstm
    te_lstm = te_base_lstm + te_delta_lstm

    # Đồng bộ độ dài tối thiểu trên Val/Test (phòng trường hợp lưới thiếu cửa sổ 12 tháng)
    n_va = min(len(va_rf), len(va_xgb), len(va_lstm))
    n_te = min(len(te_rf), len(te_xgb), len(te_lstm))
    y_va_true = va_true_lstm[:n_va]
    y_te_true = te_true_lstm[:n_te]

    weights = _optimize_ensemble_weights(y_va_true, va_rf[:n_va], va_xgb[:n_va], va_lstm[:n_va])
    te_ens = weights["w_rf"] * te_rf[:n_te] + weights["w_xgb"] * te_xgb[:n_te] + weights["w_lstm"] * te_lstm[:n_te]
    va_ens = weights["w_rf"] * va_rf[:n_va] + weights["w_xgb"] * va_xgb[:n_va] + weights["w_lstm"] * va_lstm[:n_va]

    challenger_metrics = {
        "Random Forest": _compute_metrics(y_te_true, te_rf[:n_te]),
        "XGBoost": _compute_metrics(y_te_true, te_xgb[:n_te]),
        "LSTM": _compute_metrics(y_te_true, te_lstm[:n_te]),
        "Weighted Ensemble": _compute_metrics(y_te_true, te_ens),
    }

    # Đọc chỉ số Champion hiện tại
    champion_summary: dict[str, Any] = {}
    old_rmse: float | None = None
    old_r2: float | None = None
    if Path(summary_path).is_file():
        champion_summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        ens_old = champion_summary.get("test_metrics_basin_aware_v2", {}).get("Weighted Ensemble", {})
        old_rmse = ens_old.get("RMSE")
        old_r2 = ens_old.get("R2")

    new_ens = challenger_metrics["Weighted Ensemble"]
    promoted, gate_reason = evaluate_promotion_gate(
        new_rmse=new_ens["RMSE"],
        new_r2=new_ens["R2"],
        old_rmse=old_rmse,
        old_r2=old_r2,
        force_promote=force_promote,
    )
    logger.info("Kết quả Promotion Gate: promoted=%s | %s", promoted, gate_reason)

    archived_path: str | None = None
    if promoted and not dry_run:
        arch = archive_champion_models(Path(models_dir), Path(archive_dir))
        archived_path = str(arch)
        logger.info("Đã sao lưu Champion cũ vào: %s", archived_path)

        mdir = Path(models_dir)
        mdir.mkdir(parents=True, exist_ok=True)
        # Ghi nguyên tử từng artifact
        tmp_xgb = mdir / "xgboost_basin_v2.pkl.tmp"
        with tmp_xgb.open("wb") as f:
            pickle.dump(xgb_model, f)
        os.replace(tmp_xgb, mdir / "xgboost_basin_v2.pkl")

        tmp_rf = mdir / "random_forest_basin_v2.joblib.tmp"
        joblib.dump(rf_model, tmp_rf, compress=3)
        os.replace(tmp_rf, mdir / "random_forest_basin_v2.joblib")

        tmp_sx = mdir / "lstm_x_scaler_v2.pkl.tmp"
        joblib.dump(x_scaler, tmp_sx)
        os.replace(tmp_sx, mdir / "lstm_x_scaler_v2.pkl")

        tmp_sy = mdir / "lstm_y_scaler_v2.pkl.tmp"
        joblib.dump(y_scaler, tmp_sy)
        os.replace(tmp_sy, mdir / "lstm_y_scaler_v2.pkl")

        tmp_lstm = mdir / "lstm_basin_v2.pt.tmp"
        torch.save(
            {
                "state_dict": lstm_model.state_dict(),
                "features": list(BASIN_V2_FEATURES),
                "input_size": len(BASIN_V2_FEATURES),
                "hidden_1": 64,
                "hidden_2": 32,
                "dropout": 0.35,
                "window": LSTM_WINDOW,
            },
            tmp_lstm,
        )
        os.replace(tmp_lstm, mdir / "lstm_basin_v2.pt")

        ens_payload = {
            "method": "SLSQP minimizing validation MSE on reconstructed SPEI-3",
            "weights": weights,
            "validation_metrics": _compute_metrics(y_va_true, va_ens),
            "test_metrics": new_ens,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp_ens = mdir / "ensemble_weights_basin_v2.json.tmp"
        tmp_ens.write_text(json.dumps(ens_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_ens, mdir / "ensemble_weights_basin_v2.json")

        # Cập nhật lịch sử vào training_summary_v2.json
        history = list(champion_summary.get("retrain_history", []))
        history.append(
            {
                "promoted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "archive_dir": archived_path,
                "reason": gate_reason,
                "weights": weights,
                "test_metrics": challenger_metrics,
            }
        )
        champion_summary["ensemble_v2_weights"] = weights
        champion_summary["test_metrics_basin_aware_v2"] = challenger_metrics
        champion_summary["retrain_history"] = history
        tmp_sum = Path(summary_path).with_suffix(".json.tmp")
        tmp_sum.parent.mkdir(parents=True, exist_ok=True)
        tmp_sum.write_text(json.dumps(champion_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_sum, Path(summary_path))
        logger.info("Đã thăng hạng Challenger thành Champion mới và cập nhật %s.", summary_path)

    return {
        "promoted": promoted,
        "dry_run": dry_run,
        "reason": gate_reason,
        "archived_path": archived_path,
        "weights": weights,
        "challenger_metrics": challenger_metrics,
        "champion_old": {"RMSE": old_rmse, "R2": old_r2},
        "duration_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Huấn luyện lại bộ mô hình Basin-Aware v2 theo cơ chế Champion vs. Challenger."
    )
    parser.add_argument("--force-promote", action="store_true", help="Bắt buộc thăng hạng Challenger mới.")
    parser.add_argument("--dry-run", action="store_true", help="Chạy đánh giá nhưng không ghi đè mô hình Champion.")
    parser.add_argument("--fast-dev", action="store_true", help="Cấu hình nhẹ phục vụ kiểm thử nhanh.")
    args = parser.parse_args()

    res = run_retraining_pipeline(
        force_promote=args.force_promote,
        dry_run=args.dry_run,
        fast_dev=args.fast_dev,
    )
    logger.info("Hoàn tất retrain trong %.2fs | promoted=%s", res["duration_sec"], res["promoted"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
