"""Dịch vụ kiểm tra sức khỏe hệ thống, dữ liệu Gold/Silver, Model Artifacts và SQLite."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from drought_prediction.database.db_manager import DatabaseManager

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GOLD_PARQUET_REL = Path("data/gold/gold_drought_features_basin_aware.parquet")
GOLD_REFERENCE: dict[str, int] = {
    "rows": 100_082,
    "cols": 33,
    "nulls": 0,
}

SILVER_DATASETS: list[dict[str, Any]] = [
    {
        "name": "Silver Upstream Mekong Monthly",
        "rel_path": Path("data/silver/silver_upstream_mekong_monthly.parquet"),
        "expected_min_rows": 300,
    },
    {
        "name": "Silver ENSO ONI Clean",
        "rel_path": Path("data/silver/silver_enso_oni_clean.parquet"),
        "expected_min_rows": 300,
    },
]

MODEL_ARTIFACTS_SPEC: list[dict[str, Any]] = [
    {
        "name": "XGBoost v2",
        "group": "Machine Learning Models",
        "rel_path": Path("models/basin_aware_v2/xgboost_basin_v2.ubj"),
        "kind": "xgboost",
    },
    {
        "name": "Random Forest v2",
        "group": "Machine Learning Models",
        "rel_path": Path("models/basin_aware_v2/random_forest_basin_v2.joblib"),
        "kind": "joblib",
    },
    {
        "name": "LSTM v2",
        "group": "Machine Learning Models",
        "rel_path": Path("models/basin_aware_v2/lstm_basin_v2.pt"),
        "kind": "pytorch",
    },
    {
        "name": "LSTM input scaler",
        "group": "Preprocessing & Ensemble",
        "rel_path": Path("models/basin_aware_v2/lstm_x_scaler_v2.pkl"),
        "kind": "pickle",
    },
    {
        "name": "LSTM output scaler",
        "group": "Preprocessing & Ensemble",
        "rel_path": Path("models/basin_aware_v2/lstm_y_scaler_v2.pkl"),
        "kind": "pickle",
    },
    {
        "name": "Ensemble weights",
        "group": "Preprocessing & Ensemble",
        "rel_path": Path("models/basin_aware_v2/ensemble_weights_basin_v2.json"),
        "kind": "json",
    },
]


def format_file_size(size_bytes: int | None) -> str:
    """Định dạng kích thước tệp dễ đọc (B, KB, MB, GB)."""
    if size_bytes is None or size_bytes < 0:
        return "—"
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size_bytes} B"


def _format_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except OSError:
        return "—"


def check_file_health(file_path: Path) -> dict[str, Any]:
    """Kiểm tra cơ bản sự tồn tại, dung lượng và thời gian cập nhật của một tệp."""
    path = Path(file_path)
    if not path.exists():
        return {
            "exists": False,
            "readable": False,
            "size_bytes": 0,
            "size_human": "0 B",
            "updated_at": "—",
            "status": "Missing",
            "message": "Không tìm thấy tệp.",
        }
    if not path.is_file():
        return {
            "exists": True,
            "readable": False,
            "size_bytes": 0,
            "size_human": "0 B",
            "updated_at": _format_mtime(path),
            "status": "Error",
            "message": "Đường dẫn không phải tệp hợp lệ.",
        }
    try:
        stat = path.stat()
        with path.open("rb") as fh:
            fh.read(16)
        size_bytes = int(stat.st_size)
        status = "Ready" if size_bytes > 0 else "Warning"
        msg = "Tệp tồn tại và có thể đọc." if size_bytes > 0 else "Tệp rỗng (0 byte)."
        return {
            "exists": True,
            "readable": True,
            "size_bytes": size_bytes,
            "size_human": format_file_size(size_bytes),
            "updated_at": _format_mtime(path),
            "status": status,
            "message": msg,
        }
    except OSError as exc:
        return {
            "exists": True,
            "readable": False,
            "size_bytes": 0,
            "size_human": "—",
            "updated_at": _format_mtime(path),
            "status": "Error",
            "message": f"Lỗi truy cập tệp: {exc}",
        }


def inspect_parquet_metadata(
    parquet_path: Path,
    dataset_name: str,
    reference: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Đọc metadata thực tế của tệp Parquet (số dòng, số cột, null count, dtypes, schema)."""
    base = check_file_health(parquet_path)
    result: dict[str, Any] = {
        "name": dataset_name,
        "path": str(parquet_path),
        "status": base["status"],
        "exists": base["exists"],
        "readable": base["readable"],
        "size_bytes": base["size_bytes"],
        "size_human": base["size_human"],
        "updated_at": base["updated_at"],
        "rows": None,
        "cols": None,
        "null_count": None,
        "dtypes": {},
        "schema_status": "Thiếu tệp" if not base["exists"] else "Lỗi đọc",
        "message": base["message"],
        "warnings": [],
    }
    if not base["exists"] or not base["readable"]:
        return result

    try:
        pf = pq.ParquetFile(parquet_path)
        meta = pf.metadata
        arrow_schema = pf.schema_arrow
        dtypes = {field.name: str(field.type) for field in arrow_schema}

        df = pd.read_parquet(parquet_path)
        rows = int(len(df))
        cols = int(len(df.columns))
        null_count = int(df.isna().sum().sum())

        warnings: list[str] = []
        if meta is not None and int(meta.num_rows) != rows:
            warnings.append(f"Metadata Parquet ({meta.num_rows}) khác số dòng thực đọc ({rows}).")

        if reference:
            if "rows" in reference and rows < reference["rows"]:
                warnings.append(f"Số dòng thực tế ({rows:,}) nhỏ hơn ngưỡng tối thiểu ({reference['rows']:,}).")
            if "cols" in reference and cols != reference["cols"]:
                warnings.append(f"Số cột thực tế ({cols}) khác tham chiếu ({reference['cols']}).")
            if "nulls" in reference and null_count != reference["nulls"]:
                warnings.append(f"Số giá trị null ({null_count:,}) khác tham chiếu ({reference['nulls']}).")
        elif null_count > 0:
            warnings.append(f"Phát hiện {null_count:,} giá trị null trong dataset.")

        result.update(
            {
                "rows": rows,
                "cols": cols,
                "null_count": null_count,
                "dtypes": dtypes,
                "status": "Warning" if warnings else "Ready",
                "schema_status": "Cảnh báo lệch tham chiếu" if warnings else "Hợp lệ",
                "message": " ; ".join(warnings) if warnings else "Sẵn sàng, đọc dữ liệu thành công.",
                "warnings": warnings,
            }
        )
        return result
    except Exception as exc:
        result["status"] = "Error"
        result["readable"] = False
        result["schema_status"] = "Parquet lỗi / không đọc được"
        result["message"] = f"Lỗi đọc Parquet: {exc}"
        return result


def _inspect_single_model_artifact(project_root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Kiểm tra an toàn một artifact mô hình (không deserialize pickle/torch không cần thiết)."""
    path = project_root / spec["rel_path"]
    kind = spec["kind"]
    if kind == "xgboost" and not path.is_file() and path.with_suffix(".pkl").is_file():
        path = path.with_suffix(".pkl")
        kind = "pickle"
    base = check_file_health(path)
    item: dict[str, Any] = {
        "name": spec["name"],
        "group": spec["group"],
        "file_name": path.name,
        "path": str(path.relative_to(project_root)),
        "kind": kind,
        "status": base["status"],
        "size_bytes": base["size_bytes"],
        "size_human": base["size_human"],
        "updated_at": base["updated_at"],
        "format_check": base["message"],
        "details": {},
    }
    if not base["exists"] or not base["readable"]:
        return item

    try:
        if kind == "json":
            raw = path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                item["status"] = "Error"
                item["format_check"] = "JSON không phải đối tượng dict hợp lệ."
                return item
            weights = parsed.get("weights")
            if not isinstance(weights, dict) or not weights:
                item["status"] = "Warning"
                item["format_check"] = "JSON hợp lệ nhưng thiếu khóa 'weights'."
                item["details"] = {"keys": list(parsed.keys())}
                return item
            weight_sum = sum(float(v) for v in weights.values())
            item["details"] = {
                "weights": weights,
                "weight_sum": round(weight_sum, 4),
                "method": parsed.get("method", ""),
            }
            if abs(weight_sum - 1.0) > 1e-2:
                item["status"] = "Warning"
                item["format_check"] = f"Tổng trọng số ensemble = {weight_sum:.4f} (lệch 1.0)."
            else:
                item["status"] = "Ready"
                item["format_check"] = f"JSON hợp lệ (tổng trọng số = {weight_sum:.4f})."
            return item

        with path.open("rb") as fh:
            header = fh.read(16)

        if kind == "xgboost":
            if header.startswith(b"{L"):
                item["status"] = "Ready"
                item["format_check"] = "Định dạng XGBoost UBJSON (kiểm tra header an toàn)."
            else:
                item["status"] = "Warning"
                item["format_check"] = "Header không khớp định dạng XGBoost UBJSON."
            return item

        if kind == "pytorch":
            # PyTorch >=1.6 lưu state_dict dưới dạng ZIP archive (magic bytes PK\x03\x04) hoặc pickle protocol
            if header.startswith(b"PK\x03\x04") or header.startswith(b"\x80"):
                item["status"] = "Ready"
                item["format_check"] = "Định dạng checkpoint PyTorch hợp lệ (kiểm tra header an toàn)."
            else:
                item["status"] = "Warning"
                item["format_check"] = "Header tệp .pt không khớp chuẩn ZIP/Pickle thông thường."
            return item

        if kind == "pickle":
            if header.startswith(b"\x80"):
                proto = header[1] if len(header) > 1 else -1
                item["status"] = "Ready"
                item["format_check"] = f"Định dạng Pickle protocol {proto} hợp lệ (không deserialize)."
            else:
                item["status"] = "Warning"
                item["format_check"] = "Header không phải chuẩn Pickle nhị phân."
            return item

        if kind == "joblib":
            # Joblib có thể là pickle thuần (\x80) hoặc nén zlib (78 01 / 78 5E / 78 9C / 78 DA), gzip, lzma, bz2
            valid_magic = (
                header.startswith(b"\x80")
                or header.startswith(b"\x1f\x8b")
                or header.startswith(b"x\x01")
                or header.startswith(b"x^")
                or header.startswith(b"x\x9c")
                or header.startswith(b"x\xda")
                or header.startswith(b"BZh")
                or header.startswith(b"\xfd7zXZ")
            )
            if valid_magic:
                item["status"] = "Ready"
                item["format_check"] = "Định dạng Joblib hợp lệ (kiểm tra header an toàn)."
            else:
                item["status"] = "Warning"
                item["format_check"] = "Header không khớp định dạng Joblib phổ biến."
            return item

    except json.JSONDecodeError as exc:
        item["status"] = "Error"
        item["format_check"] = f"JSON không hợp lệ: {exc}"
    except Exception as exc:
        item["status"] = "Error"
        item["format_check"] = f"Lỗi kiểm tra định dạng: {exc}"
    return item


def check_model_artifacts(project_root: Path | None = None) -> list[dict[str, Any]]:
    """Kiểm tra toàn bộ 6 model artifacts bắt buộc trong `models/basin_aware_v2/`."""
    root = Path(project_root) if project_root else PROJECT_ROOT
    return [_inspect_single_model_artifact(root, spec) for spec in MODEL_ARTIFACTS_SPEC]


def check_database_health(db: DatabaseManager | None = None, db_path: Path | None = None) -> dict[str, Any]:
    """Kiểm tra sức khỏe cơ sở dữ liệu SQLite mà không làm thay đổi dữ liệu thật."""
    if db is not None:
        return db.check_database_health()
    target_path = Path(db_path) if db_path else (PROJECT_ROOT / "data" / "drought_app.db")
    if not target_path.exists():
        return {
            "status": "Missing",
            "exists": False,
            "connectable": False,
            "size_bytes": 0,
            "size_human": "0 B",
            "updated_at": "—",
            "tables": [],
            "missing_tables": ["users", "forecast_logs"],
            "users_schema_valid": False,
            "forecast_logs_schema_valid": False,
            "users_count": 0,
            "forecast_logs_count": 0,
            "audit_logs_count": 0,
            "predictions_count": 0,
            "read_write_ok": False,
            "journal_mode": "unknown",
            "sqlite_version": sqlite3.sqlite_version,
            "message": "Không tìm thấy tệp cơ sở dữ liệu SQLite.",
        }
    temp_db = DatabaseManager(db_path=target_path)
    return temp_db.check_database_health()


def run_full_health_check(
    project_root: Path | None = None,
    db: DatabaseManager | None = None,
) -> dict[str, Any]:
    """Chạy kiểm tra tổng hợp Gold Data, Silver Data, Model Artifacts và SQLite Database."""
    root = Path(project_root) if project_root else PROJECT_ROOT

    gold_info = inspect_parquet_metadata(
        parquet_path=root / GOLD_PARQUET_REL,
        dataset_name="Gold Basin-Aware Features",
        reference=GOLD_REFERENCE,
    )

    silver_list = []
    for item in SILVER_DATASETS:
        s_info = inspect_parquet_metadata(
            parquet_path=root / item["rel_path"],
            dataset_name=item["name"],
            reference=None,
        )
        if s_info["status"] == "Missing":
            s_info["status"] = "Warning"
            s_info["schema_status"] = "Lưu cục bộ (Gold-only Git)"
            s_info["message"] = "Dữ liệu thô/trung gian được lưu cục bộ, chỉ đồng bộ tầng Gold trên Git."
        silver_list.append(s_info)

    model_list = check_model_artifacts(project_root=root)
    db_info = check_database_health(db=db, db_path=root / "data" / "drought_app.db")

    all_statuses = (
        [gold_info["status"]]
        + [s["status"] for s in silver_list]
        + [m["status"] for m in model_list]
        + [db_info["status"]]
    )
    total_artifacts = len(all_statuses)
    ready_count = sum(1 for st_val in all_statuses if st_val == "Ready")
    warning_count = sum(1 for st_val in all_statuses if st_val == "Warning")
    issue_count = sum(1 for st_val in all_statuses if st_val in {"Missing", "Error"})

    return {
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_artifacts": total_artifacts,
            "ready_count": ready_count,
            "warning_count": warning_count,
            "issue_count": issue_count,
            "db_status": db_info["status"],
        },
        "gold": gold_info,
        "silver": silver_list,
        "models": model_list,
        "database": db_info,
    }
