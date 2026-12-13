"""Dịch vụ xử lý và tổng hợp dữ liệu thời tiết – thủy văn – hạn hán cho Trang chủ DroughtLens ĐBSCL."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from drought_prediction.analytics.recommendations import (
    ALL_MEKONG_PROVINCES,
    COASTAL_PROVINCES,
    format_province_name,
)

BULLETIN_PERIODS: list[dict[str, Any]] = [
    {
        "label": "Mới nhất — Tháng 12/2025 (ERA5-Land)",
        "year": 2025,
        "month": 12,
        "is_historical_event": False,
        "data_type_label": "Tái phân tích ERA5-Land mới nhất",
    },
    {
        "label": "Sự kiện hạn mùa khô — Tháng 04/2024 (Lịch sử)",
        "year": 2024,
        "month": 4,
        "is_historical_event": True,
        "data_type_label": "Dữ liệu lịch sử",
    },
    {
        "label": "Sự kiện hạn mặn kỷ lục — Tháng 03/2020 (Lịch sử)",
        "year": 2020,
        "month": 3,
        "is_historical_event": True,
        "data_type_label": "Dữ liệu lịch sử",
    },
    {
        "label": "Sự kiện hạn lịch sử — Tháng 03/2016 (Lịch sử)",
        "year": 2016,
        "month": 3,
        "is_historical_event": True,
        "data_type_label": "Dữ liệu lịch sử",
    },
]


def get_dynamic_bulletin_periods(prov_monthly: pd.DataFrame) -> list[dict[str, Any]]:
    """Tạo danh sách kỳ bản tin với mục đầu tiên luôn tự động bắt theo tháng mới nhất trong Gold."""
    if prov_monthly.empty or "valid_time" not in prov_monthly.columns:
        return list(BULLETIN_PERIODS)
    max_ts = pd.to_datetime(prov_monthly["valid_time"]).max()
    latest_y, latest_m = int(max_ts.year), int(max_ts.month)
    latest_entry = {
        "label": f"Kỳ quan trắc mới nhất — Tháng {latest_m:02d}/{latest_y} (Chốt tháng tròn)",
        "year": latest_y,
        "month": latest_m,
        "is_historical_event": False,
        "data_type_label": "Quan trắc ERA5-Land (Chốt tháng tròn)",
    }
    return [latest_entry] + [p for p in BULLETIN_PERIODS if p["is_historical_event"]]


def describe_soil_moisture_status(swvl1: float | None) -> dict[str, str]:
    """Dịch giá trị độ ẩm đất tầng mặt SWVL1 (m³/m³) sang nhãn trực quan dễ hiểu cho nông dân."""
    if swvl1 is None:
        return {"label": "Chưa có dữ liệu", "color": "#64748b", "bg": "#f1f5f9"}
    if swvl1 >= 0.30:
        return {"label": "Đất đủ ẩm", "color": "#15803d", "bg": "#dcfce7"}
    if swvl1 >= 0.20:
        return {"label": "Hơi khô", "color": "#b45309", "bg": "#fef3c7"}
    return {"label": "Khô hạn", "color": "#b91c1c", "bg": "#fee2e2"}


def _format_ym_labels(ym_str: str) -> tuple[str, str]:
    """Chuyển 'YYYY-MM' thành ('TMM/YYYY', 'Tháng MM/YYYY')."""
    try:
        ts = pd.Timestamp(f"{ym_str.strip()}-01")
        return f"T{ts.month:02d}/{ts.year}", f"Tháng {ts.month:02d}/{ts.year}"
    except Exception:
        return ym_str, ym_str


def _build_farmer_forecast_conclusion(province: str, forecast_month_full: str, pred_spei: float | None) -> str:
    """Sinh câu kết luận 1 dòng cực dễ hiểu cho nông dân từ SPEI-3m dự báo AI."""
    if pred_spei is None:
        return f"Chưa có dữ liệu dự báo AI cho tỉnh {province} trong {forecast_month_full}."
    if pred_spei > -0.5:
        return (
            f"Dự báo {forecast_month_full} tại {province} chưa có nguy cơ hạn hán; "
            "bà con yên tâm duy trì lịch canh tác bình thường và theo dõi định kỳ."
        )
    if pred_spei > -1.0:
        return (
            f"Dự báo {forecast_month_full} tại {province} bắt đầu hơi khô (Hạn nhẹ D1); "
            "nên chủ động kiểm tra nguồn nước tưới và tiết kiệm nước."
        )
    if pred_spei > -1.5:
        return (
            f"Cảnh báo {forecast_month_full} tại {province} có nguy cơ Hạn vừa (D2); "
            "bà con cần tranh thủ trữ nước ngọt vào ao, mương vườn và đo mặn trước khi tưới."
        )
    if pred_spei > -2.0:
        return (
            f"Rủi ro cao: {forecast_month_full} tại {province} dự báo Hạn nặng (D3); "
            "cần ưu tiên giữ nước sinh hoạt, bảo vệ vườn cây ăn trái và tránh xuống giống lúa mới."
        )
    return (
        f"Báo động đỏ: {forecast_month_full} tại {province} dự báo Hạn cực đoan (D4); "
        "cần kích hoạt ngay phương án ứng phó hạn mặn khẩn cấp theo khuyến cáo địa phương."
    )


def load_latest_ai_forecast_summary(forecast_parquet_path: str | Path) -> dict[str, Any]:
    """Đọc tệp dự báo AI mới nhất (`latest_automated_forecast.parquet`) và tổng hợp cho 13 tỉnh ĐBSCL."""
    path = Path(forecast_parquet_path)
    empty: dict[str, Any] = {
        "has_forecast": False,
        "base_month": "",
        "base_month_label": "N/A",
        "base_month_full": "Chưa cập nhật",
        "forecast_month": "",
        "forecast_month_label": "N/A",
        "forecast_month_full": "Chưa cập nhật",
        "pipeline_mode": "unknown",
        "provinces": {},
    }
    if not path.is_file():
        return empty
    try:
        df = pd.read_parquet(path)
    except Exception:
        return empty
    if df.empty or "pred_spei_3m" not in df.columns:
        return empty

    base_month = str(df["base_month"].iloc[0]) if "base_month" in df.columns else ""
    forecast_month = str(df["forecast_month"].iloc[0]) if "forecast_month" in df.columns else ""
    pipeline_mode = str(df["pipeline_mode"].iloc[0]) if "pipeline_mode" in df.columns else "live"

    base_short, base_full = _format_ym_labels(base_month)
    fc_short, fc_full = _format_ym_labels(forecast_month)

    prov_col = "province_display" if "province_display" in df.columns else "province"
    work = df.copy()
    work["_prov_disp"] = work[prov_col].map(format_province_name)

    provinces_map: dict[str, dict[str, Any]] = {}
    for prov_name, grp in work.groupby("_prov_disp"):
        p_name = str(prov_name)
        is_coastal = p_name in COASTAL_PROVINCES
        pred_mean = _safe_float(grp["pred_spei_3m"].mean())
        pred_min = _safe_float(grp["pred_spei_3m"].min())
        pred_max = _safe_float(grp["pred_spei_3m"].max())
        pred_std = _safe_float(grp["pred_spei_3m"].std()) if len(grp) > 1 else 0.0
        cur_spei = _safe_float(grp["spei_3m"].mean()) if "spei_3m" in grp.columns else None
        temp_c = _safe_float(grp["temp_mean_celsius"].mean()) if "temp_mean_celsius" in grp.columns else None
        precip_mm = _safe_float(grp["precip_monthly_mm"].mean()) if "precip_monthly_mm" in grp.columns else None

        provinces_map[p_name] = {
            "province": p_name,
            "zone_label": "Ven biển" if is_coastal else "Nội địa",
            "is_coastal": is_coastal,
            "has_data": pred_mean is not None,
            "pred_spei_3m": pred_mean,
            "pred_min": pred_min,
            "pred_max": pred_max,
            "pred_std": pred_std,
            "current_spei": cur_spei,
            "temp_c": temp_c,
            "precip_mm": precip_mm,
            "grid_count": int(len(grp)),
            "farmer_conclusion": _build_farmer_forecast_conclusion(p_name, fc_full, pred_mean),
        }

    return {
        "has_forecast": bool(provinces_map),
        "base_month": base_month,
        "base_month_label": base_short,
        "base_month_full": base_full,
        "forecast_month": forecast_month,
        "forecast_month_label": fc_short,
        "forecast_month_full": fc_full,
        "pipeline_mode": pipeline_mode,
        "provinces": provinces_map,
    }


def get_province_ai_forecast(forecast_summary: dict[str, Any], province: str) -> dict[str, Any]:
    """Lấy bản tin dự báo AI cho một tỉnh cụ thể từ `load_latest_ai_forecast_summary`."""
    provs = forecast_summary.get("provinces") or {}
    if province in provs:
        return provs[province]
    is_coastal = province in COASTAL_PROVINCES
    return {
        "province": province,
        "zone_label": "Ven biển" if is_coastal else "Nội địa",
        "is_coastal": is_coastal,
        "has_data": False,
        "pred_spei_3m": None,
        "pred_min": None,
        "pred_max": None,
        "pred_std": None,
        "current_spei": None,
        "temp_c": None,
        "precip_mm": None,
        "grid_count": 0,
        "farmer_conclusion": f"Chưa có dữ liệu dự báo AI mới nhất cho tỉnh {province}.",
    }


def get_all_13_provinces_forecast_grid_data(
    forecast_summary: dict[str, Any],
    zone_filter: str = "Tất cả",
    alert_filter: str = "Tất cả",
    sort_by: str = "Rủi ro hạn cao nhất",
) -> list[dict[str, Any]]:
    """Tạo danh sách chuẩn đủ 13 tỉnh ĐBSCL từ dữ liệu Dự báo AI mới nhất."""
    provs = forecast_summary.get("provinces") or {}
    items: list[dict[str, Any]] = []
    for prov in ALL_MEKONG_PROVINCES:
        is_coastal = prov in COASTAL_PROVINCES
        zone_label = "Ven biển" if is_coastal else "Nội địa"
        rec = provs.get(prov)
        if rec is not None and rec.get("has_data"):
            pred_spei = _safe_float(rec.get("pred_spei_3m"))
            temp_c = _safe_float(rec.get("temp_c"))
            precip_mm = _safe_float(rec.get("precip_mm"))
            has_data = True
        else:
            pred_spei = temp_c = precip_mm = None
            has_data = False

        if zone_filter != "Tất cả" and zone_label != zone_filter:
            continue
        if alert_filter == "Có cảnh báo (D1–D4)":
            if pred_spei is None or pred_spei > -0.5:
                continue
        elif alert_filter == "Bình thường (D0)":
            if pred_spei is None or pred_spei <= -0.5:
                continue

        items.append(
            {
                "province": prov,
                "zone_label": zone_label,
                "is_coastal": is_coastal,
                "has_data": has_data,
                "temp_c": temp_c,
                "precip_mm": precip_mm,
                "spei_3m": pred_spei,
                "swvl1": None,
            }
        )

    if sort_by == "Rủi ro hạn cao nhất":
        items.sort(key=lambda x: (x["spei_3m"] is None, x["spei_3m"] if x["spei_3m"] is not None else 999.0, x["province"]))
    elif sort_by == "Nhiệt độ cao nhất":
        items.sort(key=lambda x: (x["temp_c"] is None, -(x["temp_c"] if x["temp_c"] is not None else -999.0), x["province"]))
    else:
        items.sort(key=lambda x: x["province"])
    return items


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def load_province_monthly_summary(parquet_path: str | Path) -> pd.DataFrame:
    """Đọc dữ liệu Gold Parquet và tổng hợp trung bình cấp tỉnh theo từng tháng."""
    path = Path(parquet_path)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df["province_display"] = df["province"].map(format_province_name)
    prov_monthly = (
        df.groupby(["valid_time", "year", "month", "province_display", "is_coastal_zone"], as_index=False)
        .agg(
            spei_3m=("spei_3m", "mean"),
            precip_monthly_mm=("precip_monthly_mm", "mean"),
            temp_mean_celsius=("temp_mean_celsius", "mean"),
            soil_moisture_surface=("soil_moisture_surface", "mean"),
            water_balance_mm=("water_balance_mm", "mean"),
            upstream_spei_3m=("upstream_spei_3m", "first"),
            upstream_precip_mm=("upstream_precip_mm", "first"),
            upstream_swvl1=("upstream_swvl1", "first"),
            enso_oni=("enso_oni", "first"),
        )
        .sort_values(["valid_time", "province_display"])
        .reset_index(drop=True)
    )
    prov_monthly["zone_label"] = prov_monthly["is_coastal_zone"].map({1: "Ven biển", 0: "Nội địa"})
    return prov_monthly


def get_province_recent_trend(
    prov_monthly: pd.DataFrame,
    province: str,
    year: int,
    month: int,
    window_months: int = 12,
) -> pd.DataFrame:
    """Lấy chuỗi diễn biến `window_months` tháng gần nhất kết thúc tại (year, month) cho 1 tỉnh."""
    if prov_monthly.empty:
        return pd.DataFrame()
    target_ts = pd.Timestamp(year=int(year), month=int(month), day=1)
    sub = prov_monthly[
        (prov_monthly["province_display"] == province)
        & (prov_monthly["valid_time"] <= target_ts)
    ].sort_values("valid_time")
    return sub.tail(int(window_months)).reset_index(drop=True)


def _describe_soil_trend(trend_df: pd.DataFrame, cur_swvl: float | None) -> str:
    if cur_swvl is None or trend_df.empty or len(trend_df) < 2:
        return ""
    prev_vals = trend_df["soil_moisture_surface"].iloc[:-1].dropna()
    if prev_vals.empty:
        return ""
    prev_mean = float(prev_vals.tail(3).mean())
    diff = cur_swvl - prev_mean
    if diff <= -0.02:
        return "Độ ẩm đất tầng mặt giảm so với trung bình 3 tháng trước."
    if diff >= 0.02:
        return "Độ ẩm đất tầng mặt tăng hơn so với trung bình 3 tháng trước."
    return "Độ ẩm đất tầng mặt tương đối ổn định so với 3 tháng gần đây."


def get_province_snapshot(
    prov_monthly: pd.DataFrame,
    province: str,
    year: int,
    month: int,
    data_type_label: str = "Tái phân tích ERA5-Land mới nhất",
    is_historical_event: bool = False,
) -> dict[str, Any]:
    """Trả về bản ghi tổng hợp thực tế cho Hero Weather & Drought Card của một tỉnh."""
    is_coastal = province in COASTAL_PROVINCES
    zone_label = "Ven biển" if is_coastal else "Nội địa"
    period_text = f"Tháng {int(month):02d}/{int(year)}"

    empty_payload: dict[str, Any] = {
        "province": province,
        "zone_label": zone_label,
        "is_coastal": is_coastal,
        "year": int(year),
        "month": int(month),
        "period_text": period_text,
        "data_type_label": "Chưa có dữ liệu",
        "is_historical_event": is_historical_event,
        "has_data": False,
        "temp_c": None,
        "precip_mm": None,
        "swvl1": None,
        "spei_3m": None,
        "upstream_precip_mm": None,
        "upstream_spei_3m": None,
        "enso_oni": None,
        "plain_summary": f"Chưa có dữ liệu quan trắc/tái phân tích cho tỉnh {province} trong {period_text}.",
    }
    if prov_monthly.empty:
        return empty_payload

    row_df = prov_monthly[
        (prov_monthly["province_display"] == province)
        & (prov_monthly["year"] == int(year))
        & (prov_monthly["month"] == int(month))
    ]
    if row_df.empty:
        return empty_payload

    row = row_df.iloc[0]
    temp_c = _safe_float(row.get("temp_mean_celsius"))
    precip_mm = _safe_float(row.get("precip_monthly_mm"))
    swvl1 = _safe_float(row.get("soil_moisture_surface"))
    spei_3m = _safe_float(row.get("spei_3m"))
    up_precip = _safe_float(row.get("upstream_precip_mm"))
    up_spei = _safe_float(row.get("upstream_spei_3m"))
    enso_oni = _safe_float(row.get("enso_oni"))

    trend_df = get_province_recent_trend(prov_monthly, province, year, month, window_months=6)
    soil_note = _describe_soil_trend(trend_df, swvl1)

    if spei_3m is None:
        status_sentence = f"Chưa đủ chỉ số SPEI-3m để đánh giá mức hạn tại {province} trong {period_text}."
    elif spei_3m > -0.5:
        status_sentence = (
            f"Tình hình khô hạn tại {province} ({period_text}) ở mức Bình thường / Ẩm. "
            f"{soil_note} Người dân duy trì lịch canh tác định kỳ và tiếp tục theo dõi bản tin thủy văn."
        )
    elif spei_3m > -1.0:
        status_sentence = (
            f"Tình hình hạn tại {province} ({period_text}) ở mức Hạn nhẹ (D1). "
            f"{soil_note} Người dân nên chủ động kiểm tra nguồn nước và tiết kiệm nước tưới."
        )
    elif spei_3m > -1.5:
        status_sentence = (
            f"Tình hình hạn tại {province} ({period_text}) đang ở mức Hạn vừa (D2 — Cảnh báo). "
            f"{soil_note} Cần chủ động trữ nước ngọt và kiểm tra độ mặn trước khi lấy nước sản xuất."
        )
    elif spei_3m > -2.0:
        status_sentence = (
            f"Tình hình hạn tại {province} ({period_text}) ở mức Hạn nặng (D3 — Rủi ro cao). "
            f"{soil_note} Cần ưu tiên bảo vệ nguồn nước sinh hoạt và diện tích cây trồng trọng điểm."
        )
    else:
        status_sentence = (
            f"Tình hình hạn tại {province} ({period_text}) ở mức Hạn cực đoan (D4 — Báo động đỏ). "
            f"{soil_note} Cần áp dụng ngay các biện pháp phòng chống hạn mặn khẩn cấp theo khuyến cáo địa phương."
        )

    return {
        "province": province,
        "zone_label": zone_label,
        "is_coastal": is_coastal,
        "year": int(year),
        "month": int(month),
        "period_text": period_text,
        "data_type_label": data_type_label,
        "is_historical_event": is_historical_event,
        "has_data": True,
        "temp_c": temp_c,
        "precip_mm": precip_mm,
        "swvl1": swvl1,
        "spei_3m": spei_3m,
        "upstream_precip_mm": up_precip,
        "upstream_spei_3m": up_spei,
        "enso_oni": enso_oni,
        "plain_summary": " ".join(status_sentence.split()),
    }


def build_upstream_enso_narrative(
    snapshot: dict[str, Any],
    trend_df: pd.DataFrame,
) -> dict[str, Any]:
    """Diễn giải tín hiệu Thượng nguồn Mê Kông & ENSO hoàn toàn dựa trên số liệu thực tế."""
    up_precip = snapshot.get("upstream_precip_mm")
    up_spei = snapshot.get("upstream_spei_3m")
    enso_oni = snapshot.get("enso_oni")

    if up_precip is None and up_spei is None and enso_oni is None:
        return {
            "has_signal": False,
            "enso_phase": "Chưa có dữ liệu cập nhật",
            "upstream_status": "Chưa có dữ liệu cập nhật",
            "narrative": "Chưa có dữ liệu cập nhật về tín hiệu thượng nguồn Mê Kông và chỉ số ENSO cho kỳ này.",
        }

    # Đánh giá xu hướng mưa thượng nguồn so với 3 tháng liền trước (nếu có)
    up_trend_text = "Chưa đủ chuỗi để so sánh xu hướng"
    if up_precip is not None and not trend_df.empty and len(trend_df) >= 2:
        prev_up = trend_df["upstream_precip_mm"].iloc[:-1].dropna()
        if not prev_up.empty:
            prev_mean = float(prev_up.tail(3).mean())
            if up_precip < prev_mean * 0.85:
                up_trend_text = "có xu hướng giảm so với 3 tháng trước"
            elif up_precip > prev_mean * 1.15:
                up_trend_text = "có xu hướng tăng so với 3 tháng trước"
            else:
                up_trend_text = "tương đối ổn định so với 3 tháng trước"

    if enso_oni is None:
        enso_phase = "Chưa có dữ liệu cập nhật"
    elif enso_oni >= 0.5:
        enso_phase = f"El Niño (ONI {enso_oni:+.2f})"
    elif enso_oni <= -0.5:
        enso_phase = f"La Niña (ONI {enso_oni:+.2f})"
    else:
        enso_phase = f"Trung tính (ONI {enso_oni:+.2f})"

    if up_spei is None:
        upstream_status = "Chưa có dữ liệu cập nhật"
    elif up_spei <= -1.0:
        upstream_status = f"Khô hạn (SPEI-3m thượng nguồn {up_spei:+.2f})"
    elif up_spei <= -0.5:
        upstream_status = f"Thiếu ẩm nhẹ (SPEI-3m thượng nguồn {up_spei:+.2f})"
    else:
        upstream_status = f"Bình thường / Ẩm (SPEI-3m thượng nguồn {up_spei:+.2f})"

    parts: list[str] = []
    if up_precip is not None:
        parts.append(f"Lượng mưa thượng nguồn Mê Kông đạt {up_precip:.1f} mm ({up_trend_text}).")
    if enso_oni is not None:
        if enso_oni >= 0.5:
            parts.append(
                f"Chỉ số ENSO đang ở pha {enso_phase}; nếu kết hợp thiếu mưa thượng nguồn kéo dài, "
                "nguồn nước về hạ lưu có thể suy giảm và làm gia tăng rủi ro thiếu nước, xâm nhập mặn tại vùng ven biển."
            )
        elif enso_oni <= -0.5:
            parts.append(
                f"Chỉ số ENSO đang ở pha {enso_phase}, thường thuận lợi hơn cho nguồn ẩm và dòng chảy, "
                "tuy nhiên vẫn cần theo dõi diễn biến cục bộ từng tháng."
            )
        else:
            parts.append(
                f"Chỉ số ENSO ở pha {enso_phase}; diễn biến khô hạn chủ yếu chịu chi phối bởi phân bố mưa theo mùa và dòng chảy thượng nguồn."
            )

    # Dòng diễn giải nôm na ý nghĩa thực tế với bà con ĐBSCL
    if up_spei is not None and up_spei <= -0.5:
        up_plain = "Nguồn nước từ thượng nguồn Mê Kông đang suy giảm"
    else:
        up_plain = "Nước từ thượng nguồn Mê Kông đổ về ổn định"

    if enso_oni is not None and enso_oni >= 1.0:
        enso_plain = "pha El Niño đang mạnh, bà con cần theo dõi sớm nguy cơ nắng nóng và hạn mặn mùa khô tới."
    elif enso_oni is not None and enso_oni >= 0.5:
        enso_plain = "pha El Niño nhẹ đang hoạt động, cần theo dõi sát lượng mưa các tháng tới."
    elif enso_oni is not None and enso_oni <= -0.5:
        enso_plain = "pha La Niña hỗ trợ nguồn mưa thuận lợi hơn nhưng vẫn cần đề phòng triều cường."
    else:
        enso_plain = "ENSO ở mức trung tính, thời tiết ĐBSCL chủ yếu theo đúng quy luật mùa vụ hằng năm."

    practical_takeaway = f"{up_plain}; {enso_plain}"

    return {
        "has_signal": True,
        "enso_phase": enso_phase,
        "upstream_status": upstream_status,
        "narrative": " ".join(parts) if parts else "Chưa có dữ liệu cập nhật.",
        "practical_takeaway": practical_takeaway,
    }


def get_all_13_provinces_grid_data(
    prov_monthly: pd.DataFrame,
    year: int,
    month: int,
    zone_filter: str = "Tất cả",
    alert_filter: str = "Tất cả",
    sort_by: str = "Rủi ro hạn cao nhất",
) -> list[dict[str, Any]]:
    """Tạo danh sách chuẩn đủ 13 tỉnh ĐBSCL cho lưới 4×4 (hiển thị 'Chưa có dữ liệu' nếu thiếu)."""
    month_map: dict[str, pd.Series] = {}
    if not prov_monthly.empty:
        m_df = prov_monthly[(prov_monthly["year"] == int(year)) & (prov_monthly["month"] == int(month))]
        for _, r in m_df.iterrows():
            month_map[str(r["province_display"])] = r

    items: list[dict[str, Any]] = []
    for prov in ALL_MEKONG_PROVINCES:
        is_coastal = prov in COASTAL_PROVINCES
        zone_label = "Ven biển" if is_coastal else "Nội địa"
        row = month_map.get(prov)
        if row is not None:
            temp_c = _safe_float(row.get("temp_mean_celsius"))
            precip_mm = _safe_float(row.get("precip_monthly_mm"))
            spei_3m = _safe_float(row.get("spei_3m"))
            swvl1 = _safe_float(row.get("soil_moisture_surface"))
            has_data = True
        else:
            temp_c = precip_mm = spei_3m = swvl1 = None
            has_data = False

        if zone_filter != "Tất cả" and zone_label != zone_filter:
            continue

        if alert_filter == "Có cảnh báo (D1–D4)":
            if spei_3m is None or spei_3m > -0.5:
                continue
        elif alert_filter == "Bình thường (D0)":
            if spei_3m is None or spei_3m <= -0.5:
                continue

        items.append(
            {
                "province": prov,
                "zone_label": zone_label,
                "is_coastal": is_coastal,
                "has_data": has_data,
                "temp_c": temp_c,
                "precip_mm": precip_mm,
                "spei_3m": spei_3m,
                "swvl1": swvl1,
            }
        )

    if sort_by == "Rủi ro hạn cao nhất":
        items.sort(key=lambda x: (x["spei_3m"] is None, x["spei_3m"] if x["spei_3m"] is not None else 999.0, x["province"]))
    elif sort_by == "Nhiệt độ cao nhất":
        items.sort(key=lambda x: (x["temp_c"] is None, -(x["temp_c"] if x["temp_c"] is not None else -999.0), x["province"]))
    else:
        items.sort(key=lambda x: x["province"])

    return items
