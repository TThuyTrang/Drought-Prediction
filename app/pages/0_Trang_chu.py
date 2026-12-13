"""Trang chủ DroughtLens ĐBSCL — Cổng Tra cứu Thời tiết, Thủy văn & Cảnh báo Hạn hán 13 tỉnh ĐBSCL."""

from __future__ import annotations

import html
import importlib
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.config import DEMO_MODE
from app.components.theme import PALETTE, classify_wmo_level
from app.components import ui_cards as _ui_cards_mod

if not hasattr(_ui_cards_mod, "build_zalo_alert_plain_text") or not hasattr(_ui_cards_mod, "render_zalo_oa_preview_card"):
    _ui_cards_mod = importlib.reload(_ui_cards_mod)

build_zalo_alert_plain_text = _ui_cards_mod.build_zalo_alert_plain_text
get_wmo_status_icon = _ui_cards_mod.get_wmo_status_icon
render_data_source_badge = _ui_cards_mod.render_data_source_badge
render_news_card = _ui_cards_mod.render_news_card
render_wmo_badge = _ui_cards_mod.render_wmo_badge
render_zalo_oa_preview_card = _ui_cards_mod.render_zalo_oa_preview_card
from drought_prediction.analytics import home_data as _home_mod
from drought_prediction.analytics import recommendations as _rec_mod
from drought_prediction.analytics import vietnam_calendar_news as _cal_news_mod
from drought_prediction.database import db_manager as _db_mod

if not hasattr(_rec_mod, "get_farmer_advisory") or "Trữ nước sinh hoạt" not in getattr(_rec_mod, "FARMING_TYPES", []):
    _rec_mod = importlib.reload(_rec_mod)
if not hasattr(_home_mod, "get_all_13_provinces_grid_data") or not hasattr(_home_mod, "load_latest_ai_forecast_summary"):
    _home_mod = importlib.reload(_home_mod)
if not hasattr(_cal_news_mod, "get_vietnam_calendar_info") or not hasattr(_cal_news_mod, "EXCLUDED_NEWS_KEYWORDS"):
    _cal_news_mod = importlib.reload(_cal_news_mod)
if not hasattr(_db_mod, "register_farmer_subscription"):
    _db_mod = importlib.reload(_db_mod)

ALL_MEKONG_PROVINCES = _rec_mod.ALL_MEKONG_PROVINCES
FARMING_TYPES = _rec_mod.FARMING_TYPES
get_farmer_advisory = _rec_mod.get_farmer_advisory

BULLETIN_PERIODS = _home_mod.BULLETIN_PERIODS
get_dynamic_bulletin_periods = _home_mod.get_dynamic_bulletin_periods
build_upstream_enso_narrative = _home_mod.build_upstream_enso_narrative
describe_soil_moisture_status = _home_mod.describe_soil_moisture_status
get_all_13_provinces_forecast_grid_data = _home_mod.get_all_13_provinces_forecast_grid_data
get_all_13_provinces_grid_data = _home_mod.get_all_13_provinces_grid_data
get_province_ai_forecast = _home_mod.get_province_ai_forecast
get_province_recent_trend = _home_mod.get_province_recent_trend
get_province_snapshot = _home_mod.get_province_snapshot
load_latest_ai_forecast_summary = _home_mod.load_latest_ai_forecast_summary
load_province_monthly_summary = _home_mod.load_province_monthly_summary

get_vietnam_calendar_info = _cal_news_mod.get_vietnam_calendar_info
fetch_mekong_weather_news = _cal_news_mod.fetch_mekong_weather_news

DatabaseManager = _db_mod.DatabaseManager
ROLE_BADGE_STYLES = _db_mod.ROLE_BADGE_STYLES
ROLE_LABELS = _db_mod.ROLE_LABELS
has_permission = _db_mod.has_permission

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
FORECAST_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "drought_forecasting" / "latest_automated_forecast.parquet"
DB_PATH = PROJECT_ROOT / "data" / "drought_app.db"

CONTACT_CHANNELS: list[str] = ["Zalo", "Điện thoại/SMS", "Email", "Khác"]
WINDY_OVERLAYS: dict[str, str] = {
    "Lượng mưa (rain)": "rain",
    "Gió (wind)": "wind",
    "Nhiệt độ (temp)": "temp",
}


@st.cache_data(show_spinner="Đang tải dữ liệu khí tượng – thủy văn 13 tỉnh ĐBSCL...")
def _get_cached_province_monthly(parquet_path: str) -> pd.DataFrame:
    return load_province_monthly_summary(parquet_path)


@st.cache_data(ttl=120, show_spinner=False)
def _get_cached_ai_forecast(forecast_path: str) -> dict[str, Any]:
    return load_latest_ai_forecast_summary(forecast_path)


@st.cache_data(ttl=3600, show_spinner=False)
def _get_cached_mekong_news() -> tuple[list[dict[str, str]], bool]:
    return fetch_mekong_weather_news(max_items=6, timeout=3.5)


def _render_html(raw_html: str) -> None:
    """Loại bỏ thụt lề đầu dòng và dòng trống để CommonMark không hiểu nhầm HTML thành code block."""
    cleaned = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _render_spei_gauge_html(spei_val: float | None, compact: bool = False) -> str:
    """Vẽ thanh chia mức độ SPEI-3m trực quan (-2.5 Khô hạn nặng -> 0 Bình thường -> +2.0 Ẩm ướt)."""
    if spei_val is None:
        return ""
    clamped = max(-2.5, min(2.0, float(spei_val)))
    pct = ((clamped - (-2.5)) / (2.0 - (-2.5))) * 100.0
    bar_h = "7px" if compact else "9px"
    dot_s = "13px" if compact else "15px"
    lbl_fs = "10.5px" if compact else "11.5px"
    return (
        f'<div style="margin-top:0.35rem;">'
        f'<div style="position:relative; height:{bar_h}; border-radius:999px; '
        f'background:linear-gradient(90deg, #dc2626 0%, #f97316 24%, #facc15 44%, #34d399 62%, #0284c7 100%);">'
        f'<div style="position:absolute; left:{pct:.1f}%; top:50%; transform:translate(-50%,-50%); '
        f'width:{dot_s}; height:{dot_s}; border-radius:50%; background:#0f172a; '
        f'border:2.5px solid #ffffff; box-shadow:0 1px 4px rgba(15,23,42,0.35);"></div>'
        f'</div>'
        f'<div style="display:flex; justify-content:space-between; font-size:{lbl_fs}; color:#64748b; margin-top:0.2rem;">'
        f'<span>-2.5 Khô hạn nặng</span><span>0 Bình thường</span><span>+2.0 Ẩm ướt</span>'
        f'</div>'
        f'</div>'
    )


def _select_province(province_name: str) -> None:
    """Callback đồng bộ tỉnh đang chọn giữa lưới 13 tỉnh, Header, Hero Card và Khuyến nghị."""
    st.session_state["selected_province"] = province_name
    st.session_state["home_header_province"] = province_name
    st.session_state["farmer_profile"] = {
        "province": province_name,
        "farming_type": st.session_state.get("selected_farming_type", FARMING_TYPES[0]),
    }


def _on_header_province_change() -> None:
    chosen = st.session_state.get("home_header_province", ALL_MEKONG_PROVINCES[0])
    st.session_state["selected_province"] = chosen
    st.session_state["farmer_profile"] = {
        "province": chosen,
        "farming_type": st.session_state.get("selected_farming_type", FARMING_TYPES[0]),
    }


def _switch_demo_role_inline(db: DatabaseManager, target_username: str) -> None:
    if not DEMO_MODE:
        return
    actor = str(st.session_state.get("current_user", {}).get("username", "demo_session"))
    switched, msg = db.demo_switch_to_user(
        target_username=target_username,
        actor_username=actor,
        demo_mode=DEMO_MODE,
    )
    if switched:
        st.session_state["current_user"] = switched
        st.session_state["auth_notice"] = msg
        st.session_state["home_auth_panel"] = None


def _build_compact_trend_chart(trend_df: pd.DataFrame, view_mode: str, province: str) -> go.Figure:
    """Biểu đồ xu hướng 12 tháng gần nhất nhỏ gọn cho Hero Card."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if trend_df.empty:
        fig.update_layout(height=230, margin=dict(l=8, r=8, t=28, b=8))
        return fig

    x_labels = trend_df["valid_time"].dt.strftime("%m/%y")
    if view_mode == "SPEI-3m & Lượng mưa":
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=trend_df["precip_monthly_mm"],
                name="Mưa (mm)",
                marker_color="rgba(2, 132, 199, 0.28)",
                hovertemplate="Tháng %{x}<br>Mưa: %{y:.1f} mm<extra></extra>",
            ),
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=trend_df["spei_3m"],
                name="SPEI-3m",
                mode="lines+markers",
                line=dict(color="#0369a1", width=2.4),
                marker=dict(size=6, color="#0369a1"),
                hovertemplate="Tháng %{x}<br>SPEI-3m: %{y:+.2f}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_hline(y=-1.0, line_dash="dot", line_color="#d97706", line_width=1.2, secondary_y=False)
        fig.update_yaxes(title_text="SPEI-3m", secondary_y=False, showgrid=True, gridcolor="#f1f5f9", zeroline=True, zerolinecolor="#cbd5e1")
        fig.update_yaxes(title_text="Mưa (mm)", secondary_y=True, showgrid=False)
    else:
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=trend_df["temp_mean_celsius"],
                name="Nhiệt độ (°C)",
                mode="lines+markers",
                line=dict(color="#ea580c", width=2.3),
                marker=dict(size=6, color="#ea580c"),
                hovertemplate="Tháng %{x}<br>Nhiệt độ: %{y:.1f} °C<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=trend_df["soil_moisture_surface"],
                name="Độ ẩm đất (SWVL1)",
                mode="lines+markers",
                line=dict(color="#0d9488", width=2.3, dash="dot"),
                marker=dict(size=5, color="#0d9488"),
                hovertemplate="Tháng %{x}<br>SWVL1: %{y:.3f} m³/m³<extra></extra>",
            ),
            secondary_y=True,
        )
        fig.update_yaxes(title_text="Nhiệt độ (°C)", secondary_y=False, showgrid=True, gridcolor="#f1f5f9")
        fig.update_yaxes(title_text="SWVL1 (m³/m³)", secondary_y=True, showgrid=False)

    fig.update_layout(
        title=dict(
            text=f"Diễn biến {len(trend_df)} tháng gần nhất — {province}",
            font=dict(size=13.5, color=PALETTE["text_primary"]),
            x=0.0,
        ),
        height=235,
        margin=dict(l=6, r=6, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=11)),
    )
    return fig


# ==============================================================================
# 0. KHỞI TẠO STATE & NẠP DỮ LIỆU THỰC TẾ
# ==============================================================================
db: DatabaseManager = st.session_state.get("db_manager") or DatabaseManager(db_path=DB_PATH)
user: dict[str, Any] = st.session_state.get("current_user") or {
    "username": "nongdan_dbscl",
    "full_name": "Nguyễn Văn Minh",
    "role": "guest",
    "role_label": ROLE_LABELS["guest"],
}
role = str(user.get("role", "guest"))
role_label = ROLE_LABELS.get(role, role)
role_style = ROLE_BADGE_STYLES.get(role, ROLE_BADGE_STYLES["guest"])
is_pro = has_permission(role, "run_scenario")
is_admin = has_permission(role, "view_system_admin")

if "selected_province" not in st.session_state or st.session_state["selected_province"] not in ALL_MEKONG_PROVINCES:
    st.session_state["selected_province"] = "Bến Tre"
if "home_header_province" not in st.session_state or st.session_state["home_header_province"] not in ALL_MEKONG_PROVINCES:
    st.session_state["home_header_province"] = st.session_state["selected_province"]
if "selected_farming_type" not in st.session_state or st.session_state["selected_farming_type"] not in FARMING_TYPES:
    st.session_state["selected_farming_type"] = FARMING_TYPES[0]

prov_monthly = _get_cached_province_monthly(str(GOLD_PARQUET_PATH))
ai_forecast_summary = _get_cached_ai_forecast(str(FORECAST_PARQUET_PATH))
fc_month_short = ai_forecast_summary.get("forecast_month_label", "T12/2026")
fc_month_full = ai_forecast_summary.get("forecast_month_full", "Tháng 12/2026")
obs_month_short = ai_forecast_summary.get("base_month_label", "T11/2026")
obs_month_full = ai_forecast_summary.get("base_month_full", "Tháng 11/2026")


# ==============================================================================
# 1. THANH CHỌN MỐC DỮ LIỆU & KHỐI GIỚI THIỆU 3 BƯỚC HOẠT ĐỘNG AI
# ==============================================================================
p_bar_l, p_bar_r = st.columns([2.2, 1.8], vertical_alignment="center")
with p_bar_l:
    st.markdown(
        f"<div style='font-size:15px; color:#334155;'>"
        f"Đang xem bản tin <b>Dự báo AI ({html.escape(fc_month_short)}) &amp; Quan trắc ({html.escape(obs_month_short)})</b> "
        f"tại <b>{html.escape(st.session_state['selected_province'])}</b>."
        f"</div>",
        unsafe_allow_html=True,
    )
with p_bar_r:
    dynamic_periods = get_dynamic_bulletin_periods(prov_monthly)
    period_labels = [p["label"] for p in dynamic_periods]
    if st.session_state.get("home_period_select") not in period_labels:
        st.session_state["home_period_select"] = period_labels[0]
    sel_period_label = st.selectbox(
        "Mốc dữ liệu quan trắc hiển thị",
        options=period_labels,
        index=0,
        key="home_period_select",
        label_visibility="collapsed",
    )

# Thanh tóm tắt 3 bước hoạt động + Expander giải thích nhanh
_render_html(
    f"""
    <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:0.7rem; margin:0.45rem 0 0.55rem 0;">
        <div style="background:linear-gradient(135deg,#f0fdf4 0%,#ffffff 100%); border:1px solid rgba(15,118,110,0.16);
                    border-radius:12px; padding:0.72rem 0.9rem; box-shadow:0 2px 10px rgba(15,23,42,0.04);">
            <div style="font-size:12px; font-weight:800; color:#0f766e; text-transform:uppercase; letter-spacing:0.03em;">
                Bước 1 · Chốt vệ tinh tròn tháng
            </div>
            <div style="font-size:13.5px; color:#334155; margin-top:0.22rem; line-height:1.45;">
                Tổng hợp mưa, nhiệt độ, độ ẩm đất ĐBSCL &amp; thượng nguồn Mê Kông (chốt <b>{html.escape(obs_month_full)}</b>, cập nhật ngày 5–7 hằng tháng).
            </div>
        </div>
        <div style="background:linear-gradient(135deg,#ecfeff 0%,#ffffff 100%); border:1px solid rgba(3,105,161,0.18);
                    border-radius:12px; padding:0.72rem 0.9rem; box-shadow:0 2px 10px rgba(15,23,42,0.04);">
            <div style="font-size:12px; font-weight:800; color:#0369a1; text-transform:uppercase; letter-spacing:0.03em;">
                Bước 2 · AI dự báo hạn tháng tới
            </div>
            <div style="font-size:13.5px; color:#334155; margin-top:0.22rem; line-height:1.45;">
                Mô hình <i>Basin-Aware v2</i> phân tích độ trễ dòng chảy thượng nguồn &amp; ENSO để dự báo nguy cơ hạn cho <b>{html.escape(fc_month_full)}</b>.
            </div>
        </div>
        <div style="background:linear-gradient(135deg,#f0fdfa 0%,#ffffff 100%); border:1px solid rgba(13,148,136,0.16);
                    border-radius:12px; padding:0.72rem 0.9rem; box-shadow:0 2px 10px rgba(15,23,42,0.04);">
            <div style="font-size:12px; font-weight:800; color:#0d9488; text-transform:uppercase; letter-spacing:0.03em;">
                Bước 3 · Khuyến nghị canh tác sớm
            </div>
            <div style="font-size:13.5px; color:#334155; margin-top:0.22rem; line-height:1.45;">
                Gợi ý lịch trữ nước ngọt, đo mặn và xuống giống phù hợp từng tỉnh &amp; mô hình (Lúa, Cây ăn trái, Tôm – lúa).
            </div>
        </div>
    </div>
    """
)
with st.expander(
    f"ℹ️ Hệ thống này hoạt động thế nào? (Vì sao đang {fc_month_full.lower()} nhưng quan trắc chốt {obs_month_full.lower()}?)",
    expanded=False,
):
    st.markdown(
        f"""
        - **Quan trắc chốt tháng ({obs_month_full})**: Dữ liệu vệ tinh châu Âu **ERA5-Land** và chỉ số **ENSO (NOAA)** tổng hợp đủ 30 ngày của tháng trước rồi công bố chính thức vào ngày **5–7 hằng tháng**. Vì vậy ở thời điểm hiện tại, kỳ quan trắc tròn tháng mới nhất là **{obs_month_full}**.
        - **Dự báo AI ({fc_month_full})**: Từ dữ liệu chốt **{obs_month_full}** kết hợp độ trễ dòng chảy 1–3 tháng từ thượng nguồn Mê Kông, bộ 3 mô hình AI (*XGBoost v2 + Random Forest v2 + LSTM v2*) tính toán trước chỉ số **SPEI-3m** cho **{fc_month_full}** trên toàn bộ 326 ô lưới ĐBSCL.
        - **Cách đọc nhanh**: Chỉ số `SPEI-3m ≥ 0` là đủ nước / ẩm; từ `-0.5` đến `-1.0` là hơi khô (D1); dưới `-1.0` là bắt đầu hạn hán (D2–D4) cần chủ động trữ nước ngọt.
        """
    )


# ==============================================================================
# 2. THẺ NỔI BẬT DỰ BÁO HẠN HÁN AI (ABOVE THE FOLD) & QUAN TRẮC ĐẦU VÀO
# ==============================================================================
selected_province = st.session_state["selected_province"]
period_meta = next(p for p in dynamic_periods if p["label"] == sel_period_label)
sel_year = int(period_meta["year"])
sel_month = int(period_meta["month"])
is_hist_event = bool(period_meta["is_historical_event"])

snapshot = get_province_snapshot(
    prov_monthly=prov_monthly,
    province=selected_province,
    year=sel_year,
    month=sel_month,
    data_type_label=str(period_meta["data_type_label"]),
    is_historical_event=is_hist_event,
)
trend_df = get_province_recent_trend(prov_monthly, selected_province, sel_year, sel_month, window_months=12)
climate_sig = build_upstream_enso_narrative(snapshot, trend_df)
ai_prov_fc = get_province_ai_forecast(ai_forecast_summary, selected_province)

# --- 2A. THẺ CHÍNH NỔI BẬT: DỰ BÁO HẠN HÁN AI THÁNG TỚI ---
if ai_forecast_summary.get("has_forecast") and ai_prov_fc.get("has_data"):
    fc_spei = ai_prov_fc["pred_spei_3m"]
    fc_wmo = classify_wmo_level(fc_spei)
    fc_dot_emoji = "🟢" if fc_wmo["code"] == "D0" else ("🟡" if fc_wmo["code"] == "D1" else ("🟠" if fc_wmo["code"] == "D2" else "🔴"))
    fc_pill_title = (
        f"{fc_dot_emoji} {fc_wmo['code']} — Dự báo An toàn / Đủ ẩm"
        if fc_wmo["code"] == "D0"
        else f"{fc_dot_emoji} {fc_wmo['code']} — Dự báo {fc_wmo['short']}"
    )
    fc_spei_str = f"{fc_spei:+.2f}"
    fc_range_str = (
        f"Biên độ 326 ô lưới tỉnh: {ai_prov_fc['pred_min']:+.2f} đến {ai_prov_fc['pred_max']:+.2f}"
        if ai_prov_fc.get("pred_min") is not None and ai_prov_fc.get("pred_max") is not None
        else ""
    )
    fc_gauge_html = _render_spei_gauge_html(fc_spei, compact=False)

    with st.container(border=True):
        fc_l, fc_r = st.columns([1.65, 1.0], gap="large", vertical_alignment="center")
        with fc_l:
            _render_html(
                f"""
                <div style="border-left:5px solid {fc_wmo['dot']}; padding-left:1rem;">
                    <div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.5rem; margin-bottom:0.35rem;">
                        <span style="font-size:12px; font-weight:800; text-transform:uppercase; letter-spacing:0.05em;
                                     color:#0f766e; background:#ecfdf5; border:1px solid #a7f3d0;
                                     padding:0.18rem 0.62rem; border-radius:999px;">
                            🤖 DỰ BÁO HẠN HÁN {html.escape(fc_month_full.upper())} · AI BASIN-AWARE V2
                        </span>
                        <span style="font-size:12.5px; color:#64748b;">
                            {html.escape(selected_province)} ({html.escape(ai_prov_fc['zone_label'])})
                        </span>
                    </div>
                    <div style="display:inline-flex; align-items:center; gap:0.45rem; padding:0.35rem 0.9rem;
                                border-radius:999px; background:{fc_wmo['bg']}; color:{fc_wmo['color']};
                                border:1.5px solid {fc_wmo['border']}; font-size:16px; font-weight:800; margin:0.2rem 0 0.5rem 0;">
                        {html.escape(fc_pill_title)}
                    </div>
                    <div style="font-size:16px; font-weight:600; color:#0f172a; line-height:1.55;">
                        {html.escape(ai_prov_fc['farmer_conclusion'])}
                    </div>
                </div>
                """
            )
        with fc_r:
            _render_html(
                f"""
                <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:0.85rem 1rem;">
                    <div style="display:flex; align-items:baseline; justify-content:space-between; gap:0.5rem;">
                        <span style="font-size:12.5px; font-weight:700; color:#475569; text-transform:uppercase;">
                            SPEI-3m dự báo ({html.escape(fc_month_short)})
                        </span>
                        <span style="font-size:26px; font-weight:800; color:{fc_wmo['color']}; font-family:'Plus Jakarta Sans',sans-serif;">
                            {html.escape(fc_spei_str)}
                        </span>
                    </div>
                    <div style="font-size:12px; color:#64748b; margin-top:0.1rem;">
                        Thang đo: <b>&lt; -1.0</b> bắt đầu hạn · <b>≥ 0</b> đủ nước
                    </div>
                    {fc_gauge_html}
                    <div style="font-size:11.5px; color:#64748b; margin-top:0.32rem;">
                        {html.escape(fc_range_str)}
                    </div>
                </div>
                """
            )
            if st.button(
                "Xem bản đồ chi tiết 326 ô lưới & mô phỏng kịch bản →",
                key="home_goto_gis_map_btn",
                type="secondary",
                icon=":material/map:",
                width="stretch",
            ):
                st.switch_page("pages/1_Giam_sat_Ban_do.py")

# --- 2B. THẺ DỮ LIỆU ĐẦU VÀO: QUAN TRẮC CHỐT THÁNG (ERA5-LAND) ---
hero_wmo = classify_wmo_level(snapshot["spei_3m"])
hero_icon = get_wmo_status_icon(snapshot["spei_3m"])
hero_wmo_badge = render_wmo_badge(snapshot["spei_3m"], show_value=True, inline=True)
source_badge = render_data_source_badge(
    f"Số liệu quan trắc đầu vào · {snapshot['period_text']}",
    is_historical=is_hist_event or not snapshot["has_data"],
    inline=True,
)

temp_str = f"{snapshot['temp_c']:.1f}°C" if snapshot["temp_c"] is not None else "Chưa có dữ liệu"
rain_str = f"{snapshot['precip_mm']:.1f} mm" if snapshot["precip_mm"] is not None else "Chưa có dữ liệu"
swvl_str = f"{snapshot['swvl1']:.3f} m³/m³" if snapshot["swvl1"] is not None else "Chưa có dữ liệu"
spei_str = f"{snapshot['spei_3m']:+.2f}" if snapshot["spei_3m"] is not None else "Chưa có dữ liệu"
soil_status = describe_soil_moisture_status(snapshot["swvl1"])
obs_spei_gauge = _render_spei_gauge_html(snapshot["spei_3m"], compact=True)

st.markdown("<div style='margin-top:0.55rem;'></div>", unsafe_allow_html=True)
with st.container(border=True):
    hero_l, hero_r = st.columns([1.05, 1.15], gap="large")

    # A. Khu vực bên trái: Số liệu quan trắc đầu vào (ERA5-Land)
    with hero_l:
        _render_html(
            f"""
            <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.45rem;">
                <div>
                    <div style="font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; color:#0f766e;">
                        Số liệu quan trắc đầu vào — {html.escape(snapshot['period_text'])}
                    </div>
                    <div style="font-size:23px; font-weight:800; color:#0f172a; line-height:1.22; margin-top:0.1rem;">
                        {html.escape(selected_province)}
                    </div>
                    <div style="font-size:13.5px; color:#64748b; margin-top:0.1rem;">
                        Vùng sinh thái: <b>{html.escape(snapshot['zone_label'])}</b> · Nguồn: Vệ tinh ERA5-Land
                    </div>
                </div>
                <div>{source_badge}</div>
            </div>

            <div class="dl-hero-temp-row">
                <div class="dl-hero-icon">{hero_icon}</div>
                <div>
                    <div class="dl-hero-temp">{html.escape(temp_str)}</div>
                    <div style="margin-top:0.35rem;">{hero_wmo_badge}</div>
                </div>
            </div>

            <div class="dl-weather-stat-grid">
                <div class="dl-weather-stat">
                    <div class="dl-weather-stat-label">Lượng mưa tháng</div>
                    <div class="dl-weather-stat-val">{html.escape(rain_str)}</div>
                    <div style="font-size:11.5px; color:#64748b; margin-top:0.22rem;">Tổng lượng mưa chốt tháng</div>
                </div>
                <div class="dl-weather-stat">
                    <div class="dl-weather-stat-label">Độ ẩm đất (SWVL1)</div>
                    <div class="dl-weather-stat-val">{html.escape(swvl_str)}</div>
                    <div style="margin-top:0.25rem;">
                        <span style="display:inline-block; padding:0.12rem 0.5rem; border-radius:999px;
                                     background:{soil_status['bg']}; color:{soil_status['color']};
                                     font-size:11.5px; font-weight:700;">
                            {html.escape(soil_status['label'])}
                        </span>
                    </div>
                    <div style="font-size:11px; color:#64748b; margin-top:0.18rem;">Độ ẩm đất tầng mặt (0–7cm)</div>
                </div>
                <div class="dl-weather-stat">
                    <div class="dl-weather-stat-label">Chỉ số SPEI-3m</div>
                    <div class="dl-weather-stat-val">{html.escape(spei_str)}</div>
                    {obs_spei_gauge}
                    <div style="font-size:11px; color:#64748b; margin-top:0.18rem;">Số âm càng sâu = hạn càng nặng</div>
                </div>
            </div>

            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-left:4px solid {hero_wmo['dot']};
                        border-radius:10px; padding:0.78rem 0.95rem; font-size:14.5px; line-height:1.58; color:#1e293b;">
                {html.escape(snapshot['plain_summary'])}
            </div>
            """
        )

    # B. Khu vực bên phải: Xu hướng gần đây & Tín hiệu Thượng nguồn Mê Kông / ENSO
    with hero_r:
        trend_mode = st.segmented_control(
            "Biểu đồ xu hướng gần đây",
            options=["SPEI-3m & Lượng mưa", "Nhiệt độ & Độ ẩm đất"],
            default="SPEI-3m & Lượng mưa",
            key="home_hero_trend_mode",
            label_visibility="collapsed",
        ) or "SPEI-3m & Lượng mưa"

        fig_trend = _build_compact_trend_chart(trend_df, trend_mode, selected_province)
        st.plotly_chart(
            fig_trend,
            width="stretch",
            config={"displayModeBar": False},
            alt=f"Biểu đồ xu hướng 12 tháng gần nhất tại {selected_province}",
        )

        practical_line = climate_sig.get("practical_takeaway", "")
        practical_html = (
            f"<div style='margin-top:0.42rem; padding:0.45rem 0.65rem; border-radius:8px; "
            f"background:#ecfdf5; border:1px solid #a7f3d0; font-size:13.5px; font-weight:600; color:#065f46;'>"
            f"💡 Ý nghĩa với ĐBSCL: {html.escape(practical_line)}</div>"
            if practical_line
            else ""
        )

        _render_html(
            f"""
            <div class="dl-climate-box">
                <div style="font-size:13px; font-weight:700; text-transform:uppercase; letter-spacing:0.03em; color:#0369a1; margin-bottom:0.32rem;">
                    Tín hiệu Thượng nguồn Mê Kông &amp; ENSO
                </div>
                <div style="font-size:13.5px; color:#334155; margin-bottom:0.35rem;">
                    <b>Thượng nguồn:</b> {html.escape(climate_sig['upstream_status'])} &nbsp;|&nbsp;
                    <b>ENSO:</b> {html.escape(climate_sig['enso_phase'])}
                </div>
                <div style="font-size:14px; line-height:1.55; color:#1e293b;">
                    {html.escape(climate_sig['narrative'])}
                </div>
                {practical_html}
            </div>
            """
        )


# ==============================================================================
# 2B. BẢN ĐỒ THỜI TIẾT TRỰC QUAN WINDY & LỊCH VẠN SỰ – CON NƯỚC ĐBSCL
# ==============================================================================
st.markdown("<div style='margin-top:0.85rem;'></div>", unsafe_allow_html=True)
windy_col, lunar_col = st.columns([1.62, 1.0], gap="large")

with windy_col:
    with st.container(border=True):
        w_head_l, w_head_r = st.columns([1.25, 1.35], vertical_alignment="center")
        with w_head_l:
            st.markdown("**Bản đồ Thời tiết Trực quan (Windy · ĐBSCL)**")
        with w_head_r:
            selected_windy_label = st.segmented_control(
                "Lớp thời tiết Windy",
                options=list(WINDY_OVERLAYS.keys()),
                default="Lượng mưa (rain)",
                key="home_windy_overlay",
                label_visibility="collapsed",
            ) or "Lượng mưa (rain)"

        overlay_code = WINDY_OVERLAYS[selected_windy_label]
        windy_url = (
            "https://embed.windy.com/embed2.html"
            f"?lat=9.95&lon=105.75&detailLat=9.95&detailLon=105.75"
            f"&width=650&height=430&zoom=7&level=surface&overlay={overlay_code}"
            "&product=ecmwf&menu=&message=true&marker=true&calendar=now&pressure="
            "&type=map&location=coordinates&detail="
            "&metricWind=km%2Fh&metricTemp=%C2%B0C&metricRain=mm&radarRange=-1"
        )
        if hasattr(st, "iframe"):
            st.iframe(
                windy_url,
                height=430,
                alt="Bản đồ thời tiết trực quan Windy khu vực Đồng bằng sông Cửu Long",
            )
        else:
            st.components.v1.iframe(windy_url, height=430)

        st.caption(
            "Lưu ý: Bản đồ Windy nhúng trực tiếp từ `embed.windy.com` (yêu cầu kết nối Internet). "
            "Nếu môi trường đang ngoại tuyến hoặc bị tường lửa chặn, bạn có thể theo dõi bản đồ GIS 13 tỉnh nội bộ tại **Trang 1 — Giám sát & Bản đồ Hạn**."
        )

with lunar_col:
    cal = get_vietnam_calendar_info()
    with st.container(border=True):
        st.markdown("**Lịch Vạn Sự & Con nước Mùa vụ ĐBSCL**")
        _render_html(
            f"""
            <div class="dl-lunar-header">
                <div>
                    <div style="font-size:13px; color:#64748b; font-weight:600;">{html.escape(cal['solar_weekday'])}</div>
                    <div class="dl-lunar-day-big">{html.escape(cal['solar_date_str'])}</div>
                </div>
                <div style="text-align:right;">
                    <span style="display:inline-block; padding:0.2rem 0.62rem; border-radius:999px;
                                 background:#e0f2fe; color:#0369a1; border:1px solid #bae6fd;
                                 font-size:12.5px; font-weight:700;">
                        Tiết khí: {html.escape(cal['solar_term'])}
                    </span>
                </div>
            </div>

            <div class="dl-lunar-row">
                <span style="color:#64748b;">Âm lịch Việt Nam</span>
                <b style="color:#0f172a;">{html.escape(cal['lunar_date_str'])}</b>
            </div>
            <div class="dl-lunar-row">
                <span style="color:#64748b;">Năm Can Chi</span>
                <b style="color:#0f172a;">Năm {html.escape(cal['year_can_chi'])}</b>
            </div>
            <div class="dl-lunar-row">
                <span style="color:#64748b;">Ngày Can Chi</span>
                <b style="color:#0f172a;">Ngày {html.escape(cal['day_can_chi'])}</b>
            </div>

            <div class="dl-tide-box" style="background:{cal['tide_bg']}; border:1px solid {cal['tide_color']}44; border-left:4px solid {cal['tide_color']};">
                <div style="display:flex; align-items:center; justify-content:space-between; gap:0.4rem; margin-bottom:0.35rem;">
                    <b style="color:{cal['tide_color']}; font-size:14px;">🌊 {html.escape(cal['tide_phase'])}</b>
                    <span style="font-size:12px; font-weight:700; color:{cal['tide_color']};">{html.escape(cal['tide_level'])}</span>
                </div>
                <div style="color:#1e293b;">{html.escape(cal['tide_advice'])}</div>
            </div>
            """
        )
        st.caption(
            "Kinh nghiệm thủy văn ĐBSCL: Triều cường thường dâng cao vào mùng 1–4 và 14–18 Âm lịch (dễ đẩy mặn vào sâu nội đồng); "
            "con nước kém (mùng 7–11 và 22–26 Âm lịch) thuận lợi hơn để đo mặn và lấy nước ngọt."
        )


# ==============================================================================
# 3. CẢNH BÁO RỦI RO & KHUYẾN NGHỊ HÀNH ĐỘNG (2 CỘT)
# ==============================================================================
st.markdown("<div style='margin-top:0.85rem;'></div>", unsafe_allow_html=True)
rec_col, sub_col = st.columns([1.22, 0.98], gap="large")

# 3.1. Cột trái: Khuyến nghị dành cho người dân (NÊN LÀM NGAY / LƯU Ý CẦN TRÁNH)
with rec_col:
    with st.container(border=True):
        st.subheader("Khuyến nghị dành cho người dân")
        st.caption(
            f"Tư vấn theo mức cảnh báo hiện tại tại **{selected_province}** ({snapshot['zone_label']}). "
            "Chọn loại hình sản xuất để xem hướng dẫn phù hợp."
        )
        chosen_ftype = st.segmented_control(
            "Loại hình sản xuất",
            options=FARMING_TYPES,
            default=st.session_state["selected_farming_type"],
            key="home_rec_farming_type",
        ) or FARMING_TYPES[0]
        st.session_state["selected_farming_type"] = chosen_ftype
        st.session_state["farmer_profile"] = {
            "province": selected_province,
            "farming_type": chosen_ftype,
        }

        advisory = get_farmer_advisory(snapshot["spei_3m"], selected_province, chosen_ftype)

        if not advisory["has_sufficient_data"]:
            st.warning(
                "Chưa đủ dữ liệu quan trắc/tái phân tích cho tỉnh và kỳ này để tạo khuyến nghị cá nhân hóa.",
                icon=":material/info:",
            )
        else:
            do_html = "".join(f"<li>{html.escape(a)}</li>" for a in advisory["immediate_actions"])
            avoid_html = "".join(f"<li>{html.escape(a)}</li>" for a in advisory["avoid_actions"])

            _render_html(
                f"""
                <div class="dl-do-card">
                    <div style="font-size:13.5px; font-weight:700; color:#166534; text-transform:uppercase; letter-spacing:0.03em; margin-bottom:0.35rem;">
                        ✓ NÊN LÀM NGAY ({html.escape(chosen_ftype)})
                    </div>
                    <ul class="dl-action-list">{do_html}</ul>
                </div>

                <div class="dl-avoid-card">
                    <div style="font-size:13.5px; font-weight:700; color:#92400e; text-transform:uppercase; letter-spacing:0.03em; margin-bottom:0.35rem;">
                        ⚠ LƯU Ý CẦN TRÁNH
                    </div>
                    <ul class="dl-action-list">{avoid_html}</ul>
                </div>
                """
            )
            st.caption(advisory["disclaimer"])

# 3.2. Cột phải: Nhận cảnh báo hạn hán theo địa phương
with sub_col:
    with st.container(border=True):
        st.subheader("Nhận cảnh báo hạn hán theo địa phương")
        st.caption(
            "Đăng ký kênh nhận bản tin mong muốn theo tỉnh và loại hình sản xuất. "
            "Hồ sơ được lưu vào cơ sở dữ liệu hệ thống (chưa tích hợp gửi SMS/Email tự động)."
        )
        with st.form("home_alert_subscription_form", clear_on_submit=True):
            sub_name = st.text_input(
                "Tên hoặc biệt danh *",
                placeholder="VD: Chú Tư Ba Tri / HTX Tân Thạnh",
            )
            sub_prov = st.selectbox(
                "Tỉnh / Thành phố *",
                options=ALL_MEKONG_PROVINCES,
                index=ALL_MEKONG_PROVINCES.index(selected_province),
            )
            sub_ftype = st.selectbox(
                "Loại hình sản xuất *",
                options=FARMING_TYPES,
                index=FARMING_TYPES.index(st.session_state["selected_farming_type"]),
            )
            sub_channel = st.selectbox(
                "Kênh nhận thông tin mong muốn *",
                options=CONTACT_CHANNELS,
            )
            sub_notes = st.text_input(
                "Thông tin liên hệ / Ghi chú bổ sung (không bắt buộc)",
                placeholder="VD: SĐT/Zalo 09xx... · Cần theo dõi mặn đầu mùa khô",
            )
            sub_btn = st.form_submit_button(
                "Đăng ký nhận cảnh báo",
                type="primary",
                icon=":material/notifications_active:",
                width="stretch",
            )

        if sub_btn:
            ok_sub, msg_sub, _ = db.register_farmer_subscription(
                farmer_name=sub_name,
                province=sub_prov,
                farming_type=sub_ftype,
                contact_channel=sub_channel,
                notes=sub_notes,
                username=str(user.get("username", "")),
            )
            if ok_sub:
                st.session_state["home_zalo_preview_data"] = {
                    "farmer_name": sub_name.strip() or "Hộ nông dân ĐBSCL",
                    "province": sub_prov,
                    "farming_type": sub_ftype,
                    "channel": sub_channel,
                }
                st.session_state["home_show_zalo_preview"] = True
                st.toast("Đã mô phỏng gửi bản tin cảnh báo tới Zalo/SMS của hộ nông dân!", icon="📲")
                st.success(msg_sub, icon=":material/check_circle:")
            else:
                st.error(msg_sub, icon=":material/error:")

        if st.button(
            "Gửi thử bản tin cảnh báo mẫu (Zalo OA / SMS)",
            key="home_send_sample_zalo_btn",
            icon=":material/send:",
            width="stretch",
        ):
            existing_preview = st.session_state.get("home_zalo_preview_data") or {}
            st.session_state["home_zalo_preview_data"] = {
                "farmer_name": existing_preview.get("farmer_name")
                or str(user.get("full_name", "Hộ nông dân ĐBSCL")),
                "province": selected_province,
                "farming_type": st.session_state["selected_farming_type"],
                "channel": existing_preview.get("channel") or "Zalo",
            }
            st.session_state["home_show_zalo_preview"] = True
            st.toast("Đã mô phỏng gửi bản tin cảnh báo tới Zalo/SMS của hộ nông dân!", icon="📲")

# Khung Xem trước Tin nhắn Mô phỏng Zalo OA / SMS (kèm công tắc kịch bản Hạn mặn 03/2020)
if st.session_state.get("home_show_zalo_preview", False):
    zalo_ctx = st.session_state.get("home_zalo_preview_data") or {
        "farmer_name": str(user.get("full_name", "Hộ nông dân ĐBSCL")),
        "province": selected_province,
        "farming_type": st.session_state["selected_farming_type"],
        "channel": "Zalo",
    }
    z_prov = str(zalo_ctx.get("province") or selected_province)
    z_ftype = str(zalo_ctx.get("farming_type") or st.session_state["selected_farming_type"])
    z_name = str(zalo_ctx.get("farmer_name") or "Hộ nông dân ĐBSCL")
    z_channel = str(zalo_ctx.get("channel") or "Zalo")

    with st.container(border=True):
        zt_l, zt_r = st.columns([2.2, 1.8], vertical_alignment="center")
        with zt_l:
            st.markdown("**Xem trước Bản tin Cảnh báo gửi Nông dân (Mô phỏng Zalo OA / SMS)**")
        with zt_r:
            emergency_mode = st.toggle(
                "Xem thử tin nhắn ở kịch bản Hạn mặn khẩn cấp (03/2020)",
                value=False,
                key="home_zalo_emergency_toggle",
            )

        if emergency_mode:
            z_snap = get_province_snapshot(
                prov_monthly=prov_monthly,
                province=z_prov,
                year=2020,
                month=3,
                data_type_label="Dữ liệu lịch sử",
                is_historical_event=True,
            )
        else:
            z_snap = get_province_snapshot(
                prov_monthly=prov_monthly,
                province=z_prov,
                year=sel_year,
                month=sel_month,
                data_type_label=str(period_meta["data_type_label"]),
                is_historical_event=is_hist_event,
            )

        z_adv = get_farmer_advisory(z_snap["spei_3m"], z_prov, z_ftype)
        sent_now = datetime.now().strftime("%H:%M · %d/%m/%Y")

        render_zalo_oa_preview_card(
            farmer_name=z_name,
            province=z_prov,
            zone_label=str(z_snap["zone_label"]),
            farming_type=z_ftype,
            period_text=str(z_snap["period_text"]),
            spei_3m=z_snap["spei_3m"],
            temp_c=z_snap["temp_c"],
            precip_mm=z_snap["precip_mm"],
            tide_phase=str(cal["tide_phase"]),
            tide_advice=str(cal["tide_advice"]),
            actions=list(z_adv["immediate_actions"]),
            channel=z_channel,
            sent_time_str=sent_now,
            is_emergency_scenario=emergency_mode,
        )

        plain_txt = build_zalo_alert_plain_text(
            farmer_name=z_name,
            province=z_prov,
            zone_label=str(z_snap["zone_label"]),
            farming_type=z_ftype,
            period_text=str(z_snap["period_text"]),
            spei_3m=z_snap["spei_3m"],
            temp_c=z_snap["temp_c"],
            precip_mm=z_snap["precip_mm"],
            tide_phase=str(cal["tide_phase"]),
            tide_advice=str(cal["tide_advice"]),
            actions=list(z_adv["immediate_actions"]),
            channel=z_channel,
            sent_time_str=sent_now,
            is_emergency_scenario=emergency_mode,
        )

        za1, za2 = st.columns([1.4, 2.6], vertical_alignment="center")
        with za1:
            fname_slug = "khan_cap_2020_03" if emergency_mode else f"{sel_year}_{sel_month:02d}"
            st.download_button(
                label="Tải mẫu bản tin (.txt)",
                data=plain_txt.encode("utf-8-sig"),
                file_name=f"droughtlens_zalo_alert_{fname_slug}.txt",
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
                key="home_download_zalo_txt",
            )
        with za2:
            with st.expander("Xem / Sao chép nội dung tin nhắn dạng văn bản thuần", expanded=False):
                st.code(plain_txt, language=None)


# ==============================================================================
# 4. LƯỚI TỔNG QUAN 13 TỈNH ĐBSCL (CHẾ ĐỘ DỰ BÁO AI / QUAN TRẮC · GRID 4×4)
# ==============================================================================
st.markdown("<div style='margin-top:0.95rem;'></div>", unsafe_allow_html=True)
grid_h_l, grid_h_r = st.columns([1.8, 1.4], vertical_alignment="center")
with grid_h_l:
    st.subheader("Tình hình hạn hán tại 13 tỉnh ĐBSCL")
with grid_h_r:
    mode_fc_label = f"Dự báo {fc_month_short} (AI)"
    mode_obs_label = f"Quan trắc T{sel_month:02d}/{sel_year}"
    grid_mode_options = (
        [mode_fc_label, mode_obs_label] if ai_forecast_summary.get("has_forecast") else [mode_obs_label]
    )
    grid_view_mode = st.segmented_control(
        "Chế độ hiển thị lưới 13 tỉnh",
        options=grid_mode_options,
        default=grid_mode_options[0],
        key="home_grid_view_mode",
        label_visibility="collapsed",
    ) or grid_mode_options[0]

is_grid_forecast_mode = grid_view_mode == mode_fc_label and ai_forecast_summary.get("has_forecast")
grid_mode_tag = f"🤖 Dự báo AI · {fc_month_short}" if is_grid_forecast_mode else f"📡 Quan trắc · T{sel_month:02d}/{sel_year}"

gf1, gf2, gf3 = st.columns([1.2, 1.4, 1.4], vertical_alignment="bottom")
with gf1:
    grid_zone_filter = st.selectbox(
        "Lọc vùng sinh thái",
        options=["Tất cả", "Ven biển", "Nội địa"],
        key="home_grid_zone",
    )
with gf2:
    grid_alert_filter = st.selectbox(
        "Lọc mức cảnh báo",
        options=["Tất cả", "Có cảnh báo (D1–D4)", "Bình thường (D0)"],
        key="home_grid_alert",
    )
with gf3:
    grid_sort = st.selectbox(
        "Sắp xếp theo",
        options=["Rủi ro hạn cao nhất", "Tên tỉnh A–Z", "Nhiệt độ cao nhất"],
        key="home_grid_sort",
    )

if is_grid_forecast_mode:
    grid_items = get_all_13_provinces_forecast_grid_data(
        forecast_summary=ai_forecast_summary,
        zone_filter=grid_zone_filter,
        alert_filter=grid_alert_filter,
        sort_by=grid_sort,
    )
else:
    grid_items = get_all_13_provinces_grid_data(
        prov_monthly=prov_monthly,
        year=sel_year,
        month=sel_month,
        zone_filter=grid_zone_filter,
        alert_filter=grid_alert_filter,
        sort_by=grid_sort,
    )

if not grid_items:
    st.info("Không có tỉnh nào phù hợp với bộ lọc hiện tại.")
else:
    # Hiển thị dạng lưới 4 cột × 4 hàng (tối đa 13 thẻ)
    cols_per_row = 4
    for row_start in range(0, len(grid_items), cols_per_row):
        row_chunk = grid_items[row_start : row_start + cols_per_row]
        grid_cols = st.columns(cols_per_row, gap="medium")
        for idx, item in enumerate(row_chunk):
            prov_name = item["province"]
            is_selected = prov_name == selected_province
            wmo = classify_wmo_level(item["spei_3m"])
            icon = get_wmo_status_icon(item["spei_3m"])
            badge_html = render_wmo_badge(item["spei_3m"], show_value=False, inline=True)

            t_txt = f"{item['temp_c']:.1f}°C" if item["temp_c"] is not None else "N/A"
            r_txt = f"{item['precip_mm']:.0f} mm" if item["precip_mm"] is not None else "N/A"
            s_txt = f"{item['spei_3m']:+.2f}" if item["spei_3m"] is not None else "Chưa có DL"
            tile_cls = "dl-prov-tile dl-prov-tile-active" if is_selected else "dl-prov-tile"
            tag_bg = "#ecfdf5" if is_grid_forecast_mode else "#f1f5f9"
            tag_fg = "#0f766e" if is_grid_forecast_mode else "#475569"

            with grid_cols[idx]:
                _render_html(
                    f"""
                    <div class="{tile_cls}" style="border-top: 3px solid {wmo['dot']};">
                        <div class="dl-prov-tile-head">
                            <span class="dl-prov-tile-name">{html.escape(prov_name)}</span>
                            <span style="font-size:20px;">{icon}</span>
                        </div>
                        <div style="display:flex; align-items:center; justify-content:space-between; gap:0.25rem; margin-bottom:0.32rem;">
                            <span style="font-size:12px; color:#64748b;">{html.escape(item['zone_label'])}</span>
                            <span style="font-size:10.5px; font-weight:700; padding:0.1rem 0.42rem; border-radius:999px;
                                         background:{tag_bg}; color:{tag_fg};">{html.escape(grid_mode_tag)}</span>
                        </div>
                        <div class="dl-prov-tile-metrics">
                            <span>🌡️ <b>{html.escape(t_txt)}</b></span>
                            <span>🌧️ <b>{html.escape(r_txt)}</b></span>
                        </div>
                        <div style="display:flex; align-items:center; justify-content:space-between; gap:0.35rem; margin-top:0.25rem;">
                            {badge_html}
                            <span style="font-size:12.5px; font-weight:700; color:#334155;">SPEI {html.escape(s_txt)}</span>
                        </div>
                    </div>
                    """
                )
                st.button(
                    "Đang xem" if is_selected else f"Xem {prov_name}",
                    key=f"home_prov_card_{prov_name}",
                    type="primary" if is_selected else "secondary",
                    width="stretch",
                    on_click=_select_province,
                    args=(prov_name,),
                )


# ==============================================================================
# 5. CHUYÊN MỤC TIN TỨC THỜI TIẾT, HẠN MẶN & NÔNG NGHIỆP ĐBSCL (LƯỚI 3 CỘT)
# ==============================================================================
st.markdown("<div style='margin-top:1.1rem;'></div>", unsafe_allow_html=True)
news_items, is_live_rss = _get_cached_mekong_news()

n_head_l, n_head_r = st.columns([2.6, 1.4], vertical_alignment="center")
with n_head_l:
    st.subheader("Tin tức Thời tiết, Hạn mặn & Nông nghiệp ĐBSCL")
with n_head_r:
    rss_badge_text = (
        "Nguồn RSS trực tuyến (VnExpress · cache 1 giờ)"
        if is_live_rss
        else "Bản tin tham khảo chuyên ngành ĐBSCL (ngoại tuyến)"
    )
    st.markdown(
        f"<div style='text-align:right;'>{render_data_source_badge(rss_badge_text, is_historical=not is_live_rss, inline=True)}</div>",
        unsafe_allow_html=True,
    )

for row_i in range(0, len(news_items), 3):
    chunk = news_items[row_i : row_i + 3]
    n_cols = st.columns(3, gap="medium")
    for col_i, art in enumerate(chunk):
        with n_cols[col_i]:
            render_news_card(
                title=art["title"],
                source=art["source"],
                published=art["published"],
                summary=art["summary"],
                link=art["link"],
                image_url=art.get("image_url", ""),
                fallback_image_url=art.get("fallback_image_url", ""),
            )
