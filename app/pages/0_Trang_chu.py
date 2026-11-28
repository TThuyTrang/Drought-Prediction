"""Trang chủ DroughtLens ĐBSCL — Cổng Tra cứu Thời tiết, Thủy văn & Cảnh báo Hạn hán 13 tỉnh ĐBSCL."""

from __future__ import annotations

import html
import importlib
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.components.theme import PALETTE, classify_wmo_level
from app.components.ui_cards import (
    get_wmo_status_icon,
    render_data_source_badge,
    render_wmo_badge,
)
from drought_prediction.analytics import home_data as _home_mod
from drought_prediction.analytics import recommendations as _rec_mod
from drought_prediction.analytics import vietnam_calendar_news as _cal_news_mod
from drought_prediction.database import db_manager as _db_mod

if not hasattr(_rec_mod, "get_farmer_advisory") or "Trữ nước sinh hoạt" not in getattr(_rec_mod, "FARMING_TYPES", []):
    _rec_mod = importlib.reload(_rec_mod)
if not hasattr(_home_mod, "get_all_13_provinces_grid_data"):
    _home_mod = importlib.reload(_home_mod)
if not hasattr(_cal_news_mod, "get_vietnam_calendar_info") or not hasattr(_cal_news_mod, "fetch_mekong_weather_news"):
    _cal_news_mod = importlib.reload(_cal_news_mod)
if not hasattr(_db_mod, "register_farmer_subscription"):
    _db_mod = importlib.reload(_db_mod)

ALL_MEKONG_PROVINCES = _rec_mod.ALL_MEKONG_PROVINCES
FARMING_TYPES = _rec_mod.FARMING_TYPES
get_farmer_advisory = _rec_mod.get_farmer_advisory

BULLETIN_PERIODS = _home_mod.BULLETIN_PERIODS
build_upstream_enso_narrative = _home_mod.build_upstream_enso_narrative
get_all_13_provinces_grid_data = _home_mod.get_all_13_provinces_grid_data
get_province_recent_trend = _home_mod.get_province_recent_trend
get_province_snapshot = _home_mod.get_province_snapshot
load_province_monthly_summary = _home_mod.load_province_monthly_summary

get_vietnam_calendar_info = _cal_news_mod.get_vietnam_calendar_info
fetch_mekong_weather_news = _cal_news_mod.fetch_mekong_weather_news

DatabaseManager = _db_mod.DatabaseManager
ROLE_BADGE_STYLES = _db_mod.ROLE_BADGE_STYLES
ROLE_LABELS = _db_mod.ROLE_LABELS
has_permission = _db_mod.has_permission
is_demo_mode = _db_mod.is_demo_mode

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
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


@st.cache_data(ttl=3600, show_spinner=False)
def _get_cached_mekong_news() -> tuple[list[dict[str, str]], bool]:
    return fetch_mekong_weather_news(max_items=6, timeout=3.5)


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
    if not is_demo_mode():
        return
    actor = str(st.session_state.get("current_user", {}).get("username", "demo_session"))
    switched, msg = db.demo_switch_to_user(target_username=target_username, actor_username=actor)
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


# ==============================================================================
# 1. HEADER & TOP NAVIGATION (NHẬN DIỆN · CHỌN TỈNH · ĐĂNG NHẬP / ĐĂNG KÝ)
# ==============================================================================
with st.container(border=True):
    hdr_l, hdr_c, hdr_r = st.columns([2.2, 2.2, 1.9], vertical_alignment="center", gap="medium")

    with hdr_l:
        st.markdown(
            """
            <div>
                <div class="dl-top-brand-title">💧 DROUGHTLENS ĐBSCL</div>
                <p class="dl-top-brand-sub">
                    Cổng Thông tin Thời tiết, Thủy văn &amp; Cảnh báo Hạn hán Đồng bằng sông Cửu Long
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with hdr_c:
        hc1, hc2 = st.columns([1.05, 1.15], gap="small")
        with hc1:
            st.selectbox(
                "Chọn nhanh Tỉnh / TP (13 tỉnh)",
                options=ALL_MEKONG_PROVINCES,
                key="home_header_province",
                on_change=_on_header_province_change,
            )
        with hc2:
            period_labels = [p["label"] for p in BULLETIN_PERIODS]
            sel_period_label = st.selectbox(
                "Mốc dữ liệu hiển thị",
                options=period_labels,
                index=0,
                key="home_period_select",
            )

    with hdr_r:
        if is_admin or is_pro:
            st.markdown(
                f"""
                <div style="text-align:right; margin-bottom:0.35rem; font-size:13.5px;">
                    <b>{html.escape(str(user.get('full_name', '')))}</b> &nbsp;
                    <span style="display:inline-block; padding:0.12rem 0.52rem; border-radius:999px; font-size:12px; font-weight:600;
                                 background:{role_style['bg']}; color:{role_style['color']}; border:1px solid {role_style['border']};">
                        {html.escape(role_label)}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            r_b1, r_b2 = st.columns(2, gap="small")
            with r_b1:
                dash_label = "Vào Quản trị" if is_admin else "Vào Dự báo"
                if st.button(dash_label, key="hdr_open_dash_btn", type="primary", width="stretch"):
                    st.switch_page(
                        "pages/4_Quan_tri_He_thong.py" if is_admin else "pages/2_Du_bao_Kich_ban.py"
                    )
            with r_b2:
                if st.button("Đổi tài khoản", key="hdr_switch_auth_btn", width="stretch"):
                    cur = st.session_state.get("home_auth_panel")
                    st.session_state["home_auth_panel"] = None if cur == "login" else "login"
        else:
            r_b1, r_b2 = st.columns(2, gap="small")
            with r_b1:
                if st.button("Đăng nhập", key="hdr_login_btn", type="primary", icon=":material/login:", width="stretch"):
                    cur = st.session_state.get("home_auth_panel")
                    st.session_state["home_auth_panel"] = None if cur == "login" else "login"
            with r_b2:
                if st.button("Đăng ký", key="hdr_register_btn", icon=":material/person_add:", width="stretch"):
                    cur = st.session_state.get("home_auth_panel")
                    st.session_state["home_auth_panel"] = None if cur == "register" else "register"

# Khối Đăng nhập / Đăng ký / Chọn nhanh vai trò Demo khi mở từ Header
auth_panel = st.session_state.get("home_auth_panel")
if auth_panel in ("login", "register"):
    with st.container(border=True):
        ap_l, ap_r = st.columns([1.25, 1.0], gap="large")
        with ap_l:
            if auth_panel == "login":
                st.markdown("**Đăng nhập tài khoản DroughtLens ĐBSCL**")
                with st.form("home_top_login_form", clear_on_submit=False):
                    in_u = st.text_input("Tên đăng nhập", placeholder="VD: chuyenvien_kttv")
                    in_p = st.text_input("Mật khẩu", type="password", placeholder="Nhập mật khẩu...")
                    ok_btn = st.form_submit_button("Đăng nhập", type="primary", width="stretch")
                if ok_btn:
                    auth_u = db.authenticate_user(in_u, in_p)
                    if auth_u:
                        st.session_state["current_user"] = auth_u
                        st.session_state["home_auth_panel"] = None
                        st.toast(f"Đăng nhập thành công: {auth_u['full_name']}", icon="✅")
                        st.rerun()
                    else:
                        st.error("Tên đăng nhập hoặc mật khẩu không chính xác.")
            else:
                st.markdown("**Đăng ký tài khoản Nông dân mới**")
                with st.form("home_top_reg_form", clear_on_submit=True):
                    rg_u = st.text_input("Tên đăng nhập *", placeholder="vd: nongdan_bentre")
                    rg_n = st.text_input("Họ và tên *", placeholder="vd: Nguyễn Văn Ba")
                    rg_o = st.text_input("Địa phương / HTX", placeholder="vd: Huyện Ba Tri, Bến Tre")
                    rg_p1 = st.text_input("Mật khẩu * (≥8 ký tự, chữ & số)", type="password")
                    rg_p2 = st.text_input("Xác nhận mật khẩu *", type="password")
                    rg_btn = st.form_submit_button("Tạo tài khoản", type="primary", width="stretch")
                if rg_btn:
                    if rg_p1 != rg_p2:
                        st.error("Mật khẩu xác nhận không khớp.")
                    else:
                        ok_r, msg_r, new_u = db.register_public_account(rg_u, rg_n, rg_p1, rg_o)
                        if ok_r and new_u:
                            st.session_state["current_user"] = new_u
                            st.session_state["home_auth_panel"] = None
                            st.toast(msg_r, icon="✅")
                            st.rerun()
                        else:
                            st.error(msg_r)
        with ap_r:
            if is_demo_mode():
                st.markdown("**Chọn nhanh vai trò trình diễn (Demo)**")
                st.caption("Chỉ khả dụng trong chế độ Demo (`DROUGHTLENS_DEMO_MODE=true`), có xác minh từ SQLite.")
                st.button(
                    "🌾 Nông dân / Khách",
                    key="home_demo_guest",
                    width="stretch",
                    on_click=_switch_demo_role_inline,
                    args=(db, "nongdan_dbscl"),
                )
                st.button(
                    "🌊 Chuyên viên Thủy văn",
                    key="home_demo_spec",
                    width="stretch",
                    on_click=_switch_demo_role_inline,
                    args=(db, "chuyenvien_kttv"),
                )
                st.button(
                    "🛡️ Quản trị viên",
                    key="home_demo_admin",
                    width="stretch",
                    on_click=_switch_demo_role_inline,
                    args=(db, "admin_droughtlens"),
                )
            else:
                st.info("Chế độ trình diễn đang tắt (Production). Vui lòng đăng nhập bằng tài khoản được cấp.")


# ==============================================================================
# 2. HERO WEATHER & DROUGHT CARD (TRÁI: THỜI TIẾT & HẠN · PHẢI: XU HƯỚNG & ENSO)
# ==============================================================================
selected_province = st.session_state["selected_province"]
period_meta = next(p for p in BULLETIN_PERIODS if p["label"] == sel_period_label)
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

hero_wmo = classify_wmo_level(snapshot["spei_3m"])
hero_icon = get_wmo_status_icon(snapshot["spei_3m"])
hero_wmo_badge = render_wmo_badge(snapshot["spei_3m"], show_value=True, inline=True)
source_badge = render_data_source_badge(
    f"{snapshot['data_type_label']} · {snapshot['period_text']}",
    is_historical=is_hist_event or not snapshot["has_data"],
    inline=True,
)

temp_str = f"{snapshot['temp_c']:.1f}°C" if snapshot["temp_c"] is not None else "Chưa có dữ liệu"
rain_str = f"{snapshot['precip_mm']:.1f} mm" if snapshot["precip_mm"] is not None else "Chưa có dữ liệu"
swvl_str = f"{snapshot['swvl1']:.3f} m³/m³" if snapshot["swvl1"] is not None else "Chưa có dữ liệu"
spei_str = f"{snapshot['spei_3m']:+.2f}" if snapshot["spei_3m"] is not None else "Chưa có dữ liệu"

st.markdown("<div style='margin-top:0.55rem;'></div>", unsafe_allow_html=True)
with st.container(border=True):
    hero_l, hero_r = st.columns([1.05, 1.15], gap="large")

    # A. Khu vực bên trái: Thời tiết và tình hình hạn hán
    with hero_l:
        st.markdown(
            f"""
            <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.45rem;">
                <div>
                    <div style="font-size:24px; font-weight:800; color:#0f172a; line-height:1.2;">
                        {html.escape(selected_province)}
                    </div>
                    <div style="font-size:13.5px; color:#64748b; margin-top:0.12rem;">
                        Vùng sinh thái: <b>{html.escape(snapshot['zone_label'])}</b> · Nguồn: ERA5-Land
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
                    <div class="dl-weather-stat-label">Lượng mưa</div>
                    <div class="dl-weather-stat-val">{html.escape(rain_str)}</div>
                </div>
                <div class="dl-weather-stat">
                    <div class="dl-weather-stat-label">Độ ẩm đất (SWVL1)</div>
                    <div class="dl-weather-stat-val">{html.escape(swvl_str)}</div>
                </div>
                <div class="dl-weather-stat">
                    <div class="dl-weather-stat-label">Chỉ số SPEI-3m</div>
                    <div class="dl-weather-stat-val">{html.escape(spei_str)}</div>
                </div>
            </div>

            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-left:4px solid {hero_wmo['dot']};
                        border-radius:10px; padding:0.78rem 0.95rem; font-size:15px; line-height:1.58; color:#1e293b;">
                {html.escape(snapshot['plain_summary'])}
            </div>
            """,
            unsafe_allow_html=True,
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

        st.markdown(
            f"""
            <div class="dl-climate-box">
                <div style="font-size:13px; font-weight:700; text-transform:uppercase; letter-spacing:0.03em; color:#0369a1; margin-bottom:0.32rem;">
                    Tín hiệu Thượng nguồn Mê Kông &amp; ENSO
                </div>
                <div style="font-size:13.5px; color:#334155; margin-bottom:0.35rem;">
                    <b>Thượng nguồn:</b> {html.escape(climate_sig['upstream_status'])} &nbsp;|&nbsp;
                    <b>ENSO:</b> {html.escape(climate_sig['enso_phase'])}
                </div>
                <div style="font-size:14.5px; line-height:1.55; color:#1e293b;">
                    {html.escape(climate_sig['narrative'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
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
        st.markdown(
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
            """,
            unsafe_allow_html=True,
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

            st.markdown(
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
                """,
                unsafe_allow_html=True,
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
                st.toast(msg_sub, icon="✅")
                st.success(msg_sub, icon=":material/check_circle:")
            else:
                st.error(msg_sub, icon=":material/error:")


# ==============================================================================
# 4. LƯỚI TỔNG QUAN 13 TỈNH ĐBSCL (GRID 4 CỘT × 4 HÀNG)
# ==============================================================================
st.markdown("<div style='margin-top:0.95rem;'></div>", unsafe_allow_html=True)
st.subheader("Tình hình thời tiết & hạn hán tại 13 tỉnh ĐBSCL")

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

            with grid_cols[idx]:
                st.markdown(
                    f"""
                    <div class="{tile_cls}" style="border-top: 3px solid {wmo['dot']};">
                        <div class="dl-prov-tile-head">
                            <span class="dl-prov-tile-name">{html.escape(prov_name)}</span>
                            <span style="font-size:20px;">{icon}</span>
                        </div>
                        <div style="font-size:12px; color:#64748b; margin-bottom:0.3rem;">
                            {html.escape(item['zone_label'])}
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
                    """,
                    unsafe_allow_html=True,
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
        safe_title = html.escape(art["title"])
        safe_source = html.escape(art["source"])
        safe_pub = html.escape(art["published"])
        safe_summary = html.escape(art["summary"])
        safe_link = html.escape(art["link"], quote=True)
        with n_cols[col_i]:
            st.markdown(
                f"""
                <div class="dl-news-card">
                    <div>
                        <div class="dl-news-meta">{safe_source} · {safe_pub}</div>
                        <div class="dl-news-title">{safe_title}</div>
                        <p class="dl-news-summary">{safe_summary}</p>
                    </div>
                    <div>
                        <a class="dl-news-link" href="{safe_link}" target="_blank" rel="noopener noreferrer">
                            Đọc bài viết gốc →
                        </a>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
