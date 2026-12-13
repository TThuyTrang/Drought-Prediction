"""Thanh tiêu đề trên cùng (tông xanh thủy văn – nông nghiệp) & Dải điều hướng nằm ngang."""

from __future__ import annotations

import html
import importlib
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.components import ui_cards as _ui_mod
from app.config import DEMO_MODE
from drought_prediction.analytics import recommendations as _rec_mod
from drought_prediction.database import db_manager as _db_mod

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
FORECAST_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "drought_forecasting" / "latest_automated_forecast.parquet"


@st.cache_data(ttl=120, show_spinner=False)
def _get_header_period_badges(gold_path_str: str, forecast_path_str: str) -> tuple[str, str]:
    """Đọc động nhãn kỳ Quan trắc chốt tháng và kỳ Dự báo AI từ latest_automated_forecast.parquet."""
    obs_label = "N/A"
    fc_label = "N/A"

    fp = Path(forecast_path_str)
    if fp.is_file():
        try:
            df_fc = pd.read_parquet(fp, columns=["base_month", "forecast_month"])
            if not df_fc.empty:
                b_ts = pd.Timestamp(f"{str(df_fc['base_month'].iloc[0]).strip()}-01")
                f_ts = pd.Timestamp(f"{str(df_fc['forecast_month'].iloc[0]).strip()}-01")
                obs_label = f"T{b_ts.month:02d}/{b_ts.year}"
                fc_label = f"T{f_ts.month:02d}/{f_ts.year}"
                return obs_label, fc_label
        except Exception:
            pass

    gp = Path(gold_path_str)
    if gp.is_file():
        try:
            ts_col = pd.read_parquet(gp, columns=["valid_time"])["valid_time"]
            max_ts = pd.to_datetime(ts_col).max()
            nxt_ts = max_ts + pd.offsets.MonthBegin(1)
            obs_label = f"T{max_ts.month:02d}/{max_ts.year}"
            fc_label = f"T{nxt_ts.month:02d}/{nxt_ts.year}"
        except Exception:
            obs_label, fc_label = "T11/2026", "T12/2026"
    return obs_label, fc_label

if not hasattr(_ui_mod, "render_brand_logo"):
    _ui_mod = importlib.reload(_ui_mod)
if not hasattr(_rec_mod, "ALL_MEKONG_PROVINCES"):
    _rec_mod = importlib.reload(_rec_mod)
if not hasattr(_db_mod, "register_public_account"):
    _db_mod = importlib.reload(_db_mod)

render_brand_logo = _ui_mod.render_brand_logo
ALL_MEKONG_PROVINCES = _rec_mod.ALL_MEKONG_PROVINCES
DatabaseManager = _db_mod.DatabaseManager
ROLE_BADGE_STYLES = _db_mod.ROLE_BADGE_STYLES
ROLE_LABELS = _db_mod.ROLE_LABELS
has_permission = _db_mod.has_permission


def _sync_global_province() -> None:
    chosen = st.session_state.get("global_top_province", ALL_MEKONG_PROVINCES[0])
    st.session_state["selected_province"] = chosen
    st.session_state["home_header_province"] = chosen
    farmer_prof = st.session_state.get("farmer_profile")
    ftype = farmer_prof.get("farming_type", "Lúa") if isinstance(farmer_prof, dict) else "Lúa"
    st.session_state["farmer_profile"] = {"province": chosen, "farming_type": ftype}


def _switch_demo_user(db: DatabaseManager, target_username: str) -> None:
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


def render_top_nav(db: DatabaseManager, current_page_title: str) -> None:
    """Hiển thị thanh thương hiệu xanh + tìm tỉnh + tài khoản và dải menu ngang phân quyền."""
    user: dict[str, Any] = st.session_state.get("current_user") or {
        "username": "nongdan_dbscl",
        "full_name": "Nguyễn Văn Minh",
        "role": "guest",
        "role_label": ROLE_LABELS["guest"],
    }
    role = str(user.get("role", "guest"))
    role_label = ROLE_LABELS.get(role, role)
    role_style = ROLE_BADGE_STYLES.get(role, ROLE_BADGE_STYLES["guest"])
    is_auth = bool(st.session_state.get("is_authenticated", False))

    if "selected_province" not in st.session_state or st.session_state["selected_province"] not in ALL_MEKONG_PROVINCES:
        st.session_state["selected_province"] = "Bến Tre"
    st.session_state["global_top_province"] = st.session_state["selected_province"]

    today_str = datetime.now().strftime("%d/%m/%Y")
    obs_badge_str, fc_badge_str = _get_header_period_badges(str(GOLD_PARQUET_PATH), str(FORECAST_PARQUET_PATH))

    # ------------------------------------------------------------------
    # 1. THANH TRÊN TÔNG XANH SÂU HIỆN ĐẠI + LOGO SVG KÍNH MỜ
    # ------------------------------------------------------------------
    header_logo = render_brand_logo(size=44, with_glass_badge=True, inline=True)
    st.markdown(
        f"""
        <div class="dl-topbar-banner">
            <div class="dl-topbar-brand-wrap">
                {header_logo}
                <div class="dl-topbar-brand">
                    <div class="dl-topbar-logo">DROUGHTLENS ĐBSCL</div>
                    <div class="dl-topbar-tagline">Hệ thống Dự báo &amp; Cảnh báo Hạn hán ĐBSCL bằng AI · 13 Tỉnh Thành</div>
                </div>
            </div>
            <div class="dl-topbar-meta">
                <span class="dl-topbar-chip">📅 {today_str}</span>
                <span class="dl-topbar-chip">📡 Quan trắc: {html.escape(obs_badge_str)}</span>
                <span class="dl-topbar-chip" style="background:rgba(52,211,153,0.22); color:#ecfdf5; border-color:rgba(110,231,183,0.55); font-weight:700;">
                    🤖 Dự báo AI: {html.escape(fc_badge_str)}
                </span>
                <span class="dl-topbar-chip" style="background:{role_style['bg']}; color:{role_style['color']}; border-color:{role_style['border']};">
                    {html.escape(str(user.get('full_name', 'Khách')))} · {html.escape(role_label)}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # 2. DẢI MENU NGANG TRẮNG + CHỌN TỈNH NHANH + ĐĂNG NHẬP / ĐĂNG XUẤT
    # ------------------------------------------------------------------
    nav_items: list[tuple[str, str, str]] = [
        ("Trang chủ", "pages/0_Trang_chu.py", "Trang chủ & Bản tin Hạn"),
        ("Giám sát & Bản đồ", "pages/1_Giam_sat_Ban_do.py", "Giám sát & Bản đồ Hạn"),
    ]
    if has_permission(role, "run_scenario"):
        nav_items.append(("Dự báo & Kịch bản", "pages/2_Du_bao_Kich_ban.py", "Dự báo & Kịch bản Lưu vực"))
    if has_permission(role, "view_analytics"):
        nav_items.append(("Phân tích hiệu năng", "pages/3_Phan_tich_Hieu_nang.py", "Phân tích Hiệu năng Mô hình"))
    if has_permission(role, "view_system_admin"):
        nav_items.append(("Quản trị hệ thống", "pages/4_Quan_tri_He_thong.py", "Quản trị Hệ thống & RBAC"))

    # Căn chỉnh tỷ lệ cột cân đối theo số mục menu của từng vai trò
    if len(nav_items) <= 2:
        col_ratios = [2.2, 1.5, 1.5]
    elif len(nav_items) <= 4:
        col_ratios = [3.6, 1.35, 1.25]
    else:
        col_ratios = [4.3, 1.25, 1.15]

    with st.container(border=True):
        # Hàng điều hướng chính: menu ngang bên trái, chọn tỉnh + tài khoản bên phải
        bar_l, bar_mid, bar_r = st.columns(col_ratios, vertical_alignment="center", gap="small")

        with bar_l:
            n_cols = st.columns(len(nav_items), gap="small")
            for idx, (short_label, page_path, full_title) in enumerate(nav_items):
                is_active = current_page_title == full_title
                with n_cols[idx]:
                    if st.button(
                        short_label,
                        key=f"topnav_btn_{idx}_{short_label}",
                        type="primary" if is_active else "secondary",
                        width="stretch",
                    ):
                        if not is_active:
                            st.switch_page(page_path)

        with bar_mid:
            st.selectbox(
                "Chọn nhanh tỉnh ĐBSCL",
                options=ALL_MEKONG_PROVINCES,
                key="global_top_province",
                on_change=_sync_global_province,
                label_visibility="collapsed",
            )

        with bar_r:
            if is_auth:
                if st.button(
                    "Đăng xuất",
                    key="topnav_logout_btn",
                    icon=":material/logout:",
                    width="stretch",
                ):
                    st.session_state["is_authenticated"] = False
                    st.session_state["current_user"] = db.get_user_by_role("guest") or {
                        "id": 0,
                        "username": "nongdan_dbscl",
                        "full_name": "Nguyễn Văn Minh",
                        "role": "guest",
                        "role_label": ROLE_LABELS["guest"],
                        "organization": "Đồng bằng sông Cửu Long",
                    }
                    st.session_state["home_auth_panel"] = None
                    st.toast("Đã đăng xuất khỏi phiên làm việc.", icon="👋")
                    st.rerun()
            else:
                if st.button(
                    "Đăng nhập / Đăng ký",
                    key="topnav_auth_btn",
                    type="primary",
                    icon=":material/person:",
                    width="stretch",
                ):
                    cur = st.session_state.get("home_auth_panel")
                    st.session_state["home_auth_panel"] = None if cur in ("login", "register") else "login"

    # ------------------------------------------------------------------
    # 3. KHỐI ĐĂNG NHẬP / ĐĂNG KÝ DÙNG CHUNG (MỞ TỪ THANH TRÊN)
    # ------------------------------------------------------------------
    auth_panel = st.session_state.get("home_auth_panel")
    if auth_panel in ("login", "register"):
        with st.container(border=True):
            login_logo = render_brand_logo(size=52, with_glass_badge=True, light_surface=True, inline=True)
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:0.85rem; margin-bottom:0.8rem;">
                    {login_logo}
                    <div>
                        <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:18px; font-weight:800; color:#0f172a;">
                            Xác thực Tài khoản DroughtLens ĐBSCL
                        </div>
                        <div style="font-size:13.5px; color:#475569;">
                            Đăng nhập để mở rộng quyền chuyên môn hoặc đăng ký tài khoản Nông dân mới.
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if DEMO_MODE:
                ap_l, ap_r = st.columns([1.3, 0.9], gap="large")
            else:
                ap_l = st.container()
                ap_r = None

            with ap_l:
                t_login, t_reg = st.tabs(["Đăng nhập tài khoản", "Đăng ký tài khoản Nông dân mới"])
                with t_login:
                    with st.form("global_top_login_form", clear_on_submit=False):
                        lc1, lc2 = st.columns(2)
                        with lc1:
                            in_u = st.text_input("Tên đăng nhập", placeholder="Nhập tên đăng nhập...")
                        with lc2:
                            in_p = st.text_input("Mật khẩu", type="password", placeholder="Nhập mật khẩu...")
                        ok_btn = st.form_submit_button("Đăng nhập", type="primary", width="stretch")
                    if ok_btn:
                        auth_u = db.authenticate_user(in_u, in_p)
                        if auth_u:
                            st.session_state["current_user"] = auth_u
                            st.session_state["is_authenticated"] = True
                            st.session_state["home_auth_panel"] = None
                            st.toast(f"Đăng nhập thành công: {auth_u['full_name']}", icon="✅")
                            st.rerun()
                        else:
                            st.error("Tên đăng nhập hoặc mật khẩu không chính xác.")

                with t_reg:
                    with st.form("global_top_reg_form", clear_on_submit=True):
                        rc1, rc2 = st.columns(2)
                        with rc1:
                            rg_u = st.text_input("Tên đăng nhập *", placeholder="vd: nongdan_bentre")
                            rg_n = st.text_input("Họ và tên *", placeholder="vd: Nguyễn Văn Ba")
                            rg_o = st.text_input("Địa phương / HTX", placeholder="vd: Huyện Ba Tri, Bến Tre")
                        with rc2:
                            rg_p1 = st.text_input("Mật khẩu * (≥8 ký tự, chữ & số)", type="password")
                            rg_p2 = st.text_input("Xác nhận mật khẩu *", type="password")
                        rg_btn = st.form_submit_button("Tạo tài khoản Nông dân", type="primary", width="stretch")
                    if rg_btn:
                        if rg_p1 != rg_p2:
                            st.error("Mật khẩu xác nhận không khớp.")
                        else:
                            ok_r, msg_r, new_u = db.register_public_account(rg_u, rg_n, rg_p1, rg_o)
                            if ok_r and new_u:
                                st.session_state["current_user"] = new_u
                                st.session_state["is_authenticated"] = True
                                st.session_state["home_auth_panel"] = None
                                st.toast(msg_r, icon="✅")
                                st.rerun()
                            else:
                                st.error(msg_r)

            if ap_r is not None:
                with ap_r:
                    st.markdown("**Chọn nhanh vai trò trình diễn (Demo)**")
                    st.caption("Chỉ khả dụng khi `DEMO_MODE = True`.")
                    st.button(
                        "🌾 Nông dân / Khách",
                        key="topnav_demo_guest",
                        width="stretch",
                        on_click=_switch_demo_user,
                        args=(db, "nongdan_dbscl"),
                    )
                    st.button(
                        "🌊 Chuyên viên Thủy văn",
                        key="topnav_demo_spec",
                        width="stretch",
                        on_click=_switch_demo_user,
                        args=(db, "chuyenvien_kttv"),
                    )
                    st.button(
                        "🛡️ Quản trị viên",
                        key="topnav_demo_admin",
                        width="stretch",
                        on_click=_switch_demo_user,
                        args=(db, "admin_droughtlens"),
                    )
