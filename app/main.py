"""Điểm khởi chạy chính của ứng dụng Web DroughtLens ĐBSCL (Streamlit Multipage)."""

from __future__ import annotations

import sys
from pathlib import Path

# Đảm bảo đường dẫn gốc dự án và thư mục src luôn có trong sys.path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
for path_entry in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import importlib
import streamlit as st

from drought_prediction.database import db_manager as _db_mod

if not hasattr(_db_mod, "is_demo_mode") or not hasattr(_db_mod, "register_farmer_subscription") or not hasattr(_db_mod, "get_pipeline_runs"):
    _db_mod = importlib.reload(_db_mod)

from app.components.sidebar import render_sidebar
from app.components.theme import inject_custom_css
from app.components.top_nav import render_top_nav
from app.config import DEMO_MODE

DatabaseManager = _db_mod.DatabaseManager

st.set_page_config(
    page_title="DroughtLens ĐBSCL — Giám sát & Dự báo Hạn hán",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def get_db_manager() -> DatabaseManager:
    """Khởi tạo và lưu cache kết nối DatabaseManager cho ứng dụng."""
    return DatabaseManager(db_path=PROJECT_ROOT / "data" / "drought_app.db")


def main() -> None:
    inject_custom_css()
    db = st.session_state.get("db_manager") or get_db_manager()
    if (
        not hasattr(db, "verify_user_permission")
        or not hasattr(db, "demo_switch_to_user")
        or not hasattr(db, "register_farmer_subscription")
        or not hasattr(db, "get_pipeline_runs")
    ):
        get_db_manager.clear()
        db = get_db_manager()
    st.session_state["db_manager"] = db

    pages_dir = APP_DIR / "pages"
    pages = [
        st.Page(
            str(pages_dir / "0_Trang_chu.py"),
            title="Trang chủ & Bản tin Hạn",
            icon="🏠",
            default=True,
        ),
        st.Page(
            str(pages_dir / "1_Giam_sat_Ban_do.py"),
            title="Giám sát & Bản đồ Hạn",
            icon="🗺️",
        ),
        st.Page(
            str(pages_dir / "2_Du_bao_Kich_ban.py"),
            title="Dự báo & Kịch bản Lưu vực",
            icon="🌊",
        ),
        st.Page(
            str(pages_dir / "3_Phan_tich_Hieu_nang.py"),
            title="Phân tích Hiệu năng Mô hình",
            icon="📊",
        ),
        st.Page(
            str(pages_dir / "4_Quan_tri_He_thong.py"),
            title="Quản trị Hệ thống & RBAC",
            icon="🛡️",
        ),
    ]

    nav = st.navigation(pages, position="hidden")
    render_sidebar(db)
    render_top_nav(db, current_page_title=nav.title)
    nav.run()


main()
