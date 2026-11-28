"""Trang 4: Quản trị Hệ thống, Phân quyền RBAC & Nhật ký Dự báo (System Administration)."""

from __future__ import annotations

import html
import importlib
import math
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.config import DEMO_MODE
from app.components.theme import PALETTE
from app.components.ui_cards import (
    render_callout_card,
    render_kpi_card,
    render_page_header,
)
from drought_prediction.database import db_manager as _db_mod
from drought_prediction import system_health as _health_mod

if (
    not hasattr(_db_mod, "is_demo_mode")
    or not hasattr(_db_mod, "check_database_health")
    or not hasattr(_db_mod, "get_farmer_subscriptions")
):
    _db_mod = importlib.reload(_db_mod)
if not hasattr(_health_mod, "run_full_health_check"):
    _health_mod = importlib.reload(_health_mod)

APP_VERSION = _db_mod.APP_VERSION
DatabaseManager = _db_mod.DatabaseManager
ROLE_BADGE_STYLES = _db_mod.ROLE_BADGE_STYLES
ROLE_LABELS = _db_mod.ROLE_LABELS
has_permission = _db_mod.has_permission
run_full_health_check = _health_mod.run_full_health_check

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "drought_app.db"
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models" / "basin_aware_v2"

STATUS_BADGE_STYLES: dict[str, dict[str, str]] = {
    "Ready": {"bg": "#dcfce7", "color": "#166534", "border": "#86efac", "label": "Ready"},
    "Warning": {"bg": "#fef9c3", "color": "#a16207", "border": "#fde047", "label": "Warning"},
    "Missing": {"bg": "#fee2e2", "color": "#b91c1c", "border": "#fca5a5", "label": "Missing"},
    "Error": {"bg": "#ffe4e6", "color": "#9f1239", "border": "#fda4af", "label": "Error"},
}


def _status_badge_html(status: str) -> str:
    style = STATUS_BADGE_STYLES.get(status, STATUS_BADGE_STYLES["Warning"])
    return (
        f'<span style="display:inline-flex; align-items:center; gap:0.3rem; '
        f'padding:0.16rem 0.62rem; border-radius:999px; font-size:0.75rem; font-weight:600; '
        f'background:{style["bg"]}; color:{style["color"]}; border:1px solid {style["border"]};">'
        f'{html.escape(style["label"])}</span>'
    )


def _role_badge_html(role: str) -> str:
    style = ROLE_BADGE_STYLES.get(role, ROLE_BADGE_STYLES["guest"])
    label = ROLE_LABELS.get(role, role)
    return (
        f'<span style="display:inline-flex; align-items:center; '
        f'padding:0.14rem 0.58rem; border-radius:999px; font-size:0.74rem; font-weight:600; '
        f'background:{style["bg"]}; color:{style["color"]}; border:1px solid {style["border"]};">'
        f'{html.escape(label)}</span>'
    )


@st.cache_data(ttl=120, show_spinner="Đang kiểm tra sức khỏe dữ liệu, mô hình và cơ sở dữ liệu...")
def _cached_health_report(project_root_str: str, db_path_str: str, _nonce: int) -> dict[str, Any]:
    """Chạy kiểm tra sức khỏe hệ thống có cache ngắn hạn và hỗ trợ làm mới thủ công."""
    local_db = DatabaseManager(db_path=Path(db_path_str))
    return run_full_health_check(project_root=Path(project_root_str), db=local_db)


def _export_logs_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Xuất DataFrame nhật ký dự báo sang CSV mã hóa UTF-8-SIG (tương thích Excel tiếng Việt)."""
    safe_cols = [c for c in df.columns if "password" not in c.lower() and "token" not in c.lower()]
    return df[safe_cols].to_csv(index=False).encode("utf-8-sig")


# ==============================================================================
# 0. TIÊU ĐỀ TRANG & THANH TRẠNG THÁI PHIÊN TRUY CẬP
# ==============================================================================
render_page_header(
    title="QUẢN TRỊ HỆ THỐNG & NHẬT KÝ DỰ BÁO",
    subtitle="System Administration, Access Control & Forecast Audit Logs.",
    badge_text="System Administration · RBAC",
)

db: DatabaseManager = st.session_state.get("db_manager") or DatabaseManager(db_path=DB_PATH)
user: dict[str, Any] = st.session_state.get("current_user") or {
    "username": "nongdan_dbscl",
    "full_name": "Khách",
    "role": "guest",
    "role_label": ROLE_LABELS["guest"],
}
current_username = str(user.get("username", "")).strip()
session_role = str(user.get("role", "guest")).strip()
role_label = ROLE_LABELS.get(session_role, session_role)
access_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
demo_enabled = DEMO_MODE

# Xác minh kép: vừa kiểm tra quyền phiên, vừa đối chiếu trực tiếp từ SQLite
is_verified_admin = (
    has_permission(session_role, "view_system_admin")
    and db.verify_user_permission(current_username, "view_system_admin")
)

st.markdown(
    f"""
    <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
                gap:0.75rem; background:#ffffff; border:1px solid #e2e8f0; border-radius:12px;
                padding:0.65rem 1rem; margin-bottom:1rem; font-size:0.84rem; color:#334155;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.85rem;">
            <span><b>Trạng thái ứng dụng:</b> {_status_badge_html("Ready")}</span>
            <span>|</span>
            <span><b>Tài khoản:</b> <code>@{html.escape(current_username or "guest")}</code></span>
            <span>|</span>
            <span><b>Vai trò:</b> {_role_badge_html(session_role)}</span>
        </div>
        <div style="color:#64748b; font-size:0.80rem;">
            Thời điểm truy cập: <b>{access_time}</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 1. KIỂM SOÁT TRUY CẬP QUẢN TRỊ VIÊN (RBAC GATE)
# ==============================================================================
if not is_verified_admin:
    with st.container(border=True):
        render_callout_card(
            title="Khu vực dành riêng cho Quản trị viên",
            body=(
                "Bạn hiện không có quyền truy cập phân hệ quản trị hệ thống. "
                "Khu vực này chỉ dành cho tài khoản có vai trò Administrator."
            ),
            variant="pink",
        )

        if demo_enabled:
            st.markdown(
                "<div style='font-size:0.85rem; color:#475569; margin-bottom:0.55rem;'>"
                "Hệ thống đang chạy ở <b>chế độ Demo/Development</b>. Bạn có thể chuyển sang tài khoản "
                "Quản trị viên đã được xác minh trong cơ sở dữ liệu để kiểm thử phân hệ quản trị."
                "</div>",
                unsafe_allow_html=True,
            )
            col_btn, col_note = st.columns([2.1, 3.9], vertical_alignment="center")
            with col_btn:
                switch_clicked = st.button(
                    "Chuyển sang tài khoản Quản trị viên",
                    key="p4_demo_switch_admin_btn",
                    type="primary",
                    icon=":material/admin_panel_settings:",
                    width="stretch",
                )
            with col_note:
                st.caption(
                    "Tài khoản mục tiêu: `admin_droughtlens` (xác minh từ SQLite, ghi nhận audit log)."
                )

            if switch_clicked:
                admin_user, switch_msg = db.demo_switch_to_user(
                    target_username="admin_droughtlens",
                    actor_username=current_username or "guest",
                    demo_mode=demo_enabled,
                )
                if admin_user is not None:
                    st.session_state["current_user"] = admin_user
                    st.session_state["auth_notice"] = switch_msg
                    st.rerun()
                else:
                    st.error(switch_msg)
        else:
            st.info(
                "Chế độ vận hành thực tế (Production Mode) đang bật. Vui lòng đăng nhập bằng tài khoản Quản trị viên có thẩm quyền.",
                icon=":material/lock:",
            )
            p4_b1, p4_b2 = st.columns(2, gap="medium")
            with p4_b1:
                if st.button("Quay lại Trang chủ", key="p4_back_home_btn", icon=":material/home:", width="stretch"):
                    st.switch_page("pages/0_Trang_chu.py")
            with p4_b2:
                if st.button("Đăng nhập tài khoản Quản trị viên", key="p4_goto_login_btn", type="primary", icon=":material/login:", width="stretch"):
                    st.session_state["home_auth_panel"] = "login"
                    st.switch_page("pages/0_Trang_chu.py")
    st.stop()


# ==============================================================================
# 2. CẤU TRÚC 4 PHÂN HỆ QUẢN TRỊ (TABS)
# ==============================================================================
if "p4_health_nonce" not in st.session_state:
    st.session_state["p4_health_nonce"] = 0

tab_health, tab_users, tab_farmers, tab_logs, tab_sysinfo = st.tabs(
    [
        ":material/monitor_heart: Giám sát Hệ thống & Artifact",
        ":material/manage_accounts: Quản lý Người dùng & RBAC",
        ":material/agriculture: Đăng ký Cảnh báo Nông dân",
        ":material/history: Nhật ký Dự báo & Kiểm toán",
        ":material/info: Thông tin Hệ thống & Bảo trì",
    ]
)


# ------------------------------------------------------------------------------
# TAB 1: SYSTEM & ARTIFACT HEALTH MONITOR
# ------------------------------------------------------------------------------
with tab_health:
    h_top_l, h_top_r = st.columns([3.8, 1.4], vertical_alignment="center")
    with h_top_l:
        st.subheader("Kiểm tra sức khỏe dữ liệu, mô hình và cơ sở dữ liệu")
    with h_top_r:
        if st.button(
            "Làm mới kiểm tra hệ thống",
            key="p4_refresh_health_btn",
            icon=":material/refresh:",
            width="stretch",
        ):
            _cached_health_report.clear()
            st.session_state["p4_health_nonce"] += 1
            st.rerun()

    health = _cached_health_report(
        str(PROJECT_ROOT),
        str(db.db_path),
        int(st.session_state["p4_health_nonce"]),
    )
    h_sum = health["summary"]
    gold = health["gold"]
    silver_list = health["silver"]
    model_list = health["models"]
    db_health = health["database"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            label="Tổng số Artifact",
            value=str(h_sum["total_artifacts"]),
            delta="Gold · Silver · Models · DB",
            help_text=f"Cập nhật: {health['checked_at']}",
            accent_color=PALETTE["primary"],
        )
    with k2:
        render_kpi_card(
            label="Artifact Sẵn sàng",
            value=f"{h_sum['ready_count']} / {h_sum['total_artifacts']}",
            delta="Ổn định" if h_sum["ready_count"] == h_sum["total_artifacts"] else f"{h_sum['warning_count']} cảnh báo",
            help_text="Kiểm tra trực tiếp từ đĩa",
            accent_color="#16a34a" if h_sum["issue_count"] == 0 else PALETTE["teal"],
        )
    with k3:
        issue_total = h_sum["issue_count"] + h_sum["warning_count"]
        render_kpi_card(
            label="Thiếu / Lỗi / Cảnh báo",
            value=str(issue_total),
            delta=f"{h_sum['issue_count']} lỗi · {h_sum['warning_count']} cảnh báo",
            help_text="Tự động đối chiếu tham chiếu",
            accent_color="#dc2626" if h_sum["issue_count"] > 0 else ("#eab308" if h_sum["warning_count"] > 0 else PALETTE["teal"]),
            bg_tint=PALETTE["accent_pink"] if h_sum["issue_count"] > 0 else None,
        )
    with k4:
        render_kpi_card(
            label="Trạng thái Database",
            value=db_health["status"],
            delta=f"SQLite {db_health['sqlite_version']}",
            help_text=f"{db_health['users_count']} users · {db_health['forecast_logs_count']} logs",
            accent_color="#16a34a" if db_health["status"] == "Ready" else "#dc2626",
            bg_tint=PALETTE["primary_soft"] if db_health["status"] == "Ready" else PALETTE["accent_pink"],
        )

    st.markdown("<div style='margin-top:0.9rem;'></div>", unsafe_allow_html=True)

    # Nhóm 1 — Gold Data
    with st.container(border=True):
        st.markdown(
            f"**Nhóm 1 — Gold Data** &nbsp; {_status_badge_html(gold['status'])}",
            unsafe_allow_html=True,
        )
        st.caption(
            "Tệp: `data/gold/gold_drought_features_basin_aware.parquet` · "
            "Tham chiếu chuẩn: **100,082 dòng · 33 cột · 0 NaN**"
        )
        gold_df_view = pd.DataFrame(
            [
                {
                    "Dataset": gold["name"],
                    "Trạng thái": gold["status"],
                    "Kích thước": gold["size_human"],
                    "Số dòng": f"{gold['rows']:,}" if gold["rows"] is not None else "—",
                    "Số cột": str(gold["cols"]) if gold["cols"] is not None else "—",
                    "Giá trị Null": f"{gold['null_count']:,}" if gold["null_count"] is not None else "—",
                    "Cập nhật gần nhất": gold["updated_at"],
                    "Trạng thái Schema": gold["schema_status"],
                }
            ]
        )
        st.dataframe(
            gold_df_view,
            width="stretch",
            hide_index=True,
            alt="Bảng kiểm tra sức khỏe dữ liệu Gold Basin-Aware",
        )
        if gold.get("warnings"):
            for warn_msg in gold["warnings"]:
                st.warning(warn_msg, icon=":material/warning:")
        elif gold["status"] in {"Missing", "Error"}:
            st.error(gold["message"], icon=":material/error:")

        if gold.get("dtypes"):
            with st.expander("Xem chi tiết kiểu dữ liệu (33 cột Gold Parquet)", expanded=False):
                dtype_df = pd.DataFrame(
                    [{"Tên cột": col, "Kiểu dữ liệu (Arrow)": dt} for col, dt in gold["dtypes"].items()]
                )
                st.dataframe(
                    dtype_df,
                    width="stretch",
                    hide_index=True,
                    height=260,
                    alt="Danh sách cột và kiểu dữ liệu của Gold Parquet",
                )

    # Nhóm 2 — Silver Data
    with st.container(border=True):
        st.markdown("**Nhóm 2 — Silver Data**")
        silver_rows = [
            {
                "Dataset": s["name"],
                "Trạng thái": s["status"],
                "Dung lượng": s["size_human"],
                "Số dòng": f"{s['rows']:,}" if s["rows"] is not None else "—",
                "Số cột": str(s["cols"]) if s["cols"] is not None else "—",
                "Null count": f"{s['null_count']:,}" if s["null_count"] is not None else "—",
                "Cập nhật gần nhất": s["updated_at"],
                "Khả năng đọc": "Đọc thành công" if s["readable"] else s["message"],
            }
            for s in silver_list
        ]
        st.dataframe(
            pd.DataFrame(silver_rows),
            width="stretch",
            hide_index=True,
            alt="Bảng kiểm tra sức khỏe hai dataset tầng Silver",
        )

    # Nhóm 3 — Model Artifacts
    with st.container(border=True):
        st.markdown("**Nhóm 3 — Model Artifacts (`models/basin_aware_v2/`)**")
        ml_models = [m for m in model_list if m["group"] == "Machine Learning Models"]
        prep_models = [m for m in model_list if m["group"] == "Preprocessing & Ensemble"]

        st.markdown("##### Machine Learning Models")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Mô hình": m["name"],
                        "Tên tệp": m["file_name"],
                        "Trạng thái": m["status"],
                        "Dung lượng": m["size_human"],
                        "Cập nhật gần nhất": m["updated_at"],
                        "Kiểm tra định dạng": m["format_check"],
                    }
                    for m in ml_models
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Bảng kiểm tra các tệp mô hình học máy Basin-Aware v2",
        )

        st.markdown("##### Preprocessing & Ensemble")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Artifact": m["name"],
                        "Tên tệp": m["file_name"],
                        "Trạng thái": m["status"],
                        "Dung lượng": m["size_human"],
                        "Cập nhật gần nhất": m["updated_at"],
                        "Kiểm tra định dạng": m["format_check"],
                    }
                    for m in prep_models
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Bảng kiểm tra các tệp scaler và trọng số ensemble Basin-Aware v2",
        )

        ens_item = next((m for m in prep_models if m["kind"] == "json"), None)
        if ens_item and ens_item.get("details", {}).get("weights"):
            w_map = ens_item["details"]["weights"]
            w_text = " · ".join(f"`{k}` = **{float(v):.4f}**" for k, v in w_map.items())
            st.caption(f"Trọng số Ensemble đã xác thực: {w_text}")

    # Nhóm 4 — Database Health
    with st.container(border=True):
        st.markdown(
            f"**Nhóm 4 — Database Health (`data/drought_app.db`)** &nbsp; {_status_badge_html(db_health['status'])}",
            unsafe_allow_html=True,
        )
        db_checks_df = pd.DataFrame(
            [
                {"Hạng mục kiểm tra": "Tệp SQLite tồn tại", "Kết quả": "Có" if db_health["exists"] else "Không"},
                {"Hạng mục kiểm tra": "Kết nối SQLite", "Kết quả": "Thành công" if db_health["connectable"] else "Thất bại"},
                {"Hạng mục kiểm tra": "Schema bảng users", "Kết quả": "Hợp lệ" if db_health["users_schema_valid"] else "Không hợp lệ"},
                {"Hạng mục kiểm tra": "Schema bảng forecast_logs", "Kết quả": "Hợp lệ" if db_health["forecast_logs_schema_valid"] else "Không hợp lệ"},
                {"Hạng mục kiểm tra": "Kiểm thử đọc/ghi (Rollback an toàn)", "Kết quả": "Hoạt động" if db_health["read_write_ok"] else "Cảnh báo"},
                {"Hạng mục kiểm tra": "Dung lượng / Cập nhật", "Kết quả": f"{db_health['size_human']} · {db_health['updated_at']}"},
                {"Hạng mục kiểm tra": "Số lượng tài khoản / Nhật ký / Audit", "Kết quả": f"{db_health['users_count']} users · {db_health['forecast_logs_count']} forecast logs · {db_health['audit_logs_count']} audit logs"},
                {"Hạng mục kiểm tra": "Journal mode / SQLite", "Kết quả": f"{db_health['journal_mode']} · SQLite {db_health['sqlite_version']}"},
            ]
        )
        st.dataframe(
            db_checks_df,
            width="stretch",
            hide_index=True,
            alt="Bảng kiểm tra sức khỏe cơ sở dữ liệu SQLite",
        )


# ------------------------------------------------------------------------------
# TAB 2: USER MANAGEMENT & RBAC
# ------------------------------------------------------------------------------
with tab_users:
    all_users_df = db.list_users(actor_username=current_username, sort_desc=True)
    role_counts = all_users_df["role"].value_counts().to_dict() if not all_users_df.empty else {}

    u1, u2, u3, u4 = st.columns(4)
    with u1:
        render_kpi_card(
            label="Tổng tài khoản",
            value=str(len(all_users_df)),
            delta="Bảng users",
            help_text="Không hiển thị password_hash",
            accent_color=PALETTE["primary"],
        )
    with u2:
        render_kpi_card(
            label="Quản trị viên (admin)",
            value=str(int(role_counts.get("admin", 0))),
            delta="Toàn quyền hệ thống",
            help_text="Bảo vệ admin cuối cùng",
            accent_color="#9d174d",
        )
    with u3:
        render_kpi_card(
            label="Chuyên viên (specialist)",
            value=str(int(role_counts.get("specialist", 0))),
            delta="Dự báo & kịch bản",
            help_text="Quyền chuyên môn thủy văn",
            accent_color=PALETTE["primary"],
        )
    with u4:
        render_kpi_card(
            label="Khách / Nông dân (guest)",
            value=str(int(role_counts.get("guest", 0))),
            delta="Giám sát công khai",
            help_text="Không có quyền quản trị",
            accent_color="#16a34a",
        )

    st.markdown("<div style='margin-top:0.85rem;'></div>", unsafe_allow_html=True)

    # Danh sách tài khoản có tìm kiếm, lọc theo role, sắp xếp theo thời gian tạo
    with st.container(border=True):
        st.markdown("**Danh sách tài khoản người dùng**")
        f_col1, f_col2, f_col3 = st.columns([2.2, 1.4, 1.4], vertical_alignment="bottom")
        with f_col1:
            user_search = st.text_input(
                "Tìm kiếm tài khoản",
                placeholder="Nhập username, họ tên hoặc đơn vị...",
                key="p4_user_search",
            )
        with f_col2:
            role_filter_opt = st.selectbox(
                "Lọc theo vai trò",
                options=["Tất cả", "admin", "specialist", "guest"],
                format_func=lambda r: "Tất cả vai trò" if r == "Tất cả" else f"{ROLE_LABELS[r]} ({r})",
                key="p4_user_role_filter",
            )
        with f_col3:
            sort_order = st.selectbox(
                "Sắp xếp thời gian tạo",
                options=["Mới nhất trước", "Cũ nhất trước"],
                key="p4_user_sort_order",
            )

        filtered_users_df = db.list_users(
            actor_username=current_username,
            search=user_search,
            role_filter=None if role_filter_opt == "Tất cả" else role_filter_opt,
            sort_desc=(sort_order == "Mới nhất trước"),
        )

        # Đảm bảo tuyệt đối chỉ hiển thị 6 trường cho phép + nhãn vai trò
        safe_user_cols = ["id", "username", "full_name", "role", "role_label", "organization", "created_at"]
        display_users_df = filtered_users_df[safe_user_cols].rename(
            columns={
                "id": "ID",
                "username": "Tên đăng nhập",
                "full_name": "Họ và tên",
                "role": "Mã vai trò",
                "role_label": "Vai trò hiển thị",
                "organization": "Đơn vị công tác",
                "created_at": "Thời gian tạo",
            }
        )
        st.dataframe(
            display_users_df,
            width="stretch",
            hide_index=True,
            alt="Danh sách tài khoản người dùng trong hệ thống RBAC",
        )
        st.caption(f"Hiển thị **{len(display_users_df)}** / **{len(all_users_df)}** tài khoản.")

    st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)

    # Hai cột: Tạo tài khoản mới | Quản lý phân quyền & Xóa tài khoản
    um_left, um_right = st.columns([1.05, 0.95], gap="medium")

    with um_left:
        with st.container(border=True):
            st.markdown("**TẠO TÀI KHOẢN NGƯỜI DÙNG**")
            st.caption(
                "Mật khẩu được băm bằng PBKDF2-HMAC-SHA256 (120,000 vòng lặp). "
                "Yêu cầu tối thiểu 8 ký tự gồm cả chữ cái và chữ số."
            )
            with st.form("p4_create_user_form", clear_on_submit=True):
                new_username = st.text_input("Tên đăng nhập *", placeholder="vd: chuyenvien_cantho")
                new_full_name = st.text_input("Họ và tên *", placeholder="vd: Nguyễn Văn A")
                new_org = st.text_input("Đơn vị công tác", placeholder="vd: Chi cục Thủy lợi Cần Thơ")
                new_role = st.selectbox(
                    "Vai trò *",
                    options=["guest", "specialist", "admin"],
                    format_func=lambda r: f"{ROLE_LABELS[r]} ({r})",
                )
                new_pw = st.text_input("Mật khẩu *", type="password")
                new_pw_confirm = st.text_input("Xác nhận mật khẩu *", type="password")
                create_submitted = st.form_submit_button(
                    "Tạo tài khoản mới",
                    type="primary",
                    icon=":material/person_add:",
                    width="stretch",
                )

            if create_submitted:
                if new_pw != new_pw_confirm:
                    st.error("Mật khẩu xác nhận không khớp. Vui lòng kiểm tra lại.")
                else:
                    ok, msg = db.create_user(
                        username=new_username,
                        full_name=new_full_name,
                        password=new_pw,
                        role=new_role,
                        organization=new_org,
                        actor_username=current_username,
                    )
                    if ok:
                        st.session_state["p4_user_flash"] = ("success", msg)
                        st.rerun()
                    else:
                        st.error(msg)

    with um_right:
        if "p4_user_flash" in st.session_state:
            lvl, flash_msg = st.session_state.pop("p4_user_flash")
            if lvl == "success":
                st.success(flash_msg, icon=":material/check_circle:")
            else:
                st.error(flash_msg, icon=":material/error:")

        # QUẢN LÝ PHÂN QUYỀN
        with st.container(border=True):
            st.markdown("**QUẢN LÝ PHÂN QUYỀN**")
            if all_users_df.empty:
                st.info("Chưa có tài khoản nào trong cơ sở dữ liệu.")
            else:
                user_records = all_users_df.to_dict(orient="records")
                user_options = {
                    int(r["id"]): f"#{r['id']} · @{r['username']} — {r['full_name']} ({r['role']})"
                    for r in user_records
                }
                user_by_id = {int(r["id"]): r for r in user_records}

                selected_role_uid = st.selectbox(
                    "Chọn tài khoản cần đổi vai trò",
                    options=list(user_options.keys()),
                    format_func=lambda uid: user_options[uid],
                    key="p4_role_target_uid",
                )
                target_u = user_by_id[selected_role_uid]
                st.markdown(
                    f"<div style='font-size:0.83rem; color:#334155; margin-bottom:0.5rem;'>"
                    f"<b>Đơn vị:</b> {html.escape(str(target_u['organization'] or '—'))} · "
                    f"<b>Vai trò hiện tại:</b> {_role_badge_html(str(target_u['role']))}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                target_new_role = st.selectbox(
                    "Vai trò mới",
                    options=["guest", "specialist", "admin"],
                    index=["guest", "specialist", "admin"].index(str(target_u["role"])),
                    format_func=lambda r: f"{ROLE_LABELS[r]} ({r})",
                    key="p4_role_new_val",
                )
                confirm_role_change = st.checkbox(
                    f"Xác nhận thay đổi vai trò cho tài khoản @{target_u['username']}",
                    key="p4_confirm_role_change",
                )
                if st.button(
                    "Cập nhật vai trò",
                    key="p4_update_role_btn",
                    type="primary",
                    icon=":material/security:",
                    width="stretch",
                    disabled=not confirm_role_change,
                ):
                    ok, msg = db.update_user_role(
                        user_id=selected_role_uid,
                        new_role=target_new_role,
                        actor_username=current_username,
                    )
                    if ok:
                        st.session_state["p4_user_flash"] = ("success", msg)
                        st.rerun()
                    else:
                        st.error(msg)

        # XÓA TÀI KHOẢN
        with st.container(border=True):
            st.markdown("**XÓA TÀI KHOẢN NGƯỜI DÙNG**")
            if all_users_df.empty:
                st.info("Không có tài khoản để xóa.")
            else:
                selected_del_uid = st.selectbox(
                    "Chọn tài khoản cần xóa",
                    options=list(user_options.keys()),
                    format_func=lambda uid: user_options[uid],
                    key="p4_del_target_uid",
                )
                del_u = user_by_id[selected_del_uid]
                st.warning(
                    f"Tài khoản sẽ bị xóa: **@{del_u['username']}** — {del_u['full_name']} "
                    f"(Vai trò: `{del_u['role']}`). Toàn bộ lịch sử `forecast_logs` liên quan vẫn được bảo toàn.",
                    icon=":material/warning:",
                )
                confirm_del_user = st.checkbox(
                    f"Tôi xác nhận xóa vĩnh viễn tài khoản @{del_u['username']}",
                    key="p4_confirm_del_user",
                )
                if st.button(
                    "Xóa tài khoản đã chọn",
                    key="p4_delete_user_btn",
                    icon=":material/delete:",
                    width="stretch",
                    disabled=not confirm_del_user,
                ):
                    ok, msg = db.delete_user(
                        user_id=selected_del_uid,
                        actor_username=current_username,
                    )
                    if ok:
                        st.session_state["p4_user_flash"] = ("success", msg)
                        st.rerun()
                    else:
                        st.error(msg)


# ------------------------------------------------------------------------------
# TAB 3: FARMER SUBSCRIPTIONS MANAGEMENT (`farmer_subscriptions`)
# ------------------------------------------------------------------------------
with tab_farmers:
    if "p4_farmer_flash" in st.session_state:
        lvl, flash_msg = st.session_state.pop("p4_farmer_flash")
        if lvl == "success":
            st.success(flash_msg, icon=":material/check_circle:")
        else:
            st.error(flash_msg, icon=":material/error:")

    all_fsubs = db.get_farmer_subscriptions(limit=None, actor_username=current_username)
    st.subheader("Danh sách Nông dân Đăng ký Nhận Cảnh báo Hạn hán")

    fs1, fs2, fs3 = st.columns(3)
    with fs1:
        render_kpi_card(
            label="Tổng hồ sơ đăng ký",
            value=str(len(all_fsubs)),
            delta="Bảng farmer_subscriptions",
            help_text="Đăng ký trực tiếp từ Trang chủ",
            accent_color=PALETTE["primary"],
        )
    with fs2:
        prov_covered = int(all_fsubs["province"].nunique()) if not all_fsubs.empty else 0
        render_kpi_card(
            label="Số tỉnh có nông hộ đăng ký",
            value=f"{prov_covered} / 13 tỉnh",
            delta="Độ phủ địa bàn",
            help_text="Đồng bằng Sông Cửu Long",
            accent_color=PALETTE["teal"],
        )
    with fs3:
        top_ftype = str(all_fsubs["farming_type"].mode().iloc[0]) if not all_fsubs.empty else "—"
        render_kpi_card(
            label="Loại hình phổ biến nhất",
            value=top_ftype,
            delta="Theo hồ sơ hiện có",
            help_text="Lúa · Cây ăn trái · Thủy sản · Hoa màu",
            accent_color="#16a34a",
        )

    st.markdown("<div style='margin-top:0.85rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        ff1, ff2, ff3 = st.columns([1.4, 1.4, 1.8], vertical_alignment="bottom")
        prov_opts = ["Tất cả"] + sorted(all_fsubs["province"].dropna().unique().tolist()) if not all_fsubs.empty else ["Tất cả"]
        ftype_opts = ["Tất cả"] + sorted(all_fsubs["farming_type"].dropna().unique().tolist()) if not all_fsubs.empty else ["Tất cả"]
        with ff1:
            f_prov_filter = st.selectbox("Lọc theo Tỉnh / TP", options=prov_opts, key="p4_fsub_prov")
        with ff2:
            f_type_filter = st.selectbox("Lọc theo Loại hình canh tác", options=ftype_opts, key="p4_fsub_type")
        with ff3:
            f_search = st.text_input("Tìm kiếm nông hộ / kênh liên hệ", key="p4_fsub_search")

        filtered_fsubs = db.get_farmer_subscriptions(
            province=None if f_prov_filter == "Tất cả" else f_prov_filter,
            farming_type=None if f_type_filter == "Tất cả" else f_type_filter,
            search_text=f_search,
            limit=500,
            actor_username=current_username,
        )

        f_bar_l, f_bar_r = st.columns([2.8, 1.4], vertical_alignment="center")
        with f_bar_l:
            st.caption(f"Hiển thị **{len(filtered_fsubs)}** / **{len(all_fsubs)}** hồ sơ đăng ký nhận cảnh báo.")
        with f_bar_r:
            st.download_button(
                label="Xuất danh sách Nông hộ (.csv)",
                data=_export_logs_to_csv_bytes(filtered_fsubs),
                file_name=f"droughtlens_farmer_subscriptions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                disabled=filtered_fsubs.empty,
                key="p4_export_fsubs_btn",
            )

        if filtered_fsubs.empty:
            st.info("Chưa có hồ sơ nông dân đăng ký nhận cảnh báo phù hợp với bộ lọc.")
        else:
            st.dataframe(
                filtered_fsubs.rename(
                    columns={
                        "id": "ID",
                        "farmer_name": "Tên / Biệt danh",
                        "province": "Tỉnh / TP",
                        "farming_type": "Loại hình canh tác",
                        "contact_channel": "Kênh nhận tin",
                        "notes": "Liên hệ / Ghi chú",
                        "username": "Tài khoản gắn kết",
                        "status": "Trạng thái",
                        "created_at": "Thời gian đăng ký",
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="Danh sách nông dân đã đăng ký nhận bản tin cảnh báo hạn hán",
            )

            with st.expander("Xóa một hồ sơ đăng ký cảnh báo", expanded=False):
                fsub_opts = {
                    int(r["id"]): f"#{int(r['id'])} · {r['farmer_name']} ({r['province']} · {r['farming_type']})"
                    for r in filtered_fsubs.to_dict(orient="records")
                }
                del_fsub_id = st.selectbox(
                    "Chọn hồ sơ cần xóa",
                    options=list(fsub_opts.keys()),
                    format_func=lambda sid: fsub_opts[sid],
                    key="p4_del_fsub_id",
                )
                chk_del_fsub = st.checkbox(
                    f"Xác nhận xóa hồ sơ đăng ký #{del_fsub_id}",
                    key="p4_confirm_del_fsub",
                )
                if st.button(
                    "Xóa hồ sơ đã chọn",
                    key="p4_del_fsub_btn",
                    icon=":material/delete:",
                    disabled=not chk_del_fsub,
                ):
                    ok_df, msg_df = db.delete_farmer_subscription(del_fsub_id, actor_username=current_username)
                    if ok_df:
                        st.session_state["p4_farmer_flash"] = ("success", msg_df)
                        st.rerun()
                    else:
                        st.error(msg_df)


# ------------------------------------------------------------------------------
# TAB 4: FORECAST LOGS & AUDIT MANAGEMENT
# ------------------------------------------------------------------------------
with tab_logs:
    if "p4_logs_flash" in st.session_state:
        lvl, flash_msg = st.session_state.pop("p4_logs_flash")
        if lvl == "success":
            st.success(flash_msg, icon=":material/check_circle:")
        else:
            st.error(flash_msg, icon=":material/error:")

    distinct_meta = db.get_distinct_log_filters(actor_username=current_username)
    model_opts = ["Tất cả"] + distinct_meta["models"]
    user_opts = ["Tất cả"] + distinct_meta["usernames"]
    role_opts = ["Tất cả", "guest", "specialist", "admin"]

    with st.container(border=True):
        st.markdown("**Bộ lọc nhật ký dự báo kịch bản (`forecast_logs`)**")
        lf1, lf2, lf3 = st.columns(3)
        with lf1:
            sel_model = st.selectbox("Mô hình", options=model_opts, key="p4_log_model")
        with lf2:
            sel_role = st.selectbox(
                "Vai trò người chạy",
                options=role_opts,
                format_func=lambda r: "Tất cả" if r == "Tất cả" else f"{ROLE_LABELS[r]} ({r})",
                key="p4_log_role",
            )
        with lf3:
            sel_uname = st.selectbox("Tên người dùng", options=user_opts, key="p4_log_user")

        lf4, lf5, lf6 = st.columns([1.2, 1.2, 2.0])
        with lf4:
            use_date_filter = st.checkbox("Lọc theo khoảng ngày", value=False, key="p4_log_use_date")
        with lf5:
            if use_date_filter:
                date_range = st.date_input(
                    "Khoảng ngày tạo",
                    value=(datetime(2025, 1, 1).date(), datetime.now().date()),
                    key="p4_log_date_range",
                )
            else:
                date_range = None
        with lf6:
            log_search = st.text_input(
                "Tìm kiếm nhanh",
                placeholder="Từ khóa trong ghi chú, tháng gốc, mô hình...",
                key="p4_log_search",
            )

    date_from_str: str | None = None
    date_to_str: str | None = None
    if use_date_filter and isinstance(date_range, tuple) and len(date_range) == 2:
        date_from_str = date_range[0].strftime("%Y-%m-%d")
        date_to_str = date_range[1].strftime("%Y-%m-%d")

    filtered_logs_df = db.get_forecast_logs(
        limit=None,
        username=None if sel_uname == "Tất cả" else sel_uname,
        role=None if sel_role == "Tất cả" else sel_role,
        model_name=None if sel_model == "Tất cả" else sel_model,
        date_from=date_from_str,
        date_to=date_to_str,
        search_text=log_search,
        actor_username=current_username,
    )

    total_filtered = len(filtered_logs_df)
    bar_l, bar_m, bar_r = st.columns([2.2, 1.3, 1.5], vertical_alignment="bottom")
    with bar_l:
        st.caption(f"Tìm thấy **{total_filtered}** bản ghi phù hợp với bộ lọc hiện tại.")
    with bar_m:
        page_size = st.selectbox("Số dòng / trang", options=[10, 25, 50], index=0, key="p4_log_page_size")
    with bar_r:
        export_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="EXPORT FORECAST LOGS",
            data=_export_logs_to_csv_bytes(filtered_logs_df),
            file_name=f"droughtlens_forecast_logs_{export_ts}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
            disabled=filtered_logs_df.empty,
            key="p4_export_logs_btn",
        )

    if filtered_logs_df.empty:
        st.info("Không có bản ghi nhật ký dự báo nào khớp với bộ lọc hiện tại.")
    else:
        total_pages = max(1, math.ceil(total_filtered / page_size))
        pg_c1, pg_c2 = st.columns([1.2, 3.8], vertical_alignment="center")
        with pg_c1:
            current_page = int(
                st.number_input(
                    f"Trang (1–{total_pages})",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                    step=1,
                    key="p4_log_page_num",
                )
            )
        with pg_c2:
            start_idx = (current_page - 1) * page_size
            end_idx = min(start_idx + page_size, total_filtered)
            st.caption(f"Đang hiển thị bản ghi {start_idx + 1}–{end_idx} / {total_filtered}.")

        page_df = filtered_logs_df.iloc[start_idx:end_idx].copy()
        display_logs = page_df.rename(
            columns={
                "id": "Log ID",
                "username": "Người chạy",
                "role": "Vai trò",
                "model_name": "Mô hình",
                "base_month": "Tháng gốc",
                "upstream_rain_delta": "Mưa TN (%)",
                "enso_oni_input": "ENSO ONI",
                "avg_pred_spei": "SPEI-3m TB",
                "drought_provinces_count": "Số tỉnh hạn",
                "notes": "Ghi chú kịch bản",
                "created_at": "Thời gian chạy",
            }
        )
        st.dataframe(
            display_logs,
            width="stretch",
            hide_index=True,
            alt="Bảng nhật ký các phiên chạy dự báo kịch bản từ Trang 2",
            column_config={
                "Mưa TN (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "ENSO ONI": st.column_config.NumberColumn(format="%+.2f"),
                "SPEI-3m TB": st.column_config.NumberColumn(format="%+.2f"),
            },
        )

        # Xem chi tiết 1 bản ghi
        with st.expander("Xem chi tiết một bản ghi nhật ký", expanded=False):
            inspect_ids = filtered_logs_df["id"].astype(int).tolist()
            selected_inspect_id = st.selectbox(
                "Chọn Log ID cần xem chi tiết",
                options=inspect_ids,
                key="p4_inspect_log_id",
            )
            row_detail = filtered_logs_df[filtered_logs_df["id"] == selected_inspect_id].iloc[0]
            st.json(
                {
                    "id": int(row_detail["id"]),
                    "created_at": str(row_detail["created_at"]),
                    "username": str(row_detail["username"]),
                    "role": str(row_detail["role"]),
                    "model_name": str(row_detail["model_name"]),
                    "base_month": str(row_detail["base_month"]),
                    "upstream_rain_delta_pct": float(row_detail["upstream_rain_delta"]),
                    "enso_oni_input": None if pd.isna(row_detail["enso_oni_input"]) else float(row_detail["enso_oni_input"]),
                    "avg_pred_spei": float(row_detail["avg_pred_spei"]),
                    "drought_provinces_count": int(row_detail["drought_provinces_count"]),
                    "notes": str(row_detail["notes"] or ""),
                }
            )

    # Quản trị xóa nhật ký (1 bản ghi & Dọn toàn bộ)
    st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)
    del_l, del_r = st.columns(2, gap="medium")

    with del_l:
        with st.container(border=True):
            st.markdown("**Xóa một bản ghi nhật ký**")
            all_logs_for_del = db.get_forecast_logs(limit=500, actor_username=current_username)
            if all_logs_for_del.empty:
                st.info("Bảng `forecast_logs` hiện đang trống.")
            else:
                del_log_opts = {
                    int(r["id"]): f"#{int(r['id'])} · {r['created_at']} · @{r['username']} · {r['model_name']} ({r['base_month']})"
                    for r in all_logs_for_del.to_dict(orient="records")
                }
                del_log_id = st.selectbox(
                    "Chọn Log ID cần xóa",
                    options=list(del_log_opts.keys()),
                    format_func=lambda lid: del_log_opts[lid],
                    key="p4_del_single_log_id",
                )
                confirm_del_single = st.checkbox(
                    f"Xác nhận xóa bản ghi nhật ký #{del_log_id}",
                    key="p4_confirm_del_single_log",
                )
                if st.button(
                    "Xóa bản ghi đã chọn",
                    key="p4_del_single_log_btn",
                    icon=":material/delete:",
                    width="stretch",
                    disabled=not confirm_del_single,
                ):
                    ok, msg = db.delete_forecast_log(log_id=del_log_id, actor_username=current_username)
                    if ok:
                        st.session_state["p4_logs_flash"] = ("success", msg)
                        st.rerun()
                    else:
                        st.error(msg)

    with del_r:
        with st.container(border=True):
            st.markdown("**Dọn toàn bộ nhật ký dự báo**")
            total_logs_in_db = db.get_system_summary()["forecast_logs_count"]
            st.warning(
                f"Thao tác này sẽ xóa toàn bộ **{total_logs_in_db}** bản ghi trong `forecast_logs` "
                "và ghi nhận sự kiện vào bảng kiểm toán `admin_audit_logs`.",
                icon=":material/warning:",
            )
            confirm_phrase = st.text_input(
                "Nhập chính xác `XOA TOAN BO` để xác nhận",
                key="p4_clear_logs_phrase",
            )
            confirm_clear_chk = st.checkbox(
                "Tôi hiểu hành động này không thể hoàn tác",
                key="p4_clear_logs_chk",
            )
            can_clear = (
                total_logs_in_db > 0
                and confirm_clear_chk
                and confirm_phrase.strip().upper() == "XOA TOAN BO"
            )
            if st.button(
                "Dọn toàn bộ nhật ký",
                key="p4_clear_all_logs_btn",
                icon=":material/delete_sweep:",
                width="stretch",
                disabled=not can_clear,
            ):
                ok, msg, _ = db.clear_forecast_logs(actor_username=current_username)
                if ok:
                    st.session_state["p4_logs_flash"] = ("success", msg)
                    st.rerun()
                else:
                    st.error(msg)

    # Nhật ký Kiểm toán Quản trị (`admin_audit_logs`)
    st.markdown("<div style='margin-top:0.6rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Nhật ký Kiểm toán Thao tác Quản trị (`admin_audit_logs`)**")
        audit_df = db.get_audit_logs(limit=100, actor_username=current_username)
        if audit_df.empty:
            st.info("Chưa có sự kiện kiểm toán quản trị nào được ghi nhận.")
        else:
            st.dataframe(
                audit_df.rename(
                    columns={
                        "id": "Audit ID",
                        "created_at": "Thời gian",
                        "actor_username": "Người thực hiện",
                        "actor_role": "Vai trò",
                        "action": "Hành động",
                        "target": "Đối tượng",
                        "status": "Trạng thái",
                        "details": "Chi tiết",
                    }
                ),
                width="stretch",
                hide_index=True,
                alt="Bảng nhật ký kiểm toán các thao tác quản trị hệ thống",
            )


# ------------------------------------------------------------------------------
# TAB 4: SYSTEM INFORMATION & MAINTENANCE
# ------------------------------------------------------------------------------
with tab_sysinfo:
    sys_summary = db.get_system_summary()
    sys_health = _cached_health_report(
        str(PROJECT_ROOT),
        str(db.db_path),
        int(st.session_state["p4_health_nonce"]),
    )

    info_left, info_right = st.columns([1.25, 1.0], gap="medium")
    with info_left:
        with st.container(border=True):
            st.markdown("**Thông tin Môi trường & Cấu hình Hệ thống**")
            sys_rows = [
                {"Thuộc tính": "Tên ứng dụng", "Giá trị": "DroughtLens ĐBSCL"},
                {"Thuộc tính": "Phiên bản ứng dụng", "Giá trị": APP_VERSION},
                {"Thuộc tính": "Python version", "Giá trị": sys.version.split()[0]},
                {"Thuộc tính": "Streamlit version", "Giá trị": st.__version__},
                {"Thuộc tính": "SQLite version", "Giá trị": sqlite3.sqlite_version},
                {"Thuộc tính": "Database path", "Giá trị": str(db.db_path)},
                {"Thuộc tính": "Model directory", "Giá trị": str(MODEL_DIR)},
                {"Thuộc tính": "Data directory", "Giá trị": str(DATA_DIR)},
                {"Thuộc tính": "Chế độ Demo (DROUGHTLENS_DEMO_MODE)", "Giá trị": "Bật (Demo/Dev)" if demo_enabled else "Tắt (Production)"},
                {"Thuộc tính": "Thời gian hệ thống", "Giá trị": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
                {"Thuộc tính": "Số tài khoản người dùng", "Giá trị": str(sys_summary["users_count"])},
                {"Thuộc tính": "Tổng số Forecast Logs", "Giá trị": str(sys_summary["forecast_logs_count"])},
                {"Thuộc tính": "Tổng số Admin Audit Logs", "Giá trị": str(sys_summary["audit_logs_count"])},
            ]
            st.dataframe(
                pd.DataFrame(sys_rows),
                width="stretch",
                hide_index=True,
                alt="Bảng thông tin cấu hình và phiên bản hệ thống DroughtLens ĐBSCL",
            )

    with info_right:
        with st.container(border=True):
            st.markdown("**Tổng quan Trạng thái Các Phân hệ**")
            silver_ok = all(s["status"] == "Ready" for s in sys_health["silver"])
            models_ok = all(m["status"] == "Ready" for m in sys_health["models"])
            subsystems = [
                ("Application", "Ready", f"Streamlit {st.__version__} · Multipage (4 trang)"),
                ("Database", sys_health["database"]["status"], sys_health["database"]["message"]),
                ("Gold Data", sys_health["gold"]["status"], sys_health["gold"]["schema_status"]),
                ("Silver Data", "Ready" if silver_ok else "Warning", f"{len(sys_health['silver'])} dataset tầng Silver"),
                ("Model Artifacts", "Ready" if models_ok else "Warning", f"{len(sys_health['models'])} tệp trong basin_aware_v2/"),
            ]
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Phân hệ": name, "Trạng thái": st_val, "Ghi chú": note}
                        for name, st_val, note in subsystems
                    ]
                ),
                width="stretch",
                hide_index=True,
                alt="Bảng tổng quan trạng thái năm phân hệ cốt lõi",
            )
            st.caption(
                "Chính sách bảo trì an toàn: hệ thống không cung cấp nút xóa/reset toàn bộ CSDL "
                "trên giao diện web khi chưa có quy trình sao lưu ngoại tuyến."
            )
