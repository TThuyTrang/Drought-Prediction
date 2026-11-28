"""Thanh bên (Sidebar) gồm thương hiệu, thẻ người dùng, chuyển nhanh vai trò Demo và đăng nhập chuẩn."""

from __future__ import annotations

import html
import importlib
from typing import Any

import streamlit as st

from drought_prediction.database import db_manager as _db_mod

if not hasattr(_db_mod, "is_demo_mode"):
    _db_mod = importlib.reload(_db_mod)

DatabaseManager = _db_mod.DatabaseManager
ROLE_BADGE_STYLES = _db_mod.ROLE_BADGE_STYLES
ROLE_LABELS = _db_mod.ROLE_LABELS
is_demo_mode = _db_mod.is_demo_mode

DEMO_ROLE_BUTTONS: list[tuple[str, str, str]] = [
    ("guest", "🌾 Khách / Nông dân", "nongdan_dbscl"),
    ("specialist", "🌊 Chuyên viên Thủy văn", "chuyenvien_kttv"),
    ("admin", "🛡️ Quản trị viên", "admin_droughtlens"),
]


def ensure_session_user(db: DatabaseManager) -> dict[str, Any]:
    """Đảm bảo `st.session_state['current_user']` luôn có giá trị hợp lệ (mặc định: Khách/Nông dân)."""
    if "current_user" not in st.session_state or not st.session_state["current_user"]:
        default_user = db.get_user_by_role("guest") or {
            "id": 0,
            "username": "nongdan_dbscl",
            "full_name": "Nguyễn Văn Minh",
            "role": "guest",
            "role_label": ROLE_LABELS["guest"],
            "organization": "HTX Nông nghiệp Tân Thạnh, Sóc Trăng",
        }
        st.session_state["current_user"] = default_user
    return st.session_state["current_user"]


def _switch_demo_role(db: DatabaseManager, target_role: str, fallback_uname: str) -> None:
    """Callback chuyển nhanh vai trò Demo có kiểm soát qua dịch vụ xác thực CSDL."""
    if not is_demo_mode():
        st.session_state["auth_notice"] = "Chế độ chuyển vai trò Demo đang tắt."
        return
    actor_uname = str(st.session_state.get("current_user", {}).get("username", "demo_session"))
    switched, msg = db.demo_switch_to_user(
        target_username=fallback_uname,
        actor_username=actor_uname,
    )
    if switched is None:
        fallback_user = db.get_user_by_role(target_role)
        if fallback_user:
            switched, msg = db.demo_switch_to_user(
                target_username=str(fallback_user["username"]),
                actor_username=actor_uname,
            )
    if switched:
        st.session_state["current_user"] = switched
        st.session_state["auth_notice"] = msg
    else:
        st.session_state["auth_notice"] = msg


def render_sidebar(db: DatabaseManager) -> dict[str, Any]:
    """Hiển thị thanh bên thống nhất trên toàn bộ 4 trang của DroughtLens ĐBSCL."""
    user = ensure_session_user(db)
    role = user.get("role", "guest")
    role_label = ROLE_LABELS.get(role, role)
    badge = ROLE_BADGE_STYLES.get(role, ROLE_BADGE_STYLES["guest"])

    with st.sidebar:
        # 1. Logo & tên hệ thống
        st.markdown(
            """
            <div class="dl-brand-box">
                <div class="dl-brand-title">💧 DroughtLens ĐBSCL</div>
                <p class="dl-brand-sub">Giám sát & Dự báo Hạn hán Lưu vực Mê Kông · Basin-Aware v2</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Thẻ thông tin người dùng hiện tại
        safe_name = html.escape(str(user.get("full_name", "Người dùng")))
        safe_uname = html.escape(str(user.get("username", "guest")))
        safe_org = html.escape(str(user.get("organization", "Đồng bằng sông Cửu Long")))
        safe_role = html.escape(str(role_label))

        st.markdown(
            f"""
            <div class="dl-user-card">
                <div class="dl-user-name">{safe_name}</div>
                <div class="dl-user-org">@{safe_uname} · {safe_org}</div>
                <span class="dl-role-pill"
                      style="background:{badge['bg']}; color:{badge['color']}; border:1px solid {badge['border']};">
                    {safe_role}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Hiển thị nhanh hồ sơ nông hộ nếu người dùng đã chọn vùng/canh tác trên Trang chủ
        farmer_prof = st.session_state.get("farmer_profile")
        if isinstance(farmer_prof, dict) and farmer_prof.get("province"):
            st.caption(
                f"🌾 Hồ sơ theo dõi: **{farmer_prof['province']}** · {farmer_prof.get('farming_type', 'Lúa')}"
            )

        # 3. Khu vực Chuyển nhanh vai trò (Demo) — chỉ hiển thị khi DEMO_MODE bật
        if is_demo_mode():
            st.markdown('<div class="dl-section-label">Chuyển nhanh vai trò (Demo)</div>', unsafe_allow_html=True)
            for target_role, btn_label, fallback_uname in DEMO_ROLE_BUTTONS:
                is_active = role == target_role
                st.button(
                    btn_label,
                    key=f"demo_switch_{target_role}",
                    width="stretch",
                    type="primary" if is_active else "secondary",
                    on_click=_switch_demo_role,
                    args=(db, target_role, fallback_uname),
                )

        if st.session_state.get("auth_notice"):
            st.caption(f"✓ {st.session_state.pop('auth_notice')}")

        # 4. Form đăng nhập & đăng ký tài khoản
        st.markdown('<div class="dl-section-label">Tài khoản & Đăng ký</div>', unsafe_allow_html=True)
        with st.expander("🔐 Đăng nhập / Đăng ký tài khoản", expanded=False):
            tab_login, tab_reg = st.tabs(["Đăng nhập", "Đăng ký"])
            with tab_login:
                with st.form("sidebar_standard_login", clear_on_submit=False):
                    username_in = st.text_input(
                        "Tên đăng nhập",
                        placeholder="VD: chuyenvien_kttv",
                    )
                    password_in = st.text_input(
                        "Mật khẩu",
                        type="password",
                        placeholder="Nhập mật khẩu...",
                    )
                    submitted = st.form_submit_button("Đăng nhập", width="stretch", type="primary")

                if submitted:
                    auth_user = db.authenticate_user(username_in, password_in)
                    if auth_user is not None:
                        st.session_state["current_user"] = auth_user
                        st.session_state["auth_notice"] = (
                            f"Đăng nhập thành công: {auth_user['full_name']} ({auth_user['role_label']})."
                        )
                        st.rerun()
                    else:
                        st.error("Sai tên đăng nhập hoặc mật khẩu. Vui lòng thử lại.")

                if is_demo_mode():
                    st.caption(
                        "Chế độ Demo đang bật: bạn có thể dùng nút chuyển nhanh vai trò ở trên "
                        "hoặc đăng nhập tài khoản đã cấp trong CSDL."
                    )

            with tab_reg:
                with st.form("sidebar_farmer_register", clear_on_submit=True):
                    reg_uname = st.text_input("Tên đăng nhập *", placeholder="vd: nongdan_bentre")
                    reg_fname = st.text_input("Họ và tên *", placeholder="vd: Nguyễn Văn Ba")
                    reg_org = st.text_input("Địa phương / HTX", placeholder="vd: Huyện Ba Tri, Bến Tre")
                    reg_pw = st.text_input("Mật khẩu * (≥8 ký tự, chữ & số)", type="password")
                    reg_pw2 = st.text_input("Xác nhận mật khẩu *", type="password")
                    reg_submit = st.form_submit_button("Tạo tài khoản Nông dân", width="stretch")

                if reg_submit:
                    if reg_pw != reg_pw2:
                        st.error("Mật khẩu xác nhận không khớp.")
                    else:
                        ok, msg, created = db.register_public_account(
                            username=reg_uname,
                            full_name=reg_fname,
                            password=reg_pw,
                            organization=reg_org,
                        )
                        if ok and created:
                            st.session_state["current_user"] = created
                            st.session_state["auth_notice"] = msg
                            st.rerun()
                        else:
                            st.error(msg)

        st.divider()
        st.caption("📡 Dữ liệu ERA5-Land & Thượng nguồn Mê Kông (2000–2025) · 29 đặc trưng · 326 ô lưới")

    return st.session_state["current_user"]
