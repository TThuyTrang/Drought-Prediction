"""Kiểm thử toàn diện Trang 4 (Admin, RBAC, DB Security, Health Monitor) và tích hợp 4 trang."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from drought_prediction.analytics.home_data import (
    build_upstream_enso_narrative,
    get_all_13_provinces_grid_data,
    get_province_recent_trend,
    get_province_snapshot,
    load_province_monthly_summary,
)
from drought_prediction.analytics.recommendations import (
    ALL_MEKONG_PROVINCES,
    FARMING_TYPES,
    get_farmer_advisory,
)
from drought_prediction.analytics.vietnam_calendar_news import (
    FALLBACK_MEKONG_NEWS,
    extract_rss_image_url,
    fetch_mekong_weather_news,
    get_vietnam_calendar_info,
    solar_to_lunar_vn,
)
from drought_prediction.database.db_manager import (
    DatabaseManager,
    hash_password,
    verify_password,
)
from drought_prediction.system_health import (
    check_database_health,
    check_model_artifacts,
    inspect_parquet_metadata,
    run_full_health_check,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROD_DB_PATH = PROJECT_ROOT / "data" / "drought_app.db"


@pytest.fixture()
def temp_db(tmp_path: Path) -> DatabaseManager:
    """Tạo bản sao tạm thời của data/drought_app.db để kiểm thử không phá hủy dữ liệu thật."""
    db_copy = tmp_path / "test_drought_app.db"
    if PROD_DB_PATH.exists():
        shutil.copy2(PROD_DB_PATH, db_copy)
    return DatabaseManager(db_path=db_copy)


# ==============================================================================
# 1. SYSTEM & ARTIFACT HEALTH MONITOR TESTS
# ==============================================================================
def test_full_health_check_on_real_artifacts(temp_db: DatabaseManager) -> None:
    report = run_full_health_check(project_root=PROJECT_ROOT, db=temp_db)
    assert report["gold"]["status"] == "Ready"
    assert report["gold"]["rows"] >= 100_082
    assert report["gold"]["cols"] == 33
    assert report["gold"]["null_count"] == 0

    assert len(report["silver"]) == 2
    assert all(item["status"] == "Ready" for item in report["silver"])

    assert len(report["models"]) == 6
    assert all(item["status"] == "Ready" for item in report["models"])

    assert report["database"]["status"] == "Ready"
    assert report["database"]["read_write_ok"] is True
    assert report["summary"]["issue_count"] == 0


def test_health_monitor_detects_missing_corrupt_parquet_and_bad_json(tmp_path: Path) -> None:
    # Missing parquet
    missing_res = inspect_parquet_metadata(tmp_path / "missing.parquet", "Missing")
    assert missing_res["status"] == "Missing"

    # Corrupt parquet
    bad_pq = tmp_path / "corrupt.parquet"
    bad_pq.write_bytes(b"not a parquet file")
    corrupt_res = inspect_parquet_metadata(bad_pq, "Corrupt")
    assert corrupt_res["status"] == "Error"

    # Invalid JSON in model artifacts
    model_dir = tmp_path / "models" / "basin_aware_v2"
    model_dir.mkdir(parents=True)
    (model_dir / "ensemble_weights_basin_v2.json").write_text("{bad json", encoding="utf-8")
    artifacts = check_model_artifacts(project_root=tmp_path)
    ens_item = next(a for a in artifacts if a["kind"] == "json")
    assert ens_item["status"] == "Error"
    missing_models = [a for a in artifacts if a["kind"] != "json"]
    assert all(a["status"] == "Missing" for a in missing_models)

    # Missing database does not crash
    db_missing = check_database_health(db=None, db_path=tmp_path / "nonexistent.db")
    assert db_missing["status"] == "Missing"
    assert db_missing["connectable"] is False


# ==============================================================================
# 2. USER MANAGEMENT, RBAC & SECURITY TESTS (NON-DESTRUCTIVE ON TEMP DB)
# ==============================================================================
def test_user_crud_and_security_guards(temp_db: DatabaseManager) -> None:
    # Password hash never exposed in list_users
    users_df = temp_db.list_users(actor_username="admin_droughtlens")
    assert "password_hash" not in users_df.columns
    assert len(users_df) >= 3

    # Guest & specialist denied reading/writing admin endpoints
    assert temp_db.list_users(actor_username="nongdan_dbscl").empty
    assert temp_db.list_users(actor_username="chuyenvien_kttv").empty

    ok_g, _ = temp_db.create_user(
        "hacker_user", "Hacker", "StrongPass1", role="admin", actor_username="nongdan_dbscl"
    )
    assert ok_g is False
    ok_s, _ = temp_db.create_user(
        "spec_create", "Spec", "StrongPass1", role="guest", actor_username="chuyenvien_kttv"
    )
    assert ok_s is False

    # Weak password rejected
    ok_weak, _ = temp_db.create_user(
        "weak_user", "Weak User", "short", role="guest", actor_username="admin_droughtlens"
    )
    assert ok_weak is False

    # Valid user creation & PBKDF2 verification
    ok_new, _ = temp_db.create_user(
        "new_hydro_user",
        "Nguyễn Văn Thủy",
        "Hydro2026",
        role="specialist",
        organization="Đài KTTV Cần Thơ",
        actor_username="admin_droughtlens",
    )
    assert ok_new is True
    auth = temp_db.authenticate_user("new_hydro_user", "Hydro2026")
    assert auth is not None
    assert auth["role"] == "specialist"
    assert "password_hash" not in auth

    # Verify stored hash format directly
    with sqlite3.connect(temp_db.db_path) as conn:
        pw_hash = conn.execute(
            "SELECT password_hash FROM users WHERE username = 'new_hydro_user'"
        ).fetchone()[0]
    assert pw_hash.startswith("pbkdf2_sha256$")
    assert verify_password("Hydro2026", pw_hash) is True
    assert verify_password("WrongPass1", pw_hash) is False

    # Duplicate username rejected
    ok_dup, _ = temp_db.create_user(
        "new_hydro_user", "Dup", "Hydro2026", role="guest", actor_username="admin_droughtlens"
    )
    assert ok_dup is False

    # Role update succeeds
    new_uid = int(auth["id"])
    ok_upd, _ = temp_db.update_user_role(new_uid, "guest", actor_username="admin_droughtlens")
    assert ok_upd is True
    assert temp_db.get_user_by_username("new_hydro_user")["role"] == "guest"

    # Last admin protection (cannot demote or delete)
    admin_row = temp_db.get_user_by_username("admin_droughtlens")
    admin_uid = int(admin_row["id"])
    ok_self_demote, _ = temp_db.update_user_role(admin_uid, "specialist", actor_username="admin_droughtlens")
    assert ok_self_demote is False
    ok_self_del, _ = temp_db.delete_user(admin_uid, actor_username="admin_droughtlens")
    assert ok_self_del is False

    # Delete newly created user preserves any forecast_logs they had
    temp_db.log_forecast(
        username="new_hydro_user",
        role="guest",
        model_name="XGBoost v2",
        base_month="2025-12",
        upstream_rain_delta=-10.0,
        enso_oni_input=0.5,
        avg_pred_spei=-0.8,
        drought_provinces_count=2,
        notes="Test log before user delete",
    )
    ok_del, msg_del = temp_db.delete_user(new_uid, actor_username="admin_droughtlens")
    assert ok_del is True
    assert "bảo toàn" in msg_del
    preserved = temp_db.get_forecast_logs(username="new_hydro_user", actor_username="admin_droughtlens")
    assert len(preserved) == 1


def test_demo_switch_respects_demo_mode_flag(temp_db: DatabaseManager) -> None:
    # Blocked in production mode
    user_prod, msg_prod = temp_db.demo_switch_to_user(
        "admin_droughtlens", actor_username="nongdan_dbscl", demo_mode=False
    )
    assert user_prod is None
    assert "vô hiệu hóa" in msg_prod

    # Allowed in demo mode and audited
    user_demo, _ = temp_db.demo_switch_to_user(
        "admin_droughtlens", actor_username="nongdan_dbscl", demo_mode=True
    )
    assert user_demo is not None
    assert user_demo["username"] == "admin_droughtlens"
    assert user_demo["role"] == "admin"
    assert "password_hash" not in user_demo


def test_forecast_logs_filtering_sql_injection_and_deletion(temp_db: DatabaseManager) -> None:
    # Non-admin denied reading/deleting logs
    assert temp_db.get_forecast_logs(actor_username="nongdan_dbscl").empty
    ok_del_g, _ = temp_db.delete_forecast_log(1, actor_username="nongdan_dbscl")
    assert ok_del_g is False
    ok_clr_s, _, _ = temp_db.clear_forecast_logs(actor_username="chuyenvien_kttv")
    assert ok_clr_s is False

    # Filter by model & role simultaneously
    all_logs = temp_db.get_forecast_logs(limit=None, actor_username="admin_droughtlens")
    assert len(all_logs) >= 5
    spec_ens = temp_db.get_forecast_logs(
        model_name="Weighted Ensemble v2",
        role="specialist",
        actor_username="admin_droughtlens",
    )
    assert not spec_ens.empty
    assert (spec_ens["model_name"] == "Weighted Ensemble v2").all()
    assert (spec_ens["role"] == "specialist").all()

    # SQL injection attempt treated as plain literal parameter
    sqli_df = temp_db.get_forecast_logs(
        search_text="' OR 1=1; DROP TABLE users; --",
        actor_username="admin_droughtlens",
    )
    assert sqli_df.empty
    assert len(temp_db.list_users(actor_username="admin_droughtlens")) >= 3

    # Delete single log
    first_id = int(all_logs.iloc[0]["id"])
    ok_del, _ = temp_db.delete_forecast_log(first_id, actor_username="admin_droughtlens")
    assert ok_del is True
    remaining = temp_db.get_forecast_logs(limit=None, actor_username="admin_droughtlens")
    assert len(remaining) == len(all_logs) - 1

    # Clear all logs & verify audit trail
    ok_clr, _, cleared_cnt = temp_db.clear_forecast_logs(actor_username="admin_droughtlens")
    assert ok_clr is True
    assert cleared_cnt == len(remaining)
    assert temp_db.get_forecast_logs(limit=None, actor_username="admin_droughtlens").empty

    audit_df = temp_db.get_audit_logs(limit=20, actor_username="admin_droughtlens")
    assert not audit_df.empty
    assert "CLEAR_FORECAST_LOGS" in set(audit_df["action"])
    assert "DELETE_FORECAST_LOG" in set(audit_df["action"])


def test_home_data_integrity_and_missing_handling() -> None:
    prov_monthly = load_province_monthly_summary(
        PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
    )
    assert not prov_monthly.empty

    # 13 tỉnh đầy đủ, lọc ven biển (7) và nội địa (6)
    all_13 = get_all_13_provinces_grid_data(prov_monthly, 2025, 12)
    assert len(all_13) == 13
    assert all(item["has_data"] for item in all_13)
    assert len(get_all_13_provinces_grid_data(prov_monthly, 2025, 12, zone_filter="Ven biển")) == 7
    assert len(get_all_13_provinces_grid_data(prov_monthly, 2025, 12, zone_filter="Nội địa")) == 6

    # Trạng thái thiếu dữ liệu: không bao giờ điền 0 hay giá trị giả
    missing_snap = get_province_snapshot(pd.DataFrame(), "Sóc Trăng", 2099, 1)
    assert missing_snap["has_data"] is False
    assert missing_snap["temp_c"] is None
    assert missing_snap["spei_3m"] is None
    assert "Chưa có dữ liệu" in missing_snap["data_type_label"]

    missing_grid = get_all_13_provinces_grid_data(pd.DataFrame(), 2099, 1)
    assert len(missing_grid) == 13
    assert all(not item["has_data"] and item["temp_c"] is None for item in missing_grid)

    missing_sig = build_upstream_enso_narrative(missing_snap, pd.DataFrame())
    assert missing_sig["has_signal"] is False
    assert "Chưa có dữ liệu cập nhật" in missing_sig["narrative"]

    # Sự kiện lịch sử 04/2024 có dữ liệu & xu hướng 12 tháng
    hist_snap = get_province_snapshot(
        prov_monthly, "Bến Tre", 2024, 4, data_type_label="Dữ liệu lịch sử", is_historical_event=True
    )
    assert hist_snap["has_data"] is True
    assert hist_snap["is_historical_event"] is True
    trend = get_province_recent_trend(prov_monthly, "Bến Tre", 2024, 4, window_months=12)
    assert len(trend) == 12


def test_vietnam_lunar_calendar_and_news_fallback() -> None:
    from datetime import date

    # Kiểm chứng Tết Nguyên Đán 2025: 29/01/2025 Dương lịch = Mùng 1 tháng 1 năm Ất Tỵ
    ld, lm, ly, is_leap = solar_to_lunar_vn(29, 1, 2025)
    assert (ld, lm, ly, is_leap) == (1, 1, 2025, False)

    cal = get_vietnam_calendar_info(date(2025, 1, 29))
    assert cal["year_can_chi"] == "Ất Tỵ"
    assert cal["solar_term"] != ""
    assert "Triều cường" in cal["tide_phase"]

    # Kiểm chứng trích xuất ảnh thumbnail RSS theo đúng thứ tự ưu tiên
    import xml.etree.ElementTree as ET

    item_enc = ET.fromstring(
        '<item><enclosure url="https://example.com/a.jpg" type="image/jpeg" /></item>'
    )
    assert extract_rss_image_url(item_enc) == "https://example.com/a.jpg"

    item_media = ET.fromstring(
        '<item xmlns:media="http://search.yahoo.com/mrss/"><media:content url="https://example.com/b.png" /></item>'
    )
    assert extract_rss_image_url(item_media) == "https://example.com/b.png"

    item_desc = ET.fromstring(
        '<item><description><![CDATA[<a href="x"><img src="https://example.com/c.webp" /></a>Tóm tắt]]></description></item>'
    )
    assert extract_rss_image_url(item_desc) == "https://example.com/c.webp"

    # Kiểm chứng RSS fallback trả về đúng 6 bản tin có đầy đủ image_url & fallback_image_url
    articles, is_live = fetch_mekong_weather_news(max_items=6, timeout=1.0)
    assert len(articles) == 6
    assert all(
        a.get("title") and a.get("link") and a.get("summary")
        and a.get("image_url") and a.get("fallback_image_url", "").startswith("data:image/svg+xml;base64,")
        for a in articles
    )
    if not is_live:
        assert articles[0]["title"] == FALLBACK_MEKONG_NEWS[0]["title"]


def test_farmer_subscriptions_and_public_registration(temp_db: DatabaseManager) -> None:
    # Kiểm thử khuyến nghị cho cả 4 loại hình sản xuất (NÊN LÀM NGAY & LƯU Ý CẦN TRÁNH)
    for ftype in FARMING_TYPES:
        adv = get_farmer_advisory(-1.6, "Bến Tre", ftype)
        assert adv["wmo_code"] == "D3"
        assert adv["has_sufficient_data"] is True
        assert len(adv["immediate_actions"]) >= 3
        assert len(adv["avoid_actions"]) >= 2
        assert adv["farming_type"] == ftype
    assert len(ALL_MEKONG_PROVINCES) == 13

    # Thiếu dữ liệu SPEI -> has_sufficient_data=False
    adv_none = get_farmer_advisory(None, "Bến Tre", "Lúa")
    assert adv_none["has_sufficient_data"] is False

    # Từ chối submit thiếu tên
    ok_empty, _, _ = temp_db.register_farmer_subscription("", "Bến Tre", "Lúa", "Zalo")
    assert ok_empty is False

    # Đăng ký nhận cảnh báo nông hộ
    ok, msg, sub_id = temp_db.register_farmer_subscription(
        farmer_name="Chú Tư Ba Tri",
        province="Bến Tre",
        farming_type="Cây ăn trái",
        contact_channel="Zalo",
        notes="Vườn sầu riêng 2ha",
        username="nongdan_dbscl",
    )
    assert ok is True and sub_id is not None

    # Chống submit trùng lặp
    ok_dup, msg_dup, dup_id = temp_db.register_farmer_subscription(
        farmer_name="chú tư ba tri",
        province="Bến Tre",
        farming_type="Cây ăn trái",
        contact_channel="zalo",
    )
    assert ok_dup is False and dup_id is None
    assert "đã tồn tại" in msg_dup

    # Guest/Specialist không được đọc danh sách đăng ký qua admin API
    assert temp_db.get_farmer_subscriptions(actor_username="nongdan_dbscl").empty
    assert temp_db.get_farmer_subscriptions(actor_username="chuyenvien_kttv").empty

    # Admin đọc, lọc và xóa được hồ sơ đăng ký
    admin_subs = temp_db.get_farmer_subscriptions(
        province="Bến Tre",
        farming_type="Cây ăn trái",
        actor_username="admin_droughtlens",
    )
    assert len(admin_subs) == 1
    assert admin_subs.iloc[0]["farmer_name"] == "Chú Tư Ba Tri"

    ok_del_g, _ = temp_db.delete_farmer_subscription(sub_id, actor_username="nongdan_dbscl")
    assert ok_del_g is False
    ok_del_a, _ = temp_db.delete_farmer_subscription(sub_id, actor_username="admin_droughtlens")
    assert ok_del_a is True
    remaining_subs = temp_db.get_farmer_subscriptions(actor_username="admin_droughtlens")
    assert sub_id not in set(remaining_subs["id"].tolist())

    # Tự đăng ký tài khoản công khai luôn chỉ cấp vai trò guest
    ok_reg, _, created = temp_db.register_public_account(
        username="farmer_bentre_01",
        full_name="Lê Văn Tám",
        password="Farmer2026",
        organization="HTX Ba Tri, Bến Tre",
    )
    assert ok_reg is True and created is not None
    assert created["role"] == "guest"


# ==============================================================================
# 3. STREAMLIT APPTEST INTEGRATION TESTS (5 PAGES × 3 ROLES)
# ==============================================================================
def test_apptest_all_four_pages_and_rbac_matrix(temp_db: DatabaseManager) -> None:
    """Kiểm thử luồng render thực tế toàn bộ 5 trang (Trang chủ + 4 trang) trên 3 vai trò."""
    main_py = str(PROJECT_ROOT / "app" / "main.py")

    def _run_with_role(page_rel: str, role_username: str) -> AppTest:
        at = AppTest.from_file(main_py, default_timeout=90)
        at.session_state["db_manager"] = temp_db
        at.session_state["current_user"] = temp_db.get_user_by_username(role_username)
        at.run()
        assert not at.exception, f"Entrypoint failed for {role_username}: {at.exception}"
        if page_rel != "pages/0_Trang_chu.py":
            at.switch_page(page_rel).run()
            assert not at.exception, f"Page {page_rel} failed for {role_username}: {at.exception}"
        return at

    # Trang chủ (0_Trang_chu.py): Guest chỉ thấy 2 mục menu ngang (Trang chủ, Giám sát & Bản đồ)
    at0_guest = _run_with_role("pages/0_Trang_chu.py", "nongdan_dbscl")
    assert any("DROUGHTLENS ĐBSCL" in m.value for m in at0_guest.markdown)
    guest_btn_labels = {b.label for b in at0_guest.button}
    assert "Trang chủ" in guest_btn_labels
    assert "Giám sát & Bản đồ" in guest_btn_labels
    assert "Phân tích hiệu năng" not in guest_btn_labels
    assert "Dự báo & Kịch bản" not in guest_btn_labels
    assert "Quản trị hệ thống" not in guest_btn_labels

    for uname in ("chuyenvien_kttv", "admin_droughtlens"):
        at0 = _run_with_role("pages/0_Trang_chu.py", uname)
        assert any("DROUGHTLENS ĐBSCL" in m.value for m in at0.markdown)
        labels = {b.label for b in at0.button}
        assert "Phân tích hiệu năng" in labels
        assert "Dự báo & Kịch bản" in labels
        if uname == "admin_droughtlens":
            assert "Quản trị hệ thống" in labels
        else:
            assert "Quản trị hệ thống" not in labels

    # Kiểm thử click thẻ tỉnh trên lưới 13 tỉnh đồng bộ với Header & Hero Card
    at0_click = _run_with_role("pages/0_Trang_chu.py", "nongdan_dbscl")
    at0_click.button(key="home_prov_card_Sóc Trăng").click().run()
    assert not at0_click.exception
    assert at0_click.session_state["selected_province"] == "Sóc Trăng"
    assert at0_click.session_state["home_header_province"] == "Sóc Trăng"

    # Trang 1: Guest, Specialist, Admin đều truy cập bình thường
    for uname in ("nongdan_dbscl", "chuyenvien_kttv", "admin_droughtlens"):
        at1 = _run_with_role("pages/1_Giam_sat_Ban_do.py", uname)
        assert len(at1.markdown) > 0

    # Trang 2: Guest bị chặn mềm mại; Specialist & Admin chạy bình thường
    at2_guest = _run_with_role("pages/2_Du_bao_Kich_ban.py", "nongdan_dbscl")
    assert any("Chuyên viên Thủy văn" in m.value for m in at2_guest.markdown)
    assert len(at2_guest.dataframe) == 0

    at2_spec = _run_with_role("pages/2_Du_bao_Kich_ban.py", "chuyenvien_kttv")
    assert len(at2_spec.dataframe) >= 1

    at2_admin = _run_with_role("pages/2_Du_bao_Kich_ban.py", "admin_droughtlens")
    assert len(at2_admin.dataframe) >= 1

    # Trang 3: Guest bị chặn RBAC; Specialist & Admin truy cập bình thường
    at3_guest = _run_with_role("pages/3_Phan_tich_Hieu_nang.py", "nongdan_dbscl")
    assert any("Phân tích Hiệu năng Mô hình dành cho Chuyên viên" in m.value for m in at3_guest.markdown)
    assert len(at3_guest.dataframe) == 0

    for uname in ("chuyenvien_kttv", "admin_droughtlens"):
        at3 = _run_with_role("pages/3_Phan_tich_Hieu_nang.py", uname)
        assert len(at3.markdown) > 0

    # Trang 4: Guest & Specialist bị từ chối, không lộ bất kỳ bảng dữ liệu nào
    for uname in ("nongdan_dbscl", "chuyenvien_kttv"):
        at4_denied = _run_with_role("pages/4_Quan_tri_He_thong.py", uname)
        assert any("Khu vực dành riêng cho Quản trị viên" in m.value for m in at4_denied.markdown)
        assert len(at4_denied.dataframe) == 0

    # Trang 4: Admin truy cập đầy đủ 4 tab, không lộ password_hash
    at4_admin = _run_with_role("pages/4_Quan_tri_He_thong.py", "admin_droughtlens")
    assert len(at4_admin.dataframe) >= 6
    for df_el in at4_admin.dataframe:
        assert "password_hash" not in df_el.value.columns

    # Kiểm thử tương tác bộ lọc trên Trang 4
    at4_admin.selectbox(key="p4_log_role").select("specialist").run()
    assert not at4_admin.exception

    # Kiểm thử khớp đúng cờ DEMO_MODE trong app/config.py
    from app.config import DEMO_MODE

    at4_guest_check = _run_with_role("pages/4_Quan_tri_He_thong.py", "nongdan_dbscl")
    btn_keys_p4 = {b.key for b in at4_guest_check.button}
    btn_keys_p2 = {b.key for b in at2_guest.button}
    if DEMO_MODE:
        assert "p4_demo_switch_admin_btn" in btn_keys_p4
        assert "p2_quick_upgrade_specialist" in btn_keys_p2
    else:
        assert "p4_demo_switch_admin_btn" not in btn_keys_p4
        assert "demo_switch_admin" not in btn_keys_p4
        assert "p4_back_home_btn" in btn_keys_p4
        assert "p4_goto_login_btn" in btn_keys_p4
        assert "p2_quick_upgrade_specialist" not in btn_keys_p2
        assert "p2_back_home_btn" in btn_keys_p2
        assert "p2_goto_login_btn" in btn_keys_p2
