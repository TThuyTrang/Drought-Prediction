"""Quản lý cơ sở dữ liệu SQLite, phân quyền RBAC và nhật ký dự báo cho DroughtLens ĐBSCL."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

APP_VERSION = "2.0.0-basin-aware"
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
REQUIRED_USERS_COLUMNS = {
    "id",
    "username",
    "full_name",
    "password_hash",
    "role",
    "organization",
    "created_at",
}
REQUIRED_FORECAST_LOG_COLUMNS = {
    "id",
    "username",
    "role",
    "model_name",
    "base_month",
    "upstream_rain_delta",
    "enso_oni_input",
    "avg_pred_spei",
    "drought_provinces_count",
    "notes",
    "created_at",
}


def is_demo_mode() -> bool:
    """Đọc cờ `DEMO_MODE` tập trung từ `app.config` (fallback sang biến môi trường nếu chạy độc lập)."""
    try:
        from app.config import DEMO_MODE

        return bool(DEMO_MODE)
    except ImportError:
        raw = os.getenv("DROUGHTLENS_DEMO_MODE", "false").strip().lower()
        return raw in ("1", "true", "yes", "on")


def validate_username(username: str) -> tuple[bool, str]:
    """Kiểm tra định dạng tên đăng nhập hợp lệ."""
    uname = username.strip()
    if not uname:
        return False, "Tên đăng nhập không được để trống."
    if not USERNAME_PATTERN.match(uname):
        return (
            False,
            "Tên đăng nhập phải dài 3–32 ký tự và chỉ gồm chữ cái, chữ số hoặc `_`, `-`, `.`.",
        )
    return True, ""


def validate_password_policy(password: str) -> tuple[bool, str]:
    """Kiểm tra chính sách độ mạnh mật khẩu cho tài khoản tạo mới."""
    if not password or len(password) < 8:
        return False, "Mật khẩu phải có ít nhất 8 ký tự."
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return False, "Mật khẩu phải chứa ít nhất 1 chữ cái và 1 chữ số."
    if any(ch.isspace() for ch in password):
        return False, "Mật khẩu không được chứa khoảng trắng."
    return True, ""

# Định nghĩa vai trò & ma trận phân quyền RBAC
ROLE_LABELS: dict[str, str] = {
    "guest": "Nông dân / Khách",
    "specialist": "Chuyên viên Thủy văn",
    "admin": "Quản trị viên",
}

ROLE_BADGE_STYLES: dict[str, dict[str, str]] = {
    "guest": {"bg": "#dcfce7", "color": "#166534", "border": "#86efac"},
    "specialist": {"bg": "#e0f2fe", "color": "#0369a1", "border": "#bae6fd"},
    "admin": {"bg": "#fff0f5", "color": "#9d174d", "border": "#fbcfe8"},
}

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "guest": {
        "view_map",
        "view_recommendations",
        "view_public_summary",
    },
    "specialist": {
        "view_map",
        "view_recommendations",
        "view_public_summary",
        "run_scenario",
        "save_forecast_log",
        "view_analytics",
        "export_reports",
        "manage_alerts",
    },
    "admin": {
        "view_map",
        "view_recommendations",
        "view_public_summary",
        "run_scenario",
        "save_forecast_log",
        "view_analytics",
        "export_reports",
        "manage_alerts",
        "manage_users",
        "delete_logs",
        "view_system_admin",
    },
}

DEMO_ACCOUNTS: list[dict[str, str]] = [
    {
        "username": "nongdan_dbscl",
        "full_name": "Nguyễn Văn Minh",
        "password": "nongdan123",
        "role": "guest",
        "organization": "HTX Nông nghiệp Tân Thạnh, Sóc Trăng",
    },
    {
        "username": "chuyenvien_kttv",
        "full_name": "ThS. Trần Thị Lan Anh",
        "password": "kttv123",
        "role": "specialist",
        "organization": "Đài Khí tượng Thủy văn khu vực Nam Bộ",
    },
    {
        "username": "admin_droughtlens",
        "full_name": "Lê Hoàng Nam",
        "password": "admin123",
        "role": "admin",
        "organization": "Ban Quản trị Hệ thống DroughtLens ĐBSCL",
    },
]

SAMPLE_FORECAST_LOGS: list[dict[str, Any]] = [
    {
        "username": "chuyenvien_kttv",
        "role": "specialist",
        "model_name": "Weighted Ensemble v2",
        "base_month": "2024-03",
        "upstream_rain_delta": -30.0,
        "enso_oni_input": 1.50,
        "avg_pred_spei": -1.42,
        "drought_provinces_count": 11,
        "notes": "Kịch bản cao điểm mùa khô El Niño 2023–2024, lưu lượng thượng nguồn suy giảm mạnh.",
        "created_at": "2025-11-10 08:45:00",
    },
    {
        "username": "chuyenvien_kttv",
        "role": "specialist",
        "model_name": "XGBoost v2",
        "base_month": "2024-04",
        "upstream_rain_delta": -20.0,
        "enso_oni_input": 1.10,
        "avg_pred_spei": -1.18,
        "drought_provinces_count": 9,
        "notes": "Đánh giá nguy cơ xâm nhập mặn kéo dài tại 7 tỉnh ven biển ĐBSCL.",
        "created_at": "2025-11-12 14:20:00",
    },
    {
        "username": "admin_droughtlens",
        "role": "admin",
        "model_name": "Weighted Ensemble v2",
        "base_month": "2025-12",
        "upstream_rain_delta": 0.0,
        "enso_oni_input": -0.45,
        "avg_pred_spei": 0.14,
        "drought_provinces_count": 1,
        "notes": "Chạy kiểm chuẩn kịch bản cơ sở (Baseline) cuối năm 2025 toàn lưu vực.",
        "created_at": "2025-12-05 09:15:00",
    },
    {
        "username": "chuyenvien_kttv",
        "role": "specialist",
        "model_name": "LSTM v2",
        "base_month": "2025-12",
        "upstream_rain_delta": -40.0,
        "enso_oni_input": 1.80,
        "avg_pred_spei": -1.61,
        "drought_provinces_count": 12,
        "notes": "Mô phỏng kịch bản cực đoan: El Niño mạnh kết hợp khô hạn thượng nguồn Mê Kông -40%.",
        "created_at": "2025-12-10 16:05:00",
    },
    {
        "username": "nongdan_dbscl",
        "role": "guest",
        "model_name": "Random Forest v2",
        "base_month": "2025-11",
        "upstream_rain_delta": 15.0,
        "enso_oni_input": -0.80,
        "avg_pred_spei": 0.48,
        "drought_provinces_count": 0,
        "notes": "Tra cứu kịch bản La Niña thuận lợi trước khi xuống giống vụ Đông Xuân.",
        "created_at": "2025-12-14 10:30:00",
    },
]


def hash_password(password: str, salt: str | None = None) -> str:
    """Băm mật khẩu an toàn bằng PBKDF2-HMAC-SHA256."""
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        120_000,
    ).hex()
    return f"pbkdf2_sha256${salt_hex}${digest}"


def verify_password(password: str, password_hash: str) -> bool:
    """Xác thực mật khẩu đối chiếu với chuỗi băm lưu trong SQLite."""
    if not password_hash or "$" not in password_hash:
        return False
    parts = password_hash.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    _, salt_hex, expected_digest = parts
    candidate = hash_password(password, salt=salt_hex).split("$")[2]
    return hmac.compare_digest(candidate, expected_digest)


def has_permission(role: str, permission: str) -> bool:
    """Kiểm tra vai trò có được cấp quyền cụ thể hay không."""
    return permission in ROLE_PERMISSIONS.get(role, set())


class DatabaseManager:
    """Lớp quản lý CSDL SQLite cho DroughtLens ĐBSCL (RBAC + Forecast Logs + Legacy Tables)."""

    def __init__(self, db_path: str | Path = "data/drought_app.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()
        self.seed_default_data()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        """Khởi tạo cấu trúc các bảng RBAC, nhật ký dự báo, kiểm toán quản trị và các bảng nghiệp vụ."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('guest', 'specialist', 'admin')),
                    organization TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_users_role ON users(role);

                CREATE TABLE IF NOT EXISTS forecast_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    base_month TEXT NOT NULL,
                    upstream_rain_delta REAL NOT NULL DEFAULT 0.0,
                    enso_oni_input REAL,
                    avg_pred_spei REAL NOT NULL,
                    drought_provinces_count INTEGER NOT NULL DEFAULT 0,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_flogs_created ON forecast_logs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_flogs_user ON forecast_logs(username);

                CREATE TABLE IF NOT EXISTS admin_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_username TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'DENIED', 'FAILED')),
                    details TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_created ON admin_audit_logs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_actor ON admin_audit_logs(actor_username);

                CREATE TABLE IF NOT EXISTS farmer_subscriptions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    farmer_name TEXT NOT NULL,
                    province TEXT NOT NULL,
                    farming_type TEXT NOT NULL,
                    contact_channel TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    username TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'Đang theo dõi',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_fsub_province ON farmer_subscriptions(province);
                CREATE INDEX IF NOT EXISTS idx_fsub_created ON farmer_subscriptions(created_at DESC);

                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    mode TEXT NOT NULL,
                    target_month TEXT NOT NULL,
                    rows_processed INTEGER NOT NULL DEFAULT 0,
                    alert_provinces_count INTEGER NOT NULL DEFAULT 0,
                    alerts_generated INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_pruns_started ON pipeline_runs(started_at DESC);

                CREATE TABLE IF NOT EXISTS alert_dispatches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    subscription_id INTEGER,
                    farmer_name TEXT NOT NULL,
                    province TEXT NOT NULL,
                    farming_type TEXT NOT NULL,
                    contact_channel TEXT NOT NULL DEFAULT '',
                    target_month TEXT NOT NULL,
                    pred_spei_3m REAL,
                    wmo_level TEXT NOT NULL,
                    message_content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_adispatch_created ON alert_dispatches(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_adispatch_month_sub ON alert_dispatches(target_month, subscription_id);

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    year INTEGER NOT NULL,
                    month INTEGER NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    province TEXT,
                    spei3_actual REAL,
                    spei3_lstm REAL,
                    spei3_xgb REAL,
                    spei3_rf REAL,
                    spei3_ensemble REAL,
                    UNIQUE(year, month, latitude, longitude)
                );

                CREATE TABLE IF NOT EXISTS drought_alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    province TEXT NOT NULL,
                    avg_spei3 REAL,
                    severity_level TEXT,
                    recommended_action TEXT,
                    status TEXT DEFAULT 'Mới'
                );

                CREATE TABLE IF NOT EXISTS field_reports (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    submitted_at TEXT NOT NULL,
                    province TEXT NOT NULL,
                    reporter_name TEXT NOT NULL,
                    observed_condition TEXT NOT NULL,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS simulation_logs (
                    sim_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    province TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    rain_delta_pct REAL NOT NULL,
                    baseline_spei3 REAL,
                    scenario_spei3 REAL,
                    mode TEXT NOT NULL
                );
                """
            )

    def seed_default_data(self) -> None:
        """Khởi tạo 3 tài khoản mẫu RBAC và 5 bản ghi nhật ký dự báo mẫu (idempotent)."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            for acc in DEMO_ACCOUNTS:
                exists = conn.execute(
                    "SELECT id FROM users WHERE username = ?",
                    (acc["username"],),
                ).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT INTO users (username, full_name, password_hash, role, organization, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            acc["username"],
                            acc["full_name"],
                            hash_password(acc["password"]),
                            acc["role"],
                            acc["organization"],
                            now_str,
                        ),
                    )

            log_count = conn.execute("SELECT COUNT(*) FROM forecast_logs").fetchone()[0]
            if log_count == 0:
                conn.executemany(
                    """
                    INSERT INTO forecast_logs (
                        username, role, model_name, base_month,
                        upstream_rain_delta, enso_oni_input, avg_pred_spei,
                        drought_provinces_count, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            row["username"],
                            row["role"],
                            row["model_name"],
                            row["base_month"],
                            float(row["upstream_rain_delta"]),
                            float(row["enso_oni_input"]),
                            float(row["avg_pred_spei"]),
                            int(row["drought_provinces_count"]),
                            row["notes"],
                            row["created_at"],
                        )
                        for row in SAMPLE_FORECAST_LOGS
                    ],
                )

    # ------------------------------------------------------------------
    # Quản lý người dùng & xác thực RBAC (`users`)
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_user_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "full_name": row["full_name"],
            "role": row["role"],
            "role_label": ROLE_LABELS.get(row["role"], row["role"]),
            "organization": row["organization"],
            "created_at": row["created_at"],
        }

    def authenticate_user(self, username: str, password: str) -> dict[str, Any] | None:
        """Xác thực đăng nhập bằng tên tài khoản và mật khẩu."""
        uname = username.strip()
        if not uname or not password:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?",
                (uname,),
            ).fetchone()
        if row is None or not verify_password(password, row["password_hash"]):
            return None
        return self._row_to_user_dict(row)

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
        return self._row_to_user_dict(row)

    def get_user_by_role(self, role: str) -> dict[str, Any] | None:
        """Lấy tài khoản đại diện cho một vai trò (phục vụ chuyển nhanh vai trò Demo)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE role = ? ORDER BY id ASC LIMIT 1",
                (role,),
            ).fetchone()
        return self._row_to_user_dict(row)

    def _verify_actor_permission(
        self,
        conn: sqlite3.Connection,
        actor_username: str | None,
        permission: str,
    ) -> tuple[bool, str, str]:
        """Xác minh trực tiếp quyền của người thực hiện từ bảng `users` trong CSDL."""
        if not actor_username or not actor_username.strip():
            return False, "", "Thiếu thông tin tài khoản thực hiện thao tác quản trị."
        row = conn.execute(
            "SELECT username, role FROM users WHERE username = ?",
            (actor_username.strip(),),
        ).fetchone()
        if row is None:
            return False, "", "Tài khoản thực hiện không tồn tại trong hệ thống."
        db_role = str(row["role"])
        if not has_permission(db_role, permission):
            return False, db_role, "Tài khoản hiện tại không có quyền thực hiện thao tác quản trị này."
        return True, db_role, ""

    def verify_user_permission(self, username: str | None, permission: str) -> bool:
        """Kiểm tra quyền thực tế của một username đối chiếu trực tiếp từ SQLite."""
        if not username:
            return False
        try:
            with self._connect() as conn:
                ok, _, _ = self._verify_actor_permission(conn, username, permission)
                return ok
        except sqlite3.Error:
            return False

    def _insert_audit(
        self,
        conn: sqlite3.Connection,
        actor_username: str,
        actor_role: str,
        action: str,
        target: str,
        status: str,
        details: str = "",
    ) -> None:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """
            INSERT INTO admin_audit_logs (
                actor_username, actor_role, action, target, status, details, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (actor_username or "unknown").strip(),
                (actor_role or "unknown").strip(),
                action.strip(),
                target.strip(),
                status,
                details.strip()[:500],
                now_str,
            ),
        )

    def record_audit_event(
        self,
        actor_username: str,
        actor_role: str,
        action: str,
        target: str,
        status: str = "SUCCESS",
        details: str = "",
    ) -> None:
        """Ghi nhận một sự kiện kiểm toán quản trị vào `admin_audit_logs`."""
        try:
            with self._connect() as conn:
                self._insert_audit(conn, actor_username, actor_role, action, target, status, details)
        except sqlite3.Error:
            pass

    def demo_switch_to_user(
        self,
        target_username: str,
        actor_username: str | None = None,
        demo_mode: bool | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Chuyển sang tài khoản đã được xác minh trong CSDL (chỉ hoạt động khi DEMO_MODE bật)."""
        allowed = is_demo_mode() if demo_mode is None else bool(demo_mode)
        if not allowed:
            return (
                None,
                "Tính năng chuyển tài khoản 1-click đã bị vô hiệu hóa ngoài chế độ Demo (production).",
            )
        uname = target_username.strip()
        if not uname:
            return None, "Tên tài khoản mục tiêu không hợp lệ."
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM users WHERE username = ?",
                    (uname,),
                ).fetchone()
                if row is None:
                    return None, f"Không tìm thấy tài khoản '{uname}' trong cơ sở dữ liệu."
                pw_hash = str(row["password_hash"] or "")
                if not pw_hash.startswith("pbkdf2_sha256$") or len(pw_hash.split("$")) != 3:
                    return None, f"Tài khoản '{uname}' không có thông tin xác thực hợp lệ."
                user_dict = self._row_to_user_dict(row)
                self._insert_audit(
                    conn,
                    actor_username=actor_username or "demo_session",
                    actor_role="demo_switch",
                    action="DEMO_SWITCH_ACCOUNT",
                    target=uname,
                    status="SUCCESS",
                    details=f"Chuyển phiên demo sang tài khoản '{uname}' ({row['role']}).",
                )
            return user_dict, f"Đã chuyển sang tài khoản {user_dict['full_name']} ({user_dict['role_label']})."
        except sqlite3.Error as exc:
            return None, f"Lỗi cơ sở dữ liệu khi chuyển tài khoản: {exc}"

    def list_users(
        self,
        actor_username: str | None = None,
        search: str = "",
        role_filter: str | None = None,
        sort_desc: bool = True,
    ) -> pd.DataFrame:
        """Lấy danh sách tài khoản (tuyệt đối không trả về `password_hash`)."""
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return pd.DataFrame(
                        columns=["id", "username", "full_name", "role", "organization", "created_at", "role_label"]
                    )
            query = """
                SELECT id, username, full_name, role, organization, created_at
                FROM users
                WHERE 1=1
            """
            params: list[Any] = []
            if search and search.strip():
                like_pat = f"%{search.strip()}%"
                query += " AND (username LIKE ? OR full_name LIKE ? OR organization LIKE ?)"
                params.extend([like_pat, like_pat, like_pat])
            if role_filter and role_filter in ROLE_LABELS:
                query += " AND role = ?"
                params.append(role_filter)
            order_dir = "DESC" if sort_desc else "ASC"
            query += f" ORDER BY created_at {order_dir}, id {order_dir}"
            df = pd.read_sql_query(query, conn, params=params)
        if not df.empty:
            df["role_label"] = df["role"].map(ROLE_LABELS).fillna(df["role"])
        return df

    def create_user(
        self,
        username: str,
        full_name: str,
        password: str,
        role: str = "guest",
        organization: str = "",
        actor_username: str | None = None,
        enforce_password_policy: bool = True,
    ) -> tuple[bool, str]:
        uname = username.strip()
        fname = full_name.strip()
        org = organization.strip()

        ok_u, msg_u = validate_username(uname)
        if not ok_u:
            return False, msg_u
        if not fname:
            return False, "Họ và tên không được để trống."
        if role not in ROLE_LABELS:
            return False, f"Vai trò không hợp lệ: {role}."
        if enforce_password_policy:
            ok_p, msg_p = validate_password_policy(password)
            if not ok_p:
                return False, msg_p
        elif not password:
            return False, "Mật khẩu không được để trống."

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            actor_role = "system"
            if actor_username is not None:
                ok_perm, actor_role, err_perm = self._verify_actor_permission(conn, actor_username, "manage_users")
                if not ok_perm:
                    self._insert_audit(
                        conn,
                        actor_username=actor_username,
                        actor_role=actor_role or "unknown",
                        action="CREATE_USER",
                        target=uname,
                        status="DENIED",
                        details=err_perm,
                    )
                    conn.commit()
                    return False, err_perm

            conn.execute(
                """
                INSERT INTO users (username, full_name, password_hash, role, organization, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uname, fname, hash_password(password), role, org, now_str),
            )
            self._insert_audit(
                conn,
                actor_username=actor_username or "system",
                actor_role=actor_role,
                action="CREATE_USER",
                target=uname,
                status="SUCCESS",
                details=f"Tạo tài khoản mới '{uname}' với vai trò '{role}'.",
            )
            conn.commit()
            return True, f"Đã tạo tài khoản '{uname}' ({ROLE_LABELS[role]})."
        except sqlite3.IntegrityError:
            conn.rollback()
            return False, f"Tên đăng nhập '{uname}' đã tồn tại trong hệ thống."
        except sqlite3.OperationalError as exc:
            conn.rollback()
            return False, f"Lỗi vận hành cơ sở dữ liệu khi tạo tài khoản: {exc}"
        finally:
            conn.close()

    def update_user_role(
        self,
        user_id: int,
        new_role: str,
        actor_username: str | None = None,
    ) -> tuple[bool, str]:
        if new_role not in ROLE_LABELS:
            return False, f"Vai trò không hợp lệ: {new_role}."
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            actor_role = "system"
            if actor_username is not None:
                ok_perm, actor_role, err_perm = self._verify_actor_permission(conn, actor_username, "manage_users")
                if not ok_perm:
                    self._insert_audit(
                        conn,
                        actor_username=actor_username,
                        actor_role=actor_role or "unknown",
                        action="UPDATE_USER_ROLE",
                        target=f"user_id={user_id}",
                        status="DENIED",
                        details=err_perm,
                    )
                    conn.commit()
                    return False, err_perm

            target = conn.execute(
                "SELECT id, username, role FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            if target is None:
                conn.rollback()
                return False, "Không tìm thấy tài khoản cần cập nhật."

            target_uname = str(target["username"])
            old_role = str(target["role"])
            if old_role == new_role:
                conn.rollback()
                return False, f"Tài khoản '{target_uname}' đã có vai trò '{ROLE_LABELS[new_role]}'."

            if actor_username and target_uname == actor_username.strip() and new_role != "admin":
                conn.rollback()
                return False, "Không thể tự hạ quyền Quản trị viên của tài khoản đang đăng nhập."

            if old_role == "admin" and new_role != "admin":
                admin_cnt = int(
                    conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]
                )
                if admin_cnt <= 1:
                    conn.rollback()
                    return False, "Không thể hạ quyền Quản trị viên cuối cùng của hệ thống."

            conn.execute(
                "UPDATE users SET role = ? WHERE id = ?",
                (new_role, int(user_id)),
            )
            self._insert_audit(
                conn,
                actor_username=actor_username or "system",
                actor_role=actor_role,
                action="UPDATE_USER_ROLE",
                target=target_uname,
                status="SUCCESS",
                details=f"Đổi vai trò '{target_uname}': {old_role} -> {new_role}.",
            )
            conn.commit()
            return True, f"Đã cập nhật vai trò của '{target_uname}' sang '{ROLE_LABELS[new_role]}'."
        except (sqlite3.IntegrityError, sqlite3.OperationalError) as exc:
            conn.rollback()
            return False, f"Lỗi cơ sở dữ liệu khi cập nhật vai trò: {exc}"
        finally:
            conn.close()

    def delete_user(
        self,
        user_id: int,
        actor_username: str | None = None,
    ) -> tuple[bool, str]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            actor_role = "system"
            if actor_username is not None:
                ok_perm, actor_role, err_perm = self._verify_actor_permission(conn, actor_username, "manage_users")
                if not ok_perm:
                    self._insert_audit(
                        conn,
                        actor_username=actor_username,
                        actor_role=actor_role or "unknown",
                        action="DELETE_USER",
                        target=f"user_id={user_id}",
                        status="DENIED",
                        details=err_perm,
                    )
                    conn.commit()
                    return False, err_perm

            row = conn.execute(
                "SELECT id, username, role FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            if row is None:
                conn.rollback()
                return False, "Không tìm thấy tài khoản cần xóa."

            target_uname = str(row["username"])
            target_role = str(row["role"])

            if actor_username and target_uname == actor_username.strip():
                conn.rollback()
                return False, "Không thể xóa tài khoản đang đăng nhập hiện tại."

            if target_role == "admin":
                admin_cnt = int(
                    conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]
                )
                if admin_cnt <= 1:
                    conn.rollback()
                    return False, "Không thể xóa Quản trị viên cuối cùng của hệ thống."

            related_logs = int(
                conn.execute(
                    "SELECT COUNT(*) FROM forecast_logs WHERE username = ?",
                    (target_uname,),
                ).fetchone()[0]
            )
            # Xóa user nhưng bảo toàn nguyên vẹn lịch sử `forecast_logs` phục vụ kiểm toán
            conn.execute("DELETE FROM users WHERE id = ?", (int(user_id),))
            self._insert_audit(
                conn,
                actor_username=actor_username or "system",
                actor_role=actor_role,
                action="DELETE_USER",
                target=target_uname,
                status="SUCCESS",
                details=(
                    f"Xóa tài khoản '{target_uname}' ({target_role}). "
                    f"Giữ nguyên {related_logs} bản ghi forecast_logs liên quan."
                ),
            )
            conn.commit()
            if related_logs > 0:
                return (
                    True,
                    f"Đã xóa tài khoản '{target_uname}' (bảo toàn {related_logs} bản ghi lịch sử dự báo).",
                )
            return True, f"Đã xóa tài khoản '{target_uname}'."
        except (sqlite3.IntegrityError, sqlite3.OperationalError) as exc:
            conn.rollback()
            return False, f"Lỗi cơ sở dữ liệu khi xóa tài khoản: {exc}"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Quản lý nhật ký dự báo kịch bản (`forecast_logs`) & Kiểm toán
    # ------------------------------------------------------------------
    def log_forecast(
        self,
        username: str,
        role: str,
        model_name: str,
        base_month: str,
        upstream_rain_delta: float,
        enso_oni_input: float | None,
        avg_pred_spei: float,
        drought_provinces_count: int,
        notes: str = "",
    ) -> int:
        """Ghi nhận một lần chạy mô phỏng/dự báo vào bảng `forecast_logs`."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO forecast_logs (
                    username, role, model_name, base_month,
                    upstream_rain_delta, enso_oni_input, avg_pred_spei,
                    drought_provinces_count, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    username.strip(),
                    role.strip(),
                    model_name.strip(),
                    str(base_month).strip(),
                    float(upstream_rain_delta),
                    None if enso_oni_input is None else float(enso_oni_input),
                    float(avg_pred_spei),
                    int(drought_provinces_count),
                    notes.strip(),
                    now_str,
                ),
            )
            return int(cur.lastrowid)

    def get_forecast_logs(
        self,
        limit: int | None = 500,
        username: str | None = None,
        role: str | None = None,
        model_name: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        search_text: str | None = None,
        actor_username: str | None = None,
    ) -> pd.DataFrame:
        """Truy vấn nhật ký dự báo có lọc kết hợp (parameterized queries)."""
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return pd.DataFrame(columns=list(REQUIRED_FORECAST_LOG_COLUMNS))

            query = "SELECT * FROM forecast_logs WHERE 1=1"
            params: list[Any] = []
            if username and username != "Tất cả":
                query += " AND username = ?"
                params.append(username.strip())
            if role and role != "Tất cả":
                query += " AND role = ?"
                params.append(role.strip())
            if model_name and model_name != "Tất cả":
                query += " AND model_name = ?"
                params.append(model_name.strip())
            if date_from:
                query += " AND substr(created_at, 1, 10) >= ?"
                params.append(str(date_from)[:10])
            if date_to:
                query += " AND substr(created_at, 1, 10) <= ?"
                params.append(str(date_to)[:10])
            if search_text and search_text.strip():
                like_pat = f"%{search_text.strip()}%"
                query += " AND (username LIKE ? OR model_name LIKE ? OR base_month LIKE ? OR notes LIKE ?)"
                params.extend([like_pat, like_pat, like_pat, like_pat])

            query += " ORDER BY created_at DESC, id DESC"
            if limit is not None:
                query += " LIMIT ?"
                params.append(int(limit))
            return pd.read_sql_query(query, conn, params=params)

    def get_distinct_log_filters(self, actor_username: str | None = None) -> dict[str, list[str]]:
        """Lấy danh sách mô hình và người dùng thực tế trong bảng `forecast_logs`."""
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return {"models": [], "usernames": [], "roles": []}
            models = [
                str(r[0])
                for r in conn.execute(
                    "SELECT DISTINCT model_name FROM forecast_logs ORDER BY model_name ASC"
                ).fetchall()
            ]
            usernames = [
                str(r[0])
                for r in conn.execute(
                    "SELECT DISTINCT username FROM forecast_logs ORDER BY username ASC"
                ).fetchall()
            ]
            roles = [
                str(r[0])
                for r in conn.execute(
                    "SELECT DISTINCT role FROM forecast_logs ORDER BY role ASC"
                ).fetchall()
            ]
        return {"models": models, "usernames": usernames, "roles": roles}

    def delete_forecast_log(
        self,
        log_id: int,
        actor_username: str | None = None,
    ) -> tuple[bool, str]:
        """Xóa một bản ghi nhật ký dự báo trong transaction an toàn kèm ghi audit log."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            actor_role = "system"
            if actor_username is not None:
                ok_perm, actor_role, err_perm = self._verify_actor_permission(conn, actor_username, "delete_logs")
                if not ok_perm:
                    self._insert_audit(
                        conn,
                        actor_username=actor_username,
                        actor_role=actor_role or "unknown",
                        action="DELETE_FORECAST_LOG",
                        target=f"log_id={log_id}",
                        status="DENIED",
                        details=err_perm,
                    )
                    conn.commit()
                    return False, err_perm

            row = conn.execute(
                "SELECT id, username, model_name, base_month FROM forecast_logs WHERE id = ?",
                (int(log_id),),
            ).fetchone()
            if row is None:
                conn.rollback()
                return False, f"Không tìm thấy bản ghi nhật ký #{log_id}."

            conn.execute("DELETE FROM forecast_logs WHERE id = ?", (int(log_id),))
            self._insert_audit(
                conn,
                actor_username=actor_username or "system",
                actor_role=actor_role,
                action="DELETE_FORECAST_LOG",
                target=f"log_id={log_id}",
                status="SUCCESS",
                details=(
                    f"Xóa bản ghi #{log_id} (user={row['username']}, "
                    f"model={row['model_name']}, base_month={row['base_month']})."
                ),
            )
            conn.commit()
            return True, f"Đã xóa bản ghi nhật ký #{log_id}."
        except sqlite3.Error as exc:
            conn.rollback()
            return False, f"Lỗi cơ sở dữ liệu khi xóa bản ghi #{log_id}: {exc}"
        finally:
            conn.close()

    def clear_forecast_logs(self, actor_username: str) -> tuple[bool, str, int]:
        """Dọn toàn bộ bảng `forecast_logs` trong transaction an toàn (chỉ Admin)."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            ok_perm, actor_role, err_perm = self._verify_actor_permission(conn, actor_username, "delete_logs")
            if not ok_perm:
                self._insert_audit(
                    conn,
                    actor_username=actor_username or "unknown",
                    actor_role=actor_role or "unknown",
                    action="CLEAR_FORECAST_LOGS",
                    target="forecast_logs",
                    status="DENIED",
                    details=err_perm,
                )
                conn.commit()
                return False, err_perm, 0

            deleted_cnt = int(conn.execute("SELECT COUNT(*) FROM forecast_logs").fetchone()[0])
            conn.execute("DELETE FROM forecast_logs")
            self._insert_audit(
                conn,
                actor_username=actor_username,
                actor_role=actor_role,
                action="CLEAR_FORECAST_LOGS",
                target="forecast_logs",
                status="SUCCESS",
                details=f"Đã dọn sạch toàn bộ {deleted_cnt} bản ghi trong bảng forecast_logs.",
            )
            conn.commit()
            return True, f"Đã xóa toàn bộ {deleted_cnt} bản ghi nhật ký dự báo.", deleted_cnt
        except sqlite3.Error as exc:
            conn.rollback()
            return False, f"Lỗi cơ sở dữ liệu khi dọn nhật ký: {exc}", 0
        finally:
            conn.close()

    def get_audit_logs(
        self,
        limit: int = 100,
        actor_username: str | None = None,
    ) -> pd.DataFrame:
        """Lấy lịch sử kiểm toán thao tác quản trị (`admin_audit_logs`)."""
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return pd.DataFrame(
                        columns=["id", "actor_username", "actor_role", "action", "target", "status", "details", "created_at"]
                    )
            return pd.read_sql_query(
                """
                SELECT id, created_at, actor_username, actor_role, action, target, status, details
                FROM admin_audit_logs
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                conn,
                params=[int(limit)],
            )

    def check_database_health(self) -> dict[str, Any]:
        """Kiểm tra toàn diện tình trạng SQLite mà không làm thay đổi dữ liệu thật."""
        path = self.db_path
        if not path.exists():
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

        stat = path.stat()
        size_bytes = int(stat.st_size)
        updated_at = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        size_mb = size_bytes / (1024 * 1024)
        size_human = f"{size_mb:.2f} MB" if size_mb >= 1.0 else f"{size_bytes / 1024:.2f} KB"

        conn: sqlite3.Connection | None = None
        try:
            conn = self._connect()
            journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0])
            tables = [
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                ).fetchall()
            ]
            required_tables = ["users", "forecast_logs"]
            missing_tables = [t for t in required_tables if t not in tables]

            users_cols = (
                {str(r[1]) for r in conn.execute("PRAGMA table_info(users)").fetchall()}
                if "users" in tables
                else set()
            )
            flogs_cols = (
                {str(r[1]) for r in conn.execute("PRAGMA table_info(forecast_logs)").fetchall()}
                if "forecast_logs" in tables
                else set()
            )
            users_schema_valid = REQUIRED_USERS_COLUMNS.issubset(users_cols)
            forecast_logs_schema_valid = REQUIRED_FORECAST_LOG_COLUMNS.issubset(flogs_cols)

            users_count = (
                int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
                if "users" in tables
                else 0
            )
            forecast_logs_count = (
                int(conn.execute("SELECT COUNT(*) FROM forecast_logs").fetchone()[0])
                if "forecast_logs" in tables
                else 0
            )
            audit_logs_count = (
                int(conn.execute("SELECT COUNT(*) FROM admin_audit_logs").fetchone()[0])
                if "admin_audit_logs" in tables
                else 0
            )
            predictions_count = (
                int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
                if "predictions" in tables
                else 0
            )

            # Kiểm thử khả năng đọc/ghi trong transaction tạm và rollback hoàn toàn
            read_write_ok = False
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("CREATE TEMP TABLE _health_probe (id INTEGER)")
                conn.execute("INSERT INTO _health_probe (id) VALUES (1)")
                probe_val = conn.execute("SELECT id FROM _health_probe").fetchone()[0]
                read_write_ok = int(probe_val) == 1
                conn.rollback()
            except sqlite3.Error:
                conn.rollback()
                read_write_ok = False

            if missing_tables or not users_schema_valid or not forecast_logs_schema_valid:
                status = "Error"
                msg = "Thiếu bảng bắt buộc hoặc schema chưa khớp."
            elif not read_write_ok:
                status = "Warning"
                msg = "Kết nối đọc thành công nhưng kiểm thử ghi transaction không khả dụng."
            else:
                status = "Ready"
                msg = "Cơ sở dữ liệu hoạt động ổn định, schema hợp lệ, đọc/ghi bình thường."

            return {
                "status": status,
                "exists": True,
                "connectable": True,
                "size_bytes": size_bytes,
                "size_human": size_human,
                "updated_at": updated_at,
                "tables": tables,
                "missing_tables": missing_tables,
                "users_schema_valid": users_schema_valid,
                "forecast_logs_schema_valid": forecast_logs_schema_valid,
                "users_count": users_count,
                "forecast_logs_count": forecast_logs_count,
                "audit_logs_count": audit_logs_count,
                "predictions_count": predictions_count,
                "read_write_ok": read_write_ok,
                "journal_mode": journal_mode,
                "sqlite_version": sqlite3.sqlite_version,
                "message": msg,
            }
        except sqlite3.Error as exc:
            return {
                "status": "Error",
                "exists": True,
                "connectable": False,
                "size_bytes": size_bytes,
                "size_human": size_human,
                "updated_at": updated_at,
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
                "message": f"Lỗi kết nối SQLite: {exc}",
            }
        finally:
            if conn is not None:
                conn.close()

    def register_public_account(
        self,
        username: str,
        full_name: str,
        password: str,
        organization: str = "",
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Tự đăng ký tài khoản công khai cho Nông dân / Khách (chỉ cấp vai trò `guest`)."""
        ok, msg = self.create_user(
            username=username,
            full_name=full_name,
            password=password,
            role="guest",
            organization=organization or "Hộ nông dân ĐBSCL",
            actor_username=None,
            enforce_password_policy=True,
        )
        if not ok:
            return False, msg, None
        created_user = self.get_user_by_username(username)
        return True, f"Đăng ký thành công tài khoản '{username.strip()}'. Bạn đã được đăng nhập.", created_user

    def reset_user_password(
        self,
        username: str,
        new_password: str,
        enforce_policy: bool = False,
    ) -> tuple[bool, str]:
        """Đặt lại mật khẩu (băm PBKDF2-HMAC-SHA256) cho một tài khoản — chỉ dùng cho CLI quản trị."""
        uname = username.strip()
        if not uname or not new_password:
            return False, "Tên đăng nhập và mật khẩu mới không được để trống."
        if enforce_policy:
            ok_p, msg_p = validate_password_policy(new_password)
            if not ok_p:
                return False, msg_p
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE users SET password_hash = ? WHERE username = ?",
                (hash_password(new_password), uname),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return False, f"Không tìm thấy tài khoản '{uname}'."
            self._insert_audit(
                conn,
                actor_username="cli_admin",
                actor_role="system",
                action="RESET_PASSWORD_CLI",
                target=uname,
                status="SUCCESS",
                details=f"Đặt lại mật khẩu qua công cụ terminal cho tài khoản '{uname}'.",
            )
            conn.commit()
            return True, f"Đã cập nhật mật khẩu mới cho '{uname}'."
        except sqlite3.Error as exc:
            conn.rollback()
            return False, f"Lỗi CSDL khi đặt lại mật khẩu: {exc}"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Quản lý đăng ký nhận cảnh báo nông hộ (`farmer_subscriptions`)
    # ------------------------------------------------------------------
    def register_farmer_subscription(
        self,
        farmer_name: str,
        province: str,
        farming_type: str,
        contact_channel: str = "",
        notes: str = "",
        username: str = "",
    ) -> tuple[bool, str, int | None]:
        """Lưu hồ sơ đăng ký nhận bản tin cảnh báo hạn hán cho nông dân (có chống trùng lặp)."""
        fname = " ".join(farmer_name.strip().split())
        prov = province.strip()
        ftype = farming_type.strip()
        channel = " ".join(contact_channel.strip().split())
        note_clean = " ".join(notes.strip().split())
        uname = username.strip()

        if not fname or len(fname) < 2:
            return False, "Vui lòng nhập Tên hoặc Biệt danh nông hộ (tối thiểu 2 ký tự).", None
        if not prov:
            return False, "Vui lòng chọn Tỉnh / Thành phố.", None
        if not ftype:
            return False, "Vui lòng chọn Loại hình sản xuất.", None

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            dup = conn.execute(
                """
                SELECT id FROM farmer_subscriptions
                WHERE LOWER(farmer_name) = LOWER(?)
                  AND province = ?
                  AND farming_type = ?
                  AND LOWER(contact_channel) = LOWER(?)
                LIMIT 1
                """,
                (fname, prov, ftype, channel),
            ).fetchone()
            if dup is not None:
                conn.rollback()
                return (
                    False,
                    f"Hồ sơ đăng ký cho '{fname}' tại {prov} ({ftype} · {channel or 'Chưa chọn kênh'}) đã tồn tại (#{dup['id']}).",
                    None,
                )

            cur = conn.execute(
                """
                INSERT INTO farmer_subscriptions (
                    farmer_name, province, farming_type, contact_channel,
                    notes, username, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'Đang theo dõi', ?)
                """,
                (fname, prov, ftype, channel, note_clean, uname, now_str),
            )
            new_id = int(cur.lastrowid)
            conn.commit()
            return (
                True,
                f"Đã ghi nhận đăng ký #{new_id} cho {fname} ({prov} · {ftype}). Kênh mong muốn: {channel or 'Chưa chỉ định'}.",
                new_id,
            )
        except sqlite3.Error as exc:
            conn.rollback()
            return False, f"Không thể lưu đăng ký cảnh báo: {exc}", None
        finally:
            conn.close()

    def get_farmer_subscriptions(
        self,
        province: str | None = None,
        farming_type: str | None = None,
        search_text: str | None = None,
        limit: int | None = 200,
        actor_username: str | None = None,
    ) -> pd.DataFrame:
        """Lấy danh sách nông dân đã đăng ký nhận cảnh báo (kiểm soát RBAC khi gọi từ trang Admin)."""
        cols = [
            "id",
            "farmer_name",
            "province",
            "farming_type",
            "contact_channel",
            "notes",
            "username",
            "status",
            "created_at",
        ]
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return pd.DataFrame(columns=cols)

            query = f"SELECT {', '.join(cols)} FROM farmer_subscriptions WHERE 1=1"
            params: list[Any] = []
            if province and province != "Tất cả":
                query += " AND province = ?"
                params.append(province.strip())
            if farming_type and farming_type != "Tất cả":
                query += " AND farming_type = ?"
                params.append(farming_type.strip())
            if search_text and search_text.strip():
                pat = f"%{search_text.strip()}%"
                query += " AND (farmer_name LIKE ? OR province LIKE ? OR contact_channel LIKE ? OR notes LIKE ?)"
                params.extend([pat, pat, pat, pat])
            query += " ORDER BY created_at DESC, id DESC"
            if limit is not None:
                query += " LIMIT ?"
                params.append(int(limit))
            return pd.read_sql_query(query, conn, params=params)

    def delete_farmer_subscription(
        self,
        sub_id: int,
        actor_username: str | None = None,
    ) -> tuple[bool, str]:
        """Xóa một hồ sơ đăng ký cảnh báo nông dân (chỉ Admin) kèm audit log."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            actor_role = "system"
            if actor_username is not None:
                ok_perm, actor_role, err_perm = self._verify_actor_permission(
                    conn, actor_username, "manage_users"
                )
                if not ok_perm:
                    self._insert_audit(
                        conn,
                        actor_username=actor_username,
                        actor_role=actor_role or "unknown",
                        action="DELETE_FARMER_SUBSCRIPTION",
                        target=f"sub_id={sub_id}",
                        status="DENIED",
                        details=err_perm,
                    )
                    conn.commit()
                    return False, err_perm

            row = conn.execute(
                "SELECT id, farmer_name, province, farming_type FROM farmer_subscriptions WHERE id = ?",
                (int(sub_id),),
            ).fetchone()
            if row is None:
                conn.rollback()
                return False, f"Không tìm thấy hồ sơ đăng ký #{sub_id}."

            conn.execute("DELETE FROM farmer_subscriptions WHERE id = ?", (int(sub_id),))
            self._insert_audit(
                conn,
                actor_username=actor_username or "system",
                actor_role=actor_role,
                action="DELETE_FARMER_SUBSCRIPTION",
                target=f"sub_id={sub_id}",
                status="SUCCESS",
                details=f"Xóa đăng ký cảnh báo #{sub_id} ({row['farmer_name']} - {row['province']} - {row['farming_type']}).",
            )
            conn.commit()
            return True, f"Đã xóa hồ sơ đăng ký cảnh báo #{sub_id}."
        except sqlite3.Error as exc:
            conn.rollback()
            return False, f"Lỗi CSDL khi xóa hồ sơ đăng ký #{sub_id}: {exc}"
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Giám sát MLOps: `pipeline_runs` & `alert_dispatches`
    # ------------------------------------------------------------------
    def record_pipeline_run(
        self,
        run_id: str,
        started_at: str,
        finished_at: str,
        duration_sec: float,
        mode: str,
        target_month: str,
        rows_processed: int,
        alert_provinces_count: int,
        alerts_generated: int,
        status: str,
        message: str = "",
    ) -> None:
        """Ghi nhận (hoặc cập nhật lũy đẳng theo run_id) một phiên vận hành pipeline MLOps."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (
                    run_id, started_at, finished_at, duration_sec, mode,
                    target_month, rows_processed, alert_provinces_count,
                    alerts_generated, status, message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    finished_at = excluded.finished_at,
                    duration_sec = excluded.duration_sec,
                    rows_processed = excluded.rows_processed,
                    alert_provinces_count = excluded.alert_provinces_count,
                    alerts_generated = excluded.alerts_generated,
                    status = excluded.status,
                    message = excluded.message
                """,
                (
                    run_id.strip(),
                    started_at,
                    finished_at,
                    round(float(duration_sec), 3),
                    mode.strip(),
                    target_month.strip(),
                    int(rows_processed),
                    int(alert_provinces_count),
                    int(alerts_generated),
                    status.strip(),
                    message.strip()[:800],
                ),
            )

    def get_pipeline_runs(
        self,
        limit: int = 50,
        actor_username: str | None = None,
    ) -> pd.DataFrame:
        cols = [
            "run_id",
            "started_at",
            "finished_at",
            "duration_sec",
            "mode",
            "target_month",
            "rows_processed",
            "alert_provinces_count",
            "alerts_generated",
            "status",
            "message",
        ]
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return pd.DataFrame(columns=cols)
            return pd.read_sql_query(
                f"SELECT {', '.join(cols)} FROM pipeline_runs ORDER BY started_at DESC LIMIT ?",
                conn,
                params=[int(limit)],
            )

    def record_alert_dispatch(
        self,
        run_id: str,
        subscription_id: int | None,
        farmer_name: str,
        province: str,
        farming_type: str,
        contact_channel: str,
        target_month: str,
        pred_spei_3m: float | None,
        wmo_level: str,
        message_content: str,
        status: str,
    ) -> tuple[bool, int | None]:
        """Ghi nhận bản tin cảnh báo cá nhân hóa (lũy đẳng theo target_month + subscription_id + status)."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if subscription_id is not None:
                existing = conn.execute(
                    """
                    SELECT id FROM alert_dispatches
                    WHERE target_month = ? AND subscription_id = ? AND status = ?
                    LIMIT 1
                    """,
                    (target_month.strip(), int(subscription_id), status.strip()),
                ).fetchone()
                if existing is not None:
                    conn.execute(
                        """
                        UPDATE alert_dispatches
                        SET run_id = ?, pred_spei_3m = ?, wmo_level = ?,
                            message_content = ?, created_at = ?
                        WHERE id = ?
                        """,
                        (
                            run_id.strip(),
                            None if pred_spei_3m is None else float(pred_spei_3m),
                            wmo_level.strip(),
                            message_content,
                            now_str,
                            int(existing["id"]),
                        ),
                    )
                    conn.commit()
                    return False, int(existing["id"])

            cur = conn.execute(
                """
                INSERT INTO alert_dispatches (
                    run_id, subscription_id, farmer_name, province, farming_type,
                    contact_channel, target_month, pred_spei_3m, wmo_level,
                    message_content, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id.strip(),
                    None if subscription_id is None else int(subscription_id),
                    farmer_name.strip(),
                    province.strip(),
                    farming_type.strip(),
                    contact_channel.strip(),
                    target_month.strip(),
                    None if pred_spei_3m is None else float(pred_spei_3m),
                    wmo_level.strip(),
                    message_content,
                    status.strip(),
                    now_str,
                ),
            )
            new_id = int(cur.lastrowid)
            conn.commit()
            return True, new_id
        except sqlite3.Error:
            conn.rollback()
            return False, None
        finally:
            conn.close()

    def get_alert_dispatches(
        self,
        limit: int = 100,
        province: str | None = None,
        status: str | None = None,
        run_id: str | None = None,
        actor_username: str | None = None,
    ) -> pd.DataFrame:
        cols = [
            "id",
            "run_id",
            "subscription_id",
            "farmer_name",
            "province",
            "farming_type",
            "contact_channel",
            "target_month",
            "pred_spei_3m",
            "wmo_level",
            "message_content",
            "status",
            "created_at",
        ]
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return pd.DataFrame(columns=cols)
            query = f"SELECT {', '.join(cols)} FROM alert_dispatches WHERE 1=1"
            params: list[Any] = []
            if province and province != "Tất cả":
                query += " AND province = ?"
                params.append(province.strip())
            if status and status != "Tất cả":
                query += " AND status = ?"
                params.append(status.strip())
            if run_id:
                query += " AND run_id = ?"
                params.append(run_id.strip())
            query += " ORDER BY created_at DESC, id DESC LIMIT ?"
            params.append(int(limit))
            return pd.read_sql_query(query, conn, params=params)

    def get_mlops_summary(self, actor_username: str | None = None) -> dict[str, Any]:
        """Tổng hợp nhanh trạng thái vận hành MLOps cho Trang 4 Quản trị."""
        with self._connect() as conn:
            if actor_username is not None:
                ok, _, _ = self._verify_actor_permission(conn, actor_username, "view_system_admin")
                if not ok:
                    return {
                        "total_runs": 0,
                        "total_dispatches": 0,
                        "last_run": None,
                    }
            total_runs = int(conn.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0])
            total_dispatches = int(conn.execute("SELECT COUNT(*) FROM alert_dispatches").fetchone()[0])
            last_row = conn.execute(
                "SELECT * FROM pipeline_runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return {
            "total_runs": total_runs,
            "total_dispatches": total_dispatches,
            "last_run": dict(last_row) if last_row is not None else None,
        }

    def get_system_summary(self) -> dict[str, int]:
        """Thống kê nhanh số lượng bản ghi các bảng chính."""
        with self._connect() as conn:
            users_cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            logs_cnt = conn.execute("SELECT COUNT(*) FROM forecast_logs").fetchone()[0]
            alerts_cnt = conn.execute("SELECT COUNT(*) FROM drought_alerts").fetchone()[0]
            preds_cnt = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            audit_cnt = conn.execute("SELECT COUNT(*) FROM admin_audit_logs").fetchone()[0]
            fsub_cnt = conn.execute("SELECT COUNT(*) FROM farmer_subscriptions").fetchone()[0]
            pruns_cnt = conn.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0]
            adisp_cnt = conn.execute("SELECT COUNT(*) FROM alert_dispatches").fetchone()[0]
        return {
            "users_count": int(users_cnt),
            "forecast_logs_count": int(logs_cnt),
            "alerts_count": int(alerts_cnt),
            "predictions_count": int(preds_cnt),
            "audit_logs_count": int(audit_cnt),
            "farmer_subscriptions_count": int(fsub_cnt),
            "pipeline_runs_count": int(pruns_cnt),
            "alert_dispatches_count": int(adisp_cnt),
        }

    # ------------------------------------------------------------------
    # Các hàm tương thích ngược với bảng nghiệp vụ cũ
    # ------------------------------------------------------------------
    def upsert_predictions(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        cols = [
            "year", "month", "latitude", "longitude", "province",
            "spei3_actual", "spei3_lstm", "spei3_xgb", "spei3_rf", "spei3_ensemble",
        ]
        records = df[cols].where(pd.notnull(df[cols]), None).to_records(index=False).tolist()
        sql = """
            INSERT INTO predictions (
                year, month, latitude, longitude, province,
                spei3_actual, spei3_lstm, spei3_xgb, spei3_rf, spei3_ensemble
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(year, month, latitude, longitude) DO UPDATE SET
                province = excluded.province,
                spei3_actual = excluded.spei3_actual,
                spei3_lstm = excluded.spei3_lstm,
                spei3_xgb = excluded.spei3_xgb,
                spei3_rf = excluded.spei3_rf,
                spei3_ensemble = excluded.spei3_ensemble
        """
        with self._connect() as conn:
            conn.executemany(sql, records)
        return len(records)

    def get_predictions(
        self,
        year: int | None = None,
        month: int | None = None,
        province: str | None = None,
    ) -> pd.DataFrame:
        query = "SELECT * FROM predictions WHERE 1=1"
        params: list[Any] = []
        if year is not None:
            query += " AND year = ?"
            params.append(int(year))
        if month is not None:
            query += " AND month = ?"
            params.append(int(month))
        if province is not None and province != "Tất cả":
            query += " AND province = ?"
            params.append(province)
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def create_alert(
        self,
        target_date: str,
        province: str,
        avg_spei3: float,
        severity_level: str,
        recommended_action: str,
    ) -> tuple[bool, str]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT alert_id FROM drought_alerts WHERE target_date = ? AND province = ? AND status != 'Đã cảnh báo'",
                (target_date, province),
            )
            if cur.fetchone():
                return False, f"Đã tồn tại cảnh báo đang xử lý cho tỉnh {province} kỳ {target_date}."
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                """
                INSERT INTO drought_alerts (created_at, target_date, province, avg_spei3, severity_level, recommended_action, status)
                VALUES (?, ?, ?, ?, ?, ?, 'Mới')
                """,
                (now_str, target_date, province, float(avg_spei3), severity_level, recommended_action),
            )
        return True, f"Đã phát hành cảnh báo hạn hán cho tỉnh {province} ({target_date})."

    def get_alerts(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM drought_alerts ORDER BY alert_id DESC", conn)

    def update_alert_status(self, alert_id: int, new_status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE drought_alerts SET status = ? WHERE alert_id = ?", (new_status, int(alert_id)))

    def insert_field_report(
        self,
        province: str,
        reporter_name: str,
        observed_condition: str,
        notes: str = "",
    ) -> None:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO field_reports (submitted_at, province, reporter_name, observed_condition, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now_str, province, reporter_name.strip(), observed_condition, notes.strip()),
            )

    def get_field_reports(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM field_reports ORDER BY report_id DESC", conn)

    def insert_simulation_log(
        self,
        province: str,
        target_date: str,
        rain_delta_pct: float,
        baseline_spei3: float,
        scenario_spei3: float,
        mode: str,
    ) -> None:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO simulation_logs (created_at, province, target_date, rain_delta_pct, baseline_spei3, scenario_spei3, mode)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now_str, province, target_date, float(rain_delta_pct), float(baseline_spei3), float(scenario_spei3), mode),
            )
