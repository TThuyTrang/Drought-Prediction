"""Tiện ích CLI cho quản trị viên: kiểm tra hoặc đặt lại mật khẩu 3 tài khoản mẫu trong SQLite.

Cách dùng:
    # Xem trạng thái 3 tài khoản hiện có (không thay đổi DB):
    uv run python scripts/reset_demo_passwords.py --show

    # Đặt lại mật khẩu về bộ mật khẩu kiểm thử thủ công (băm PBKDF2-HMAC-SHA256):
    uv run python scripts/reset_demo_passwords.py --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for entry in (str(PROJECT_ROOT), str(SRC_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from drought_prediction.database.db_manager import DEMO_ACCOUNTS, DatabaseManager, ROLE_LABELS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kiểm tra hoặc đặt lại mật khẩu 3 tài khoản mẫu trong data/drought_app.db."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Hiển thị trạng thái 3 tài khoản (không thay đổi dữ liệu).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Đặt lại mật khẩu 3 tài khoản mẫu về mật khẩu kiểm thử mặc định.",
    )
    args = parser.parse_args()

    db = DatabaseManager(db_path=PROJECT_ROOT / "data" / "drought_app.db")

    if args.reset:
        print("=== ĐẶT LẠI MẬT KHẨU 3 TÀI KHOẢN KIỂM THỬ (PBKDF2-HMAC-SHA256) ===")
        for acc in DEMO_ACCOUNTS:
            uname = acc["username"]
            pw = acc["password"]
            role = acc["role"]
            existing = db.get_user_by_username(uname)
            if existing is None:
                ok, msg = db.create_user(
                    username=uname,
                    full_name=acc["full_name"],
                    password=pw,
                    role=role,
                    organization=acc["organization"],
                    enforce_password_policy=False,
                )
            else:
                ok, msg = db.reset_user_password(uname, pw, enforce_policy=False)
            status = "OK" if ok else "LỖI"
            print(f"[{status}] {uname:<18} | Vai trò: {ROLE_LABELS[role]:<22} | Mật khẩu: {pw}")
            if not ok:
                print(f"     Chi tiết: {msg}")
        return

    print("=== TRẠNG THÁI 3 TÀI KHOẢN KIỂM THỬ TRONG data/drought_app.db ===")
    for acc in DEMO_ACCOUNTS:
        uname = acc["username"]
        user = db.get_user_by_username(uname)
        if user:
            auth_default = db.authenticate_user(uname, acc["password"]) is not None
            pw_note = acc["password"] if auth_default else "(đã đổi so với mặc định — dùng --reset để đặt lại)"
            print(
                f"- {uname:<18} | {user['role_label']:<22} | {user['full_name']} | Mật khẩu kiểm thử: {pw_note}"
            )
        else:
            print(f"- {uname:<18} | CHƯA TỒN TẠI (chạy --reset để khởi tạo)")
    print("\nGợi ý: chạy `uv run python scripts/reset_demo_passwords.py --reset` nếu cần đặt lại mật khẩu kiểm thử.")


if __name__ == "__main__":
    main()
