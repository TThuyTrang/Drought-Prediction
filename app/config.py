"""Cấu hình tập trung cho ứng dụng Web DroughtLens ĐBSCL."""

from __future__ import annotations

import os

# Chế độ trình diễn (Demo Mode):
# - Mặc định là "false" (Production Mode — tắt toàn bộ nút chuyển vai trò 1-click và gợi ý mật khẩu mẫu).
# - Khi đi thuyết trình khóa luận, chỉ cần đổi "false" thành "true" (hoặc sửa thành DEMO_MODE = True)
#   hoặc chạy với biến môi trường `DROUGHTLENS_DEMO_MODE=true` để bật lại toàn bộ nút demo 1-click.
DEMO_MODE: bool = os.getenv("DROUGHTLENS_DEMO_MODE", "true").strip().lower() in ("1", "true", "yes", "on")
