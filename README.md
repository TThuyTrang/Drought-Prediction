# DroughtLens ĐBSCL — Hệ thống Giám sát & Dự báo Hạn hán Đồng bằng Sông Cửu Long

DroughtLens ĐBSCL là nền tảng tích hợp giám sát, dự báo và mô phỏng kịch bản hạn hán cho 13 tỉnh khu vực Đồng bằng Sông Cửu Long (ĐBSCL), dựa trên chỉ số **SPEI-3** (Standardized Precipitation-Evapotranspiration Index) và kiến trúc học máy liên lưu vực **Basin-Aware v2** (Residual ΔSPEI).

---

## 1. Web Application — DroughtLens ĐBSCL

### Mục tiêu ứng dụng
- Cung cấp công cụ trực quan hóa không gian – thời gian diễn biến hạn hán (2000–2025) trên 326 ô lưới ERA5-Land phủ kín 13 tỉnh ĐBSCL.
- Hỗ trợ chuyên viên khí tượng thủy văn mô phỏng kịch bản ngoại sinh (biến động lượng mưa thượng nguồn Mê Kông, ENSO ONI, bốc thoát hơi tiềm năng PET) và dự báo sớm SPEI-3 theo thời gian thực.
- Cung cấp phân hệ đối chứng khoa học hiệu năng mô hình và phân hệ quản trị hệ thống, phân quyền RBAC cùng kiểm toán nhật ký dự báo.

### Đối tượng sử dụng
- **Nông dân / Khách (`guest`)**: Theo dõi bản đồ hạn hán, mức độ cảnh báo WMO, khuyến nghị nông vụ và đối chiếu nghiên cứu.
- **Chuyên viên Thủy văn (`specialist`)**: Chạy dự báo, mô phỏng kịch bản lưu vực, xuất báo cáo CSV và lưu nhật ký dự báo vào SQLite.
- **Quản trị viên (`admin`)**: Giám sát sức khỏe dữ liệu/mô hình/CSDL, quản lý tài khoản & phân quyền RBAC, tra cứu/xuất/dọn nhật ký dự báo và kiểm toán hệ thống.

### Công nghệ chính
- **Frontend & Web App**: Streamlit Multipage (`st.navigation`), Plotly, GeoPandas.
- **Modeling Layer (Basin-Aware v2)**: XGBoost v2, Random Forest v2, LSTM v2 (PyTorch), Weighted Ensemble v2.
- **Data Layer**: ERA5-Land, Thượng nguồn Mê Kông, NOAA ENSO ONI (Bronze → Silver → Gold Parquet).
- **Database & Security**: SQLite (`data/drought_app.db`), PBKDF2-HMAC-SHA256 password hashing, RBAC kiểm soát kép (session + database), bảng kiểm toán `admin_audit_logs`.

### Kiến trúc tổng quan
- `app/main.py`: Điểm khởi chạy Streamlit Multipage, nạp `DatabaseManager` và thanh điều hướng.
- `app/components/`: Chủ đề giao diện (`theme.py`), thẻ KPI/WMO (`ui_cards.py`), thanh bên & xác thực (`sidebar.py`).
- `app/pages/`: 4 trang chức năng chính của hệ thống.
- `src/drought_prediction/database/db_manager.py`: Dịch vụ CSDL SQLite, xác thực, RBAC và audit logging.
- `src/drought_prediction/system_health.py`: Dịch vụ kiểm tra sức khỏe dữ liệu Gold/Silver, Model Artifacts và SQLite.
- `src/drought_prediction/models/future_forecaster.py`: Engine suy luận kịch bản thời gian thực Basin-Aware v2.

---

## 2. Hướng dẫn Khởi chạy Ứng dụng

### Bước 1: Clone repository
```bash
git clone <repository-url>
cd Drought_prediction
```

### Bước 2: Tạo virtual environment
Dự án yêu cầu Python `>= 3.13` và hỗ trợ `uv` hoặc `venv` chuẩn:
```bash
# Cách 1 (Khuyên dùng với uv)
uv venv .venv

# Cách 2 (Python chuẩn)
python3 -m venv .venv
```

### Bước 3: Kích hoạt môi trường
```bash
# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### Bước 4: Cài đặt dependencies
```bash
# Với uv (đồng bộ đúng uv.lock)
uv sync

# Hoặc với pip
pip install -e .
```

### Bước 5: Kiểm tra dữ liệu và model artifacts
Đảm bảo các tệp cốt lõi đã sẵn sàng trước khi chạy:
- Gold Data: `data/gold/gold_drought_features_basin_aware.parquet`
- Silver Data: `data/silver/silver_upstream_mekong_monthly.parquet`, `data/silver/silver_enso_oni_clean.parquet`
- Model Artifacts (`models/basin_aware_v2/`): `xgboost_basin_v2.pkl`, `random_forest_basin_v2.joblib`, `lstm_basin_v2.pt`, `lstm_x_scaler_v2.pkl`, `lstm_y_scaler_v2.pkl`, `ensemble_weights_basin_v2.json`

### Bước 6: Khởi tạo cơ sở dữ liệu (nếu cần)
Khi ứng dụng khởi động lần đầu, `DatabaseManager` tự động khởi tạo cấu trúc bảng trong `data/drought_app.db`. Nếu cần chạy lại pipeline tích hợp dữ liệu:
```bash
export PYTHONPATH=$PYTHONPATH:.
uv run python src/drought_prediction/data_processing/ensemble_pipeline.py
uv run python src/drought_prediction/database/db_manager.py
```

### Bước 7: Khởi chạy Streamlit
```bash
streamlit run app/main.py
```
*(Hoặc `uv run streamlit run app/main.py` nếu dùng `uv`.)*

> **Lưu ý bảo mật triển khai Production:** Đặt biến môi trường `DROUGHTLENS_DEMO_MODE=false` trước khi khởi chạy để tắt hoàn toàn các nút chuyển nhanh vai trò 1-click và yêu cầu đăng nhập chuẩn qua CSDL.

---

## 3. Mô tả Bốn Phân hệ Chức năng

### Trang 1 — Giám sát & Bản đồ Hạn (`app/pages/1_Giam_sat_Ban_do.py`)
- Theo dõi tình trạng hạn hán 13 tỉnh ĐBSCL theo thời gian (2000–2025) và các mốc hạn lịch sử (2016, 2020, 2024).
- Phân tích phân bố không gian đa lớp trên bản đồ GIS (SPEI-3m, độ ẩm đất SWVL1, lượng mưa, nhiệt độ) cùng 326 ô lưới ERA5-Land.
- Quan sát các chỉ số thủy văn thượng nguồn, ENSO ONI và khuyến nghị ứng phó theo chuẩn 5 cấp WMO.

### Trang 2 — Dự báo & Mô phỏng Kịch bản (`app/pages/2_Du_bao_Kich_ban.py`)
- Dự báo hạn hán kỳ tiếp theo (`t → t+1`) với 4 mô hình Basin-Aware v2 (XGBoost v2, Weighted Ensemble v2, LSTM v2, Random Forest v2).
- Mô phỏng kịch bản ngoại sinh: điều chỉnh mưa thượng nguồn Mê Kông, chỉ số ENSO ONI và bốc thoát hơi PET.
- Đối chiếu 13 tỉnh và phân tích mức độ tổn thương nhóm Ven biển (7 tỉnh) vs Nội địa (6 tỉnh).
- Lưu vết nhật ký dự báo vào bảng `forecast_logs` và xuất báo cáo kịch bản CSV.

### Trang 3 — Phân tích Hiệu năng Mô hình (`app/pages/3_Phan_tich_Hieu_nang.py`)
- Phân tích mối liên hệ thủy văn thượng nguồn Mê Kông, ENSO ONI và hạn hán hạ lưu ĐBSCL.
- Đánh giá tương quan chéo theo độ trễ (Cross-correlation lag 0–4 tháng) và nghiên cứu cắt bỏ (Ablation Study).
- Đối chứng định lượng 4 mô hình Basin-Aware v2 trên tập kiểm thử độc lập 2022–2025 (RMSE, MAE, R², Bias, WMO Accuracy & Macro-F1) và thư viện 13 biểu đồ nghiên cứu.

### Trang 4 — Quản trị Hệ thống & RBAC (`app/pages/4_Quan_tri_He_thong.py`)
- **System & Artifact Health Monitor**: Tự động kiểm tra Gold/Silver Parquet, 6 Model Artifacts và sức khỏe SQLite (kèm kiểm thử đọc/ghi rollback an toàn).
- **User Management & RBAC**: Tra cứu tài khoản (ẩn `password_hash`), tạo tài khoản mới với chính sách mật khẩu & PBKDF2-HMAC-SHA256, phân quyền và xóa tài khoản có bảo vệ quản trị viên cuối cùng và tài khoản đang đăng nhập.
- **Forecast Logs & Audit Management**: Lọc đa điều kiện, phân trang, xem chi tiết, xuất CSV (UTF-8-SIG), xóa từng bản ghi hoặc dọn toàn bộ nhật ký có xác nhận kép, kèm bảng kiểm toán `admin_audit_logs`.
- **System Information & Maintenance**: Hiển thị phiên bản môi trường, đường dẫn tài nguyên và trạng thái 5 phân hệ cốt lõi.

---

## 4. Bảng Phân quyền RBAC

| Chức năng | Guest | Specialist | Admin |
|---|:---:|:---:|:---:|
| Xem bản đồ hạn hán (Trang 1) | ✓ | ✓ | ✓ |
| Chạy dự báo (Trang 2) | ✗ | ✓ | ✓ |
| Mô phỏng kịch bản & lưu nhật ký (Trang 2) | ✗ | ✓ | ✓ |
| Xem phân tích hiệu năng mô hình (Trang 3) | ✗ | ✓ | ✓ |
| Quản lý tài khoản (Trang 4) | ✗ | ✗ | ✓ |
| Thay đổi quyền RBAC (Trang 4) | ✗ | ✗ | ✓ |
| Xem toàn bộ nhật ký dự báo & kiểm toán (Trang 4) | ✗ | ✗ | ✓ |
| Xuất / Xóa nhật ký dự báo (Trang 4) | ✗ | ✗ | ✓ |
| Kiểm tra sức khỏe hệ thống & thông tin bảo trì (Trang 4) | ✗ | ✗ | ✓ |

---

## 5. Phân cấp Hạn hán (SPEI-3)

| Giá trị SPEI-3 | Phân cấp |
| :--- | :--- |
| ≤ -2.0 | Hạn cực kỳ nặng / Hạn cực đoan |
| -2.0 đến -1.5 | Hạn rất nặng / Hạn nặng |
| -1.5 đến -1.0 | Hạn vừa |
| -1.0 đến 1.0 | Bình thường (hoặc Hạn nhẹ từ -1.0 đến -0.5 theo thang D0–D4) |
| > 1.0 | Ẩm ướt |

---

## 6. Kiểm thử

Chạy bộ kiểm thử tự động (bao gồm kiểm thử pipeline, RBAC, CRUD người dùng, nhật ký dự báo, sức khỏe hệ thống và kiểm thử giao diện Streamlit AppTest trên bản sao CSDL tạm thời):

```bash
uv run pytest tests/ -v
```

---
*Dự án được phát triển trong khuôn khổ nghiên cứu dự báo hạn hán tại ĐBSCL.*
