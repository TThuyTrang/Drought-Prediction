
# DroughtLens

## Chạy ứng dụng

Ứng dụng yêu cầu Python 3.13 trở lên và sử dụng [uv](https://docs.astral.sh/uv/)
để quản lý môi trường và các thư viện. Tại thư mục gốc của dự án, chạy:

```powershell
uv sync --frozen
uv run --frozen python -m streamlit run app\main.py
```

Trong VS Code, chọn trình thông dịch `.venv\Scripts\python.exe` của dự án.
Không chạy lệnh `streamlit` từ môi trường Python khác: môi trường đó có thể
không có các thư viện của dự án, chẳng hạn `geopandas`. Nếu ứng dụng đã chạy
trước khi cài thư viện, hãy dừng và khởi động lại ứng dụng.
