@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Chưa có môi trường .venv. Xem hướng dẫn cài trong README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import streamlit, pandas" >nul 2>&1
if errorlevel 1 (
    echo Cài thư viện giao diện trước bằng lệnh:
    echo .venv\Scripts\python -m pip install -r requirements-ui.txt
    pause
    exit /b 1
)
echo Đang mở giao diện tại http://localhost:8501
echo Nếu giao diện đã chạy, mở địa chỉ trên trong trình duyệt.
echo Nhấn Ctrl+C để dừng.
".venv\Scripts\python.exe" -X utf8 -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 pause
endlocal
