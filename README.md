# Dự đoán giá ô tô cũ trên dữ liệu có nhiều thuộc tính phân loại

Dự án môn Học máy – dự đoán giá chào bán ô tô cũ (hồi quy), so sánh các phương pháp mã hóa và chuẩn hóa dữ liệu.
Dataset: AutoScout24 Car Listings 2025 – Zenodo [17643343](https://zenodo.org/records/17643343), DOI `10.5281/zenodo.17643343` (giấy phép MIT theo metadata Zenodo).

Tiến độ:
- **Tuần 1:** dữ liệu, EDA, cardinality, schema, làm sạch, chia train/test theo nhóm xe (không có mô hình).
- **Tuần 2:** lưới Encoding × Scaling × Mô hình (KNN, Ridge, SVR, Random Forest) bằng GroupKFold trên train; phân tích bổ sung sai số train–validation, baseline theo fold, đường cong học tập, phần dư và độ quan trọng đặc trưng (`src/week2_extra.py`).
- **Tuần 3:** tinh chỉnh, đóng băng cấu hình, đánh giá cuối một lần trên test.
- **Cải tiến sau tuần 3** (chỉ train, CV): lọc nhãn nghi lỗi, khoảng giá 90% (conformal) và trang *Ước tính giá* trong giao diện — xem `reports/improvements_report.md`.

## Mở để báo cáo ngay (không chạy lại thí nghiệm)

Trên máy Windows đã cài giao diện, bấm đúp `XEM_KET_QUA.cmd`, hoặc chạy:

```powershell
.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

Nếu chưa có Streamlit: `.\.venv\Scripts\python -m pip install -r requirements-ui.txt`.
Giao diện sử dụng bảng/biểu đồ có sẵn, không cần tải dataset hoặc có `train.parquet`/
`test.parquet`. Khi trình bày, không chạy `main.py`, các lệnh thí nghiệm hay
`src.final_eval`; xem notebook 03–05 bằng output đã lưu nếu cần phương án dự phòng.

Rà soát ngày 23/12/2026 (sau khi thiết kế lại giao diện): **179 kiểm thử đạt** khi đã cài `requirements-ui.txt`.
Xem `TIEN_DO_TUAN3.md` để chốt các con số và giới hạn cần nói khi báo cáo.

**Kiểm thử tự động (GitHub Actions):** mỗi lần push, `.github/workflows/tests.yml` chạy pytest trên
Windows/Python 3.13 với đúng phiên bản trong các file lock. Repo không chứa `train.parquet`, nên trên GitHub 2 kiểm thử cần dữ liệu thật
được bỏ qua. Ở máy khác, nếu scikit-learn khác bản đã lưu mô hình, trang Ước tính giá chỉ hiện cảnh báo và các kiểm thử dùng mô hình thật tự bỏ qua.

## Bắt đầu nhanh (người mới clone repo, muốn tái lập dữ liệu)

Yêu cầu: Python 3.13 (3.12 trở lên), Git, khoảng 2 GB ổ đĩa trống, kết nối mạng (tải 548 MB dữ liệu từ Zenodo, một lần).

```powershell
git clone https://github.com/Matrixx2005/Car_price_analysis.git
cd Car_price_analysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py                  # tải dữ liệu, làm sạch, chia train/test, EDA, báo cáo tuần 1 (~2-5 phút)
python -m pytest -q             # kỳ vọng: tất cả đạt
python demo.py                  # in các bảng số liệu chính
```
Linux/macOS: thay `.\.venv\Scripts\Activate.ps1` bằng `source .venv/bin/activate`.

**Đã có sẵn trong repo (không cần chạy lại):** mọi bảng, biểu đồ, báo cáo của tuần 1-3 (`reports/`), notebook đã chạy (`notebooks/`), cấu hình đóng băng và dự đoán test của tuần 3.
**Được tạo khi chạy `python main.py`:** dữ liệu gốc, `data/interim/`, `data/processed/train.parquet` và `test.parquet` (không đưa lên GitHub vì lớn hoặc chứa VIN).

Sau `python main.py` bạn có thể chạy các lệnh của tuần 2-3 bên dưới (cần `train.parquet`). Lưu ý:
- Các lệnh thí nghiệm có "chữ ký" chống trộn kết quả; nếu báo chữ ký khác (ví dụ khác phiên bản thư viện), xóa file kết quả và file chữ ký tương ứng rồi chạy lại, hoặc cứ dùng kết quả có sẵn.
- **Không chạy lại `python -m src.final_eval`**: tập test đã được đánh giá một lần (file `reports/tables/week3_test_evaluation_done.json`), chương trình sẽ từ chối.
- Tái lập đúng phiên bản thư viện (Windows): `pip install -r requirements-lock.txt` (thêm `-r requirements-ui-lock.txt` cho giao diện).

## Chạy lại toàn bộ từ dataset gốc (PowerShell, Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python main.py                 # tải + kiểm MD5 + profile + clean + split + EDA + báo cáo
.\.venv\Scripts\python -m pytest -v            # unit test
# (tuỳ chọn) dựng lại notebook EDA đã chạy sẵn:
.\.venv\Scripts\python build_notebook.py
.\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
```

`main.py` chỉ điều phối; logic nằm trong `src/`. Chạy lại cho cùng kết quả (seed 42, đã kiểm tra manifest chia dữ liệu giống hệt giữa hai lần chạy).

## Tuần 2: Encoding × Scaling × Mô hình (chạy trên tập train, không dùng test)

```powershell
python -m src.experiments              # lưới 112 cấu hình x 5 fold (~10 phút); chạy tiếp được nếu bị dừng
python -m src.experiments --confirm    # xác nhận trên toàn bộ train (~16-20 phút); chạy tiếp được
python -m src.week2_analysis           # bảng tổng hợp + biểu đồ
python -m src.reporting_week2          # sinh reports/week2_report.md (tự kiểm chứng 14 phát biểu)
python -m src.week2_extra              # phân tích bổ sung (~10-20 phút, 12 lõi); --quick để chạy thử, --plots để vẽ lại hình
python -m pytest -v                    # 127 test nếu đã cài requirements-ui.txt
```
`src.week2_extra` chạy lại đúng cấu hình tốt nhất của mỗi mô hình trên cùng tập con 20.001 dòng và cùng 5 GroupKFold, ghi thêm:
sai số trên phần train và phần validation từng fold (nhận diện quá khớp/chưa khớp), baseline trung vị theo fold,
đường cong học tập (20–100 % phần train của fold, lấy nguyên nhóm xe), dự đoán ngoài fold (biểu đồ phần dư) và
permutation importance theo cột gốc. Kết quả: `reports/tables/week2_extra_*.csv`, `reports/figures/week2_extra_*.png`,
`reports/week2_extra_meta.json` (có kiểm tra MAE validation khớp với `week2_fold_results.csv`). Không đọc tập test.
Mỗi lần chạy có "chữ ký" (dữ liệu, số fold, seed, siêu tham số, phiên bản sklearn); đổi những thứ đó thì chương trình từ chối ghi tiếp vào kết quả cũ (xóa file kết quả và file chữ ký tương ứng để chạy lại từ đầu).
Xem `HUONG_DAN_TUAN2.md` (cách xử lý từng vấn đề và các lỗi đã sửa), `reports/week2_report.md` (kết quả) và `notebooks/03_week2_results.ipynb`.
Để tái lập đúng phiên bản thư viện: `pip install -r requirements-lock.txt`.

## Tuần 3: tinh chỉnh, đóng băng cấu hình, đánh giá cuối trên test

```powershell
python -m src.week3_experiments --stage all   # 4 giai đoạn CV trên train (chạy tiếp được)
python -m src.week3_select                    # đóng băng cấu hình
python -m src.final_eval                      # đánh giá test, CHỈ MỘT LẦN (chương trình từ chối lần hai)
python -m src.week3_analysis                  # bảng/biểu đồ + phân tích phần dư
python -m src.reporting_week3                 # sinh reports/week3_report.md
python -m pytest -v                           # 127 test nếu đã cài requirements-ui.txt
```
Mọi lựa chọn chỉ dựa trên CV trên train; tập test chỉ được đọc bởi `src/final_eval.py`. Xem `HUONG_DAN_TUAN3.md` và `reports/week3_report.md`.

**Phần bổ sung tuần 3 (chỉ dùng tập train; boosting chưa được đánh giá trên test, chủ ý):**
```powershell
python -m src.week3_extra --part all --jobs 14   # boosting tinh chỉnh trên toàn train, chẩn đoán overfit + độ quan trọng đặc trưng, đường cong học (~1 giờ)
python -m src.week3_extra_analysis               # bảng + biểu đồ
python -m src.reporting_week3_extra              # reports/week3_extra_report.md
```
`src.final_eval` giờ ghi từng mô hình ngay khi xong và chạy tiếp được nếu bị gián đoạn (`--status` xem tiến độ). Xem `HUONG_DAN_TUAN3_BO_SUNG.md`.

## Lưu ý: không sửa file trong `data/raw/`
Đừng mở CSV gốc bằng Excel/editor rồi lưu: kích thước/MD5 đổi, `download_dataset` sẽ báo `Existing file is NOT valid` và `main.py` dừng. Cách xử lý: đổi tên file hỏng (vd. thêm đuôi `.modified_backup`, đã được `.gitignore` chặn) rồi chạy lại `python -m src.download_dataset` để tải bản chuẩn.

## Tải dữ liệu thủ công (nếu mạng lỗi)
Tải `autoscout24_dataset_20251108.csv` (548.610.318 byte, MD5 `b23a122cc51baf7de39f449193ff0d28`) từ trang Zenodo ở trên, đặt vào `data/raw/`. File CSV lớn không được commit (xem `.gitignore`).

## Cấu trúc

| Thư mục/tệp | Nội dung |
|---|---|
| `src/download_dataset.py` | Tải streaming, `.part`, retry giới hạn, kiểm MD5, không ghi đè file hợp lệ |
| `src/load_data.py`, `src/profiling.py` | Đọc CSV, profile → `reports/dataset_profile.md` |
| `src/cleaning.py`, `src/data_validation.py` | Lọc xe cũ/EUR/giá hợp lệ, chuẩn hoá, log từng bước; kiểm tra dữ liệu |
| `src/adapters/` | `schema.py` (common schema), `autoscout24_adapter.py` (sau này thêm `vietnam_adapter.py`) |
| `src/feature_engineering.py` | `vehicle_age` (năm snapshot 2025), `make_model`, audit feature/leakage |
| `src/split_data.py` | GroupShuffleSplit theo nhóm xe (VIN ∪ dấu vân tay kỹ thuật), seed 42, 80/20 |
| `src/eda.py`, `src/reporting.py` | Bảng/biểu đồ và báo cáo Markdown sinh từ số liệu thật |
| `data/interim/` | Dữ liệu trung gian (parquet; chứa VIN nên không commit) |
| `data/processed/` | `train.parquet`, `test.parquet`, `split_manifest.csv`, `split_metadata.json` |
| `reports/` | `week1_report.md` (báo cáo chính), `cleaning_log.md`, `feature_selection.md`, `leakage_risks.md`, `data_dictionary.md`, `dataset_profile.md`, `validation_report.md`, `stats.json`, `figures/`, `tables/` |
| `notebooks/01_exploratory_data_analysis.ipynb` | EDA đầy đủ (đã chạy, có output) |

## Giao diện xem kết quả (chỉ đọc)

Không cần tải dataset hoặc chạy lại thí nghiệm. Cài riêng các thư viện giao diện:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-ui.txt
.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

Mở `http://localhost:8501`. Các trang đi theo thứ tự một dự án học máy:
**Tổng quan → 1 · Dữ liệu & EDA → 2 · Huấn luyện (Tuần 2) → 3 · Tinh chỉnh (Tuần 3)
→ 4 · Đánh giá test 🔒 → 5 · Cải tiến**, và **Ước tính giá** để dùng thử mô hình.
Mỗi trang có hàng chỉ số chính, biểu đồ tương tác (rê chuột để xem số, chọn chỉ số /
mô hình / nhóm bằng nút bấm), một câu **Nhận xét** tính từ số liệu, và mục
*Bảng số liệu & biểu đồ gốc* để tìm, sắp xếp, tải CSV gốc và xem PNG từ notebook.
Nếu thiếu file kết quả, khối tương ứng hiện cảnh báo thay vì tự chạy lại pipeline.

Mã giao diện: `app.py` (điều hướng), `views/` (mỗi trang một file), `ui/pages.py`
(nội dung các trang), `ui/estimator.py` (Ước tính giá), `ui/charts.py` (biểu đồ Altair),
`ui/theme.py` (bảng màu, định dạng số kiểu Việt Nam 1.234,5) và `.streamlit/config.toml`
(theme). Mỗi họ mô hình giữ một màu cố định trên mọi trang (HGB xanh dương, Random Forest
cam, SVR xanh ngọc, KNN vàng, Ridge hồng; mô hình không được nhấn mạnh màu xám); bảng màu
đã được kiểm tra phân biệt được với người mù màu.

`app.py` chỉ dùng các CSV/PNG/JSON trong danh sách cho phép ở `result_viewer.py`,
giới hạn đường dẫn trong `reports/` kể cả khi có liên kết trỏ ra ngoài.
Không import pipeline hoặc `src.config`, không mở `data/`, không huấn luyện,
không gọi `final_eval` và không ghi vào bảng kết quả. Các bảng `week3_test_*`
là kết quả đã xuất của lần đánh giá cuối; việc xem chúng không đọc tập test.
CV trên train và kết quả test được ghi nhãn riêng; không chọn lại mô hình
dựa trên kết quả test.

Linux/macOS: dùng `.venv/bin/python` thay cho `.\.venv\Scripts\python`.

## Thực hành tại chỗ (chỉ dùng train)

Mở `notebooks/06_thuc_hanh_nhanh.ipynb`, chọn kernel `.venv`. Notebook đã chạy
và lưu output: thống kê/vẽ phân bố, kiểm tra giao nhóm, chạy baseline + 5 mô hình,
đổi điền khuyết, đổi siêu tham số, thử scaling, GridSearchCV nhỏ, vẽ đường cong
kiểm định và phần dư. Mỗi thao tác có ô riêng để sửa khi vấn đáp.

```powershell
.\.venv\Scripts\python -m src.practice --rows 2000 --folds 3
# Dựng và chạy lại notebook thực hành nếu cần:
.\.venv\Scripts\python -X utf8 build_practice_notebook.py --execute
```

Thực hành dùng khoảng 2.000 dòng lấy theo nguyên nhóm xe từ train và 3 fold;
không đọc test, không thay cấu hình đóng băng. Kết quả minh họa nằm trong
`reports/practice/`, không thay thế các kết quả chính. Tăng số dòng/siêu tham số
có thể làm thời gian chạy tăng. Các lệnh `src.experiments --quick` và
`src.week2_extra --quick` chạy tuần tự để giảm chi phí tạo tiến trình Windows.

## Cải tiến sau tuần 3 (chỉ train, không đọc test)

```powershell
python -m src.label_noise              # lọc nhãn nghi lỗi: 5 luật x 6 (mô hình, dữ liệu) x 5 fold, chạy tiếp được (~15 phút / 16 luồng)
python -m src.intervals                # khoảng giá 90% + lưu models/price_model.joblib cho trang Ước tính giá
python -m src.reporting_improvements   # reports/improvements_report.md + 2 hình
```

- **Lọc nhãn:** luật chỉ học trên dòng train của từng fold; dòng validation không bao giờ bị bỏ. Lọc theo phần dư mô hình bỏ cả siêu xe giá thật nên làm hầu hết mô hình tệ hơn; luật tuần 1 giúp boosting trên toàn train (−1,3% MAE). Mô hình chọn ở tuần 3 không đổi.
- **Khoảng giá 90%:** conformal trên log giá, hệ số theo phân khúc giá dự đoán; độ phủ CV 90,0% (xe < 10.000 EUR từ 58% lên 87% so với một khoảng chung).
- **Trang Ước tính giá** (giao diện): cần scikit-learn đúng phiên bản trong `requirements-lock.txt`. Mô hình boosting này **chưa được đánh giá trên test**.

## Lineage
Hash raw, số dòng từng bước, quy tắc, phiên bản thư viện, seed, ngày xử lý: `data/raw/SOURCE.json`, `reports/stats.json`, `reports/tables/scope_funnel.csv`, `data/processed/split_metadata.json`.

## Quy tắc chống leakage (tuần 2 phải tuân thủ)
Imputer/scaler/encoder chỉ `fit` trên train (trong Pipeline/CV); không dùng test để chọn feature hay hyperparameter; không đưa `price_*`, VIN, id, tên người bán vào X. Chi tiết: `reports/leakage_risks.md`.

## Chạy bằng Jupyter Notebook
Xem `HUONG_DAN_JUPYTER.md` và notebook `notebooks/00_run_everything.ipynb` (chạy từng bước; các bước nặng có công tắc, kết quả của chúng đã có sẵn trong repo).
