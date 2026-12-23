# Tiến độ Tuần 3: đã hoàn tất, sẵn sàng trình bày kết quả

Cập nhật sau rà soát ngày **20/11/2026**. Dự án đã có đầy đủ dữ liệu/EDA,
thí nghiệm tuần 2, tinh chỉnh và đánh giá cuối tuần 3, phần bổ sung và giao
diện chỉ đọc. Chưa có slide thuyết trình trong repo; nếu môn học yêu cầu
slide thì cần chuẩn bị riêng.

## Đã kiểm tra

- **127 kiểm thử đạt** (21/12/2026): 85 kiểm thử dự án, 9 kiểm thử giao diện, 5 kiểm thử thực hành và 28 kiểm thử phần cải tiến, sau khi cài `requirements-ui.txt`.
- **Cải tiến sau tuần 3** (chỉ train): lọc nhãn lỗi, khoảng giá 90%, trang Ước tính giá — xem `reports/improvements_report.md`. Kết quả test tuần 3 giữ nguyên.
- Thư viện đang cài không có xung đột phụ thuộc theo `pip check`.
- Tuần 2: 112 cấu hình × 5 fold; xác nhận toàn train: 12 cấu hình × 5 fold.
- Tuần 3: 124 cấu hình × 5 fold; boosting: 69 cấu hình × 5 fold. Không trùng khóa cấu hình/fold, không thiếu chỉ số MAE/RMSE/R²/MedAPE trong các kết quả này.
- Mã băm của train và kết quả CV tuần 3 khớp cấu hình đóng băng. Mô hình được chọn khớp giữa cấu hình, bảng test và file đánh dấu đánh giá.
- 43 bảng CSV và 24 biểu đồ PNG trong giao diện đều đọc được. Các liên kết Markdown trong README, hướng dẫn và báo cáo đều trỏ tới file có sẵn.
- Notebook 01, 03, 04, 05 đã có output, không có output lỗi thực thi được lưu. Notebook 00 và 02 là công cụ chạy quy trình/huấn luyện, chưa có output lưu sẵn.
- Notebook 06 đã chạy đủ 9 ô code trên tập con 2.001 dòng train, 3 fold, không có output lỗi. Có các thao tác thực hành đổi điền khuyết/siêu tham số, GridSearchCV nhỏ, vẽ đường cong kiểm định và phần dư.
- Chạy thử baseline và 5 mô hình mặc định trên tập con train: đều thành công. `src.experiments --quick` và `src.week2_extra --quick` cũng chạy thành công; chế độ quick dùng một tiến trình.

Rà soát kết quả đã xuất, kiểm tra mã băm train và chạy bài thực hành nhỏ trên
tập con train; **không mở lại `test.parquet`, không chạy lại lưới thí nghiệm
chính và không chạy đánh giá test**. File
`reports/tables/week3_test_evaluation_done.json` ghi nhận lần đánh giá cuối
lúc `2026-11-06T20:45:01`; không chạy lại `src.final_eval`.

## Mở để báo cáo

1. Bấm đúp `XEM_KET_QUA.cmd`, hoặc chạy `.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1`.
2. Vào `http://localhost:8501`. Trình bày theo thứ tự các trang ở thanh bên: Tổng quan → 1 · Dữ liệu & EDA → 2 · Huấn luyện → 3 · Tinh chỉnh → 4 · Đánh giá test → 5 · Cải tiến → Ước tính giá (sai số theo nhóm và phần dư nằm ở trang 2–4).
3. Nếu không chạy được giao diện, mở output đã lưu của notebook 03–05 hoặc các báo cáo `reports/week2_report.md`, `reports/week3_report.md`, `reports/week3_extra_report.md`.
4. Khi trình bày không chạy `main.py`, không bấm Run All notebook 00 và không chạy lại thí nghiệm.

## Những con số cần nắm

| Nội dung | Kết quả và cách diễn giải |
|---|---|
| Dữ liệu | 118.382 tin gốc → 94.266 tin xe cũ hợp lệ; train 75.457, test 18.809 |
| Chia dữ liệu | Theo nhóm VIN/dấu vân tay; giao nhóm train/test bằng 0 theo khóa nhóm đã dựng, vẫn có hạn chế phát hiện trùng khi thiếu VIN |
| Baseline | MAE test của trung vị giá train: 33.580,97 EUR |
| Mô hình được chọn trước khi xem test | RF tinh chỉnh: MAE test 7.060,59 EUR; R² 0,5103; MedAPE 9,25% |
| RF mặc định | MAE test 6.557,12 EUR, thấp hơn RF tinh chỉnh; đó là kết quả quan sát, không chọn lại mô hình sau khi xem test |
| Boosting | MAE CV toàn train 5.880,39 EUR; RF mặc định cùng phạm vi CV là 6.276,04 EUR. Boosting đã được tinh chỉnh, RF so sánh là mặc định; boosting chưa được đánh giá test |

## Điểm giáo viên có thể hỏi

- **Sao RF tinh chỉnh thua mặc định?** Siêu tham số được chọn trên tập con 20.001 dòng. Đường cong học bổ sung ủng hộ giả thuyết rằng cấu hình đó không còn tối ưu khi có nhiều dữ liệu hơn; đây không phải bằng chứng loại trừ mọi nguyên nhân khác.
- **Vì sao R² chỉ khoảng 0,51?** Sai số bình phương bị một số điểm cực lớn chi phối. Bỏ một nhãn nghi lỗi làm R² tăng lên khoảng 0,87, nhưng đó chỉ là phân tích độ nhạy; báo cáo chính vẫn giữ toàn test.
- **Có thể kết luận boosting tốt nhất không?** Chỉ nói nó có kết quả CV tốt trong thiết kế bổ sung. Chưa có đánh giá test độc lập; lựa chọn tốt nhất sau nhiều cấu hình có thể làm CV lạc quan.
- **Phụ lục có dòng “KHÔNG ĐÚNG” có phải lỗi?** Đó là giả thuyết không được dữ liệu ủng hộ, không phải kiểm thử phần mềm thất bại. Tuần 3 có W3/W5/W6/W10; phần bổ sung có X4/X5/X6.
- **Dùng được ngay cho Việt Nam không?** Chưa: dữ liệu là giá chào bán bằng EUR trên thị trường châu Âu, thiên về xe cao cấp; cần dữ liệu Việt Nam và đánh giá độc lập.

Chưa đối chiếu với rubric/chấm điểm của môn học vì repo không có tài liệu
yêu cầu đó. Trước buổi báo cáo nên mở thử giao diện trên đúng máy trình bày
và chuẩn bị slide nếu giáo viên yêu cầu; không cần chạy lại mô hình.
