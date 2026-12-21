# Cải tiến sau tuần 3: lọc nhãn lỗi và khoảng giá 90%

_Mọi số liệu tính từ `reports/tables/label_noise_*.csv`, `reports/tables/intervals_*.csv`, `reports/label_noise_decisions.json` và `models/price_model_meta.json`. Sinh lại bằng `python -m src.reporting_improvements`._

Toàn bộ phần này **chỉ dùng tập train** (cross-validation theo nhóm xe). Tập test đã được đánh giá đúng một lần ở tuần 3 và không được đọc lại; các kết quả test và cấu hình đóng băng của tuần 3 giữ nguyên.

> **Lưu ý:** có phát biểu ở Phụ lục A không đúng với dữ liệu; đó là kết quả thật và được nêu trong báo cáo.

## 1. Lọc nhãn nghi lỗi khỏi dữ liệu huấn luyện

**Câu hỏi.** Báo cáo tuần 3 cho thấy R² bị chi phối bởi vài nhãn giá sai. Nếu bỏ các tin có giá gần như chắc chắn sai **khỏi dòng huấn luyện**, mô hình có dự đoán tốt hơn không?

**Cách làm (chống rò rỉ).**
- Mọi luật chỉ học từ dòng train của từng fold (GroupKFold 5 fold theo nhóm xe; cùng tập con 20k và cùng các fold như tuần 3, cộng boosting trên toàn train).
- Dòng validation **không bao giờ bị bỏ**, nên MAE validation vẫn chứa nhãn lỗi và là ước lượng trung thực. Cột cuối của bảng kết quả bỏ các dòng validation lệch quá ×3 chỉ để tham khảo.
- Luật "phần dư ×k": mô hình boosting (log giá) dự đoán từng dòng train bằng GroupKFold **lồng bên trong** fold train (một chiếc xe không tự "làm chứng" cho tin đăng của chính nó); dòng có giá rao lệch quá k lần so với dự đoán bị bỏ.
- Quyết định giống tuần 3: luật chỉ thay "không lọc" nếu MAE trung bình thấp hơn **và** tốt hơn ở ít nhất 4/5 fold.
- Kiểm tra: "không lọc" tái lập đúng đến từng euro MAE của chẩn đoán tuần 3 (phát biểu I1).

![Lọc nhãn](figures/improvements_label_noise.png)

| mô hình | luật | dòng bỏ / fold | MAE CV | Δ MAE % | fold tốt hơn (/5) | Δ MAE xe ≥100k % | MAE (bỏ dòng validation lệch >×3) |
|---|---|---|---|---|---|---|---|
| Random Forest (tinh chỉnh) · tập con 20k | không lọc | 0 | 7,351.23 | 0 |  | 0 | 6,721.17 |
| Random Forest (tinh chỉnh) · tập con 20k | luật tuần 1 (×20 trung vị, 999999) | 1.60 | 7,367.68 | 0.22 | 2 | 1.22 | 6,737.27 |
| Random Forest (tinh chỉnh) · tập con 20k | phần dư ×2 | 177 | 7,637.50 | 3.89 | 4 | 13.84 | 6,982.66 |
| Random Forest (tinh chỉnh) · tập con 20k | phần dư ×3 | 37 | 7,641.92 | 3.95 | 4 | 12.87 | 6,990.62 |
| Random Forest (tinh chỉnh) · tập con 20k | phần dư ×5 | 9.20 | 7,644.30 | 3.99 | 4 | 12.87 | 7,000.50 |
| Boosting (tinh chỉnh) · toàn train | không lọc | 0 | 5,880.39 | 0 |  | 0 | 5,490.16 |
| Boosting (tinh chỉnh) · toàn train | luật tuần 1 (×20 trung vị, 999999) | 4 | 5,804.04 | -1.30 | 4 | -1.63 | 5,414.15 |
| Boosting (tinh chỉnh) · toàn train | phần dư ×5 | 33.40 | 6,038.79 | 2.69 | 1 | 5.28 | 5,644.97 |
| Boosting (tinh chỉnh) · toàn train | phần dư ×3 | 116.80 | 6,161.16 | 4.77 | 0 | 9.97 | 5,763.93 |
| Boosting (tinh chỉnh) · toàn train | phần dư ×2 | 500.80 | 6,088.55 | 3.54 | 1 | 9.50 | 5,688.76 |
| SVR (tinh chỉnh) · tập con 20k | không lọc | 0 | 7,976.83 | 0 |  | 0 | 7,237.80 |
| SVR (tinh chỉnh) · tập con 20k | luật tuần 1 (×20 trung vị, 999999) | 1.60 | 7,977.30 | 0.01 | 2 | 0.01 | 7,238.22 |
| SVR (tinh chỉnh) · tập con 20k | phần dư ×5 | 9.20 | 8,031.43 | 0.68 | 1 | 1.14 | 7,292.27 |
| Boosting (tinh chỉnh) · tập con 20k | không lọc | 0 | 6,960.11 | 0 |  | 0 | 6,236.15 |
| Boosting (tinh chỉnh) · tập con 20k | luật tuần 1 (×20 trung vị, 999999) | 1.60 | 7,082.73 | 1.76 | 1 | 3.45 | 6,391.16 |
| KNN (tinh chỉnh) · tập con 20k | không lọc | 0 | 9,153.89 | 0 |  | 0 | 8,402.28 |
| KNN (tinh chỉnh) · tập con 20k | luật tuần 1 (×20 trung vị, 999999) | 1.60 | 9,301.88 | 1.62 | 2 | 2.69 | 8,550.68 |
| KNN (tinh chỉnh) · tập con 20k | phần dư ×5 | 9.20 | 9,344.28 | 2.08 | 1 | 3.54 | 8,593.26 |
| KNN (tinh chỉnh) · tập con 20k | phần dư ×3 | 37 | 9,409.65 | 2.79 | 1 | 4.98 | 8,658.40 |
| Ridge (tinh chỉnh) · tập con 20k | không lọc | 0 | 9,440.87 | 0 |  | 0 | 8,717.77 |
| Ridge (tinh chỉnh) · tập con 20k | luật tuần 1 (×20 trung vị, 999999) | 1.60 | 9,439.10 | -0.02 | 3 | 0.02 | 8,716.22 |
| KNN (tinh chỉnh) · tập con 20k | phần dư ×2 | 177 | 9,498.68 | 3.77 | 1 | 6.66 | 8,747.57 |
| Ridge (tinh chỉnh) · tập con 20k | phần dư ×5 | 9.20 | 9,435.53 | -0.06 | 4 | 0.01 | 8,712.34 |
| Boosting (tinh chỉnh) · tập con 20k | phần dư ×5 | 9.20 | 7,448.05 | 7.01 | 0 | 11.81 | 6,727.47 |
| Ridge (tinh chỉnh) · tập con 20k | phần dư ×3 | 37 | 9,391.55 | -0.52 | 5 | -0.65 | 8,665.27 |
| Ridge (tinh chỉnh) · tập con 20k | phần dư ×2 | 177 | 9,338.38 | -1.09 | 5 | -1.46 | 8,613.03 |
| Boosting (tinh chỉnh) · tập con 20k | phần dư ×3 | 37 | 7,451.17 | 7.06 | 2 | 11.23 | 6,777.17 |
| Boosting (tinh chỉnh) · tập con 20k | phần dư ×2 | 177 | 7,309.73 | 5.02 | 2 | 12.29 | 6,642.58 |
| SVR (tinh chỉnh) · tập con 20k | phần dư ×3 | 37 | 8,062.74 | 1.08 | 3 | 1.93 | 7,323.77 |
| SVR (tinh chỉnh) · tập con 20k | phần dư ×2 | 177 | 8,105.26 | 1.61 | 1 | 2.94 | 7,364.03 |

**Quyết định theo quy tắc 4/5 fold:**

| mô hình | luật được chọn | MAE không lọc | MAE sau quyết định |
|---|---|---|---|
| Random Forest (tinh chỉnh) · tập con 20k | không lọc | 7,351.23 | 7,351.23 |
| Boosting (tinh chỉnh) · toàn train | luật tuần 1 (×20 trung vị, 999999) | 5,880.39 | 5,804.04 |
| SVR (tinh chỉnh) · tập con 20k | không lọc | 7,976.83 | 7,976.83 |
| Boosting (tinh chỉnh) · tập con 20k | không lọc | 6,960.11 | 6,960.11 |
| KNN (tinh chỉnh) · tập con 20k | không lọc | 9,153.89 | 9,153.89 |
| Ridge (tinh chỉnh) · tập con 20k | phần dư ×2 | 9,440.87 | 9,338.38 |

**Những tin bị luật phần dư ×3 đánh dấu mạnh nhất (toàn train):**

| hãng | dòng | phiên bản | năm | km | kW | giá rao | giá dự đoán (ngoài fold) | giá rao / dự đoán |
|---|---|---|---|---|---|---|---|---|
| Alfa Romeo | Tonale | 1.5 hybrid Veloce 160cv tct7 | 2,024 | 5,000 | 118 | 450 | 33,009 | 0.01 |
| Audi | 100 | [TEST] NICHT ZU VERKAUFEN | 2,025 | 123,123 | 74 | 999,999 | 24,438 | 40.92 |
| Aston Martin | DB | 4 GT Zagato Continuation | 2,019 | 190 | 276 | 4,641,000 | 160,134 | 28.98 |
| Maybach | 62 | S LANDAULET | 2,007 | 89,000 | 450 | 1,713,600 | 78,680 | 21.78 |
| Bugatti | Chiron | Sport | 2,021 | 1,800 |  | 4,500,000 | 210,447 | 21.38 |
| Audi | 100 | [TEST INSERAT] | 2,025 | 123,456 | 128 | 999,999 | 60,841 | 16.44 |
| Honda | CR-Z | 1.5i-VTEC + IMA Sport | 2,012 | 6,000 | 84 | 182,350 | 11,488 | 15.87 |
| Suzuki |  |  | 2,006 | 117,500 |  | 1,000 | 13,899 | 0.07 |
| BMW | 320 | 320d Touring | 2,001 | 26,000 | 100 | 500 | 5,662 | 0.09 |
| Audi | A7 | Sportback 45 3.0 tdi mhev Business Plus  | 2,020 | 72,000 | 170 | 420,000 | 37,866 | 11.09 |
| BMW | 420 | 420d Cabrio Aut. Sport Line | 2,015 | 122,500 | 135 | 209,950 | 19,651 | 10.68 |
| Honda | Civic | Tourer 1.6 Elegance E6 | 2,015 | 124,000 | 88 | 124,999 | 11,879 | 10.52 |

**Nhận xét.**
1. Luật phần dư bắt được nhãn sai thật (tin "[TEST] NICHT ZU VERKAUFEN" giá 999.999, giá 123.456, Audi A7 420.000 EUR, giá 450 EUR cho xe 2024) **nhưng cũng bắt cả siêu xe có giá thật** (Bugatti Chiron, Aston Martin Zagato, Maybach Landaulet): mô hình không thể dự đoán được giá của chúng nên chúng trông như "lỗi". Bỏ chúng khỏi train làm mô hình kém hẳn ở xe đắt, nên MAE chung tăng ở hầu hết mô hình.
2. Luật tuần 1 (chỉ bắt giá gấp >20 lần trung vị cùng dòng xe và giá dạng 999999) bỏ rất ít dòng và an toàn hơn; nó được chấp nhận cho boosting trên toàn train nhưng **không** giúp boosting trên tập con 20k, nên bằng chứng còn yếu.
3. Mô hình đã chọn ở tuần 3 (Random Forest tinh chỉnh) giữ nguyên "không lọc": luật phần dư tốt hơn ở 4/5 fold nhưng tệ hơn rất nhiều ở một fold (xem biểu đồ), nên MAE trung bình tăng. Đây đúng là tình huống quy tắc "MAE trung bình thấp hơn **và** 4/5 fold" được thiết kế để chặn. **Kết quả test của tuần 3 không đổi.**
4. Bài học: với dữ liệu giá có đuôi dài, "lệch xa so với dự đoán" không đồng nghĩa với "sai". Muốn làm sạch tốt hơn cần đối chiếu nguồn ngoài (ví dụ giá niêm yết) hoặc kiểm tra thủ công danh sách trên, không chỉ dựa vào mô hình.

## 2. Khoảng giá 90% (conformal prediction)

**Mục tiêu.** Thay vì một con số, đưa ra một khoảng giá mà khoảng 9/10 xe tương tự có giá nằm trong đó.

**Cách làm.** Dùng boosting (cấu hình tốt nhất tuần 3, log giá, luật lọc đã chọn ở mục 1: *luật tuần 1 (×20 trung vị, 999999)*):
- Lấy dự đoán ngoài fold trên toàn train (5 fold theo nhóm xe) và tính phần dư r = log(giá / dự đoán).
- Khoảng = [dự đoán × e^q5%, dự đoán × e^q95%], có hiệu chỉnh mẫu hữu hạn. Khoảng tỷ lệ với giá: xe đắt có khoảng rộng hơn tính theo EUR.
- Có hai cách: một cặp phân vị chung, hoặc một cặp cho mỗi phân khúc **giá dự đoán** (không dùng giá thật nên áp dụng được cho xe mới).
- **Kiểm tra trung thực:** độ phủ của fold k dùng phân vị học từ 4 fold còn lại.

![Khoảng giá](figures/improvements_intervals.png)

| cách | khoảng giá thật | n | độ phủ | độ phủ thấp nhất (fold) | độ rộng / giá dự đoán | độ rộng trung vị (EUR) |
|---|---|---|---|---|---|---|
| một khoảng chung | all | 75,457 | 0.90 | 0.90 | 0.45 | 15,170.44 |
| một khoảng chung | <10k | 6,535 | 0.59 | 0.58 | 0.45 | 2,394.10 |
| một khoảng chung | 10-20k | 10,524 | 0.89 | 0.88 | 0.45 | 7,561.68 |
| một khoảng chung | 20-40k | 26,444 | 0.94 | 0.94 | 0.45 | 12,835.90 |
| một khoảng chung | 40-80k | 18,609 | 0.94 | 0.94 | 0.45 | 25,790.15 |
| một khoảng chung | 80-160k | 10,017 | 0.94 | 0.93 | 0.45 | 47,456.10 |
| một khoảng chung | >=160k | 3,328 | 0.86 | 0.84 | 0.45 | 90,267.75 |
| theo phân khúc giá dự đoán | all | 75,457 | 0.90 | 0.89 | 0.38 | 12,727.48 |
| theo phân khúc giá dự đoán | <10k | 6,535 | 0.87 | 0.85 | 1.19 | 5,566.07 |
| theo phân khúc giá dự đoán | 10-20k | 10,524 | 0.90 | 0.90 | 0.48 | 7,912.86 |
| theo phân khúc giá dự đoán | 20-40k | 26,444 | 0.91 | 0.90 | 0.38 | 10,769.10 |
| theo phân khúc giá dự đoán | 40-80k | 18,609 | 0.90 | 0.89 | 0.35 | 20,429.49 |
| theo phân khúc giá dự đoán | 80-160k | 10,017 | 0.90 | 0.90 | 0.38 | 40,612.35 |
| theo phân khúc giá dự đoán | >=160k | 3,328 | 0.86 | 0.84 | 0.50 | 100,433.78 |

Cách được chọn: **theo phân khúc giá dự đoán** (đưa độ phủ của các khoảng giá thật về gần 90% hơn). Hệ số cuối cùng (học trên toàn bộ dự đoán ngoài fold):

| phân khúc giá dự đoán | cận dưới (× dự đoán) | cận trên (× dự đoán) |
|---|---|---|
| <10k | 0.542 | 1.730 |
| 10-20k | 0.789 | 1.269 |
| 20-40k | 0.834 | 1.209 |
| 40-80k | 0.842 | 1.197 |
| 80-160k | 0.838 | 1.221 |
| >=160k | 0.804 | 1.302 |

**Nhận xét.** Khoảng chung đạt 90% tính gộp nhưng phân bố rất lệch: xe rẻ (< 10.000 EUR) bị phủ thiếu nghiêm trọng vì sai số tương đối của chúng lớn, còn xe tầm trung bị phủ thừa. Chia theo phân khúc sửa được điều này và còn làm khoảng hẹp hơn với đa số xe. Xe ≥ 160.000 EUR vẫn hơi thiếu (xe hiếm, ít mẫu).

**Giới hạn.** Độ phủ 90% là trung bình trên các tin đăng giống phân phối train (AutoScout24, 11/2025), không phải cam kết cho từng xe; nhãn lỗi trong dữ liệu kiểm tra làm độ phủ đo được hơi thấp hơn thực tế. Mô hình boosting **chưa được đánh giá trên tập test** (tập test đã dùng một lần ở tuần 3).

## 3. Trang "Ước tính giá" trong giao diện

Mô hình ở mục 2 được huấn luyện lại trên toàn bộ train (75,452 / 75,457 dòng sau khi lọc) và lưu vào `models/price_model.joblib` (kèm `models/price_model_meta.json`: hệ số khoảng, danh sách lựa chọn cho giao diện, phiên bản scikit-learn 1.9.1).

- Mở bằng `XEM_KET_QUA.cmd` hoặc `python -m streamlit run app.py`, chọn **Ước tính giá** ở thanh bên.
- Nhập thông tin xe → giá ước tính và khoảng 90%. Giao diện cảnh báo khi đầu vào nằm ngoài khoảng 1–99% của dữ liệu huấn luyện (ngoại suy).
- Trang này cần scikit-learn đúng phiên bản đã lưu mô hình; các trang xem kết quả vẫn chỉ đọc như trước.
- MAE CV của mô hình: 5,804 EUR, MedAPE 7.4%, độ phủ khoảng 90.0%.

## Phụ lục A. Tự kiểm chứng các phát biểu

Các phát biểu được máy tính kiểm tra lại với bảng số liệu mỗi lần sinh báo cáo. "KHÔNG ĐÚNG" là kết quả thật của thí nghiệm, không phải lỗi.

| mã | phát biểu | kiểm tra với dữ liệu |
|---|---|---|
| I1 | Không lọc tái lập đúng MAE validation của chẩn đoán tuần 3 (sai khác < 1 EUR ở mọi mô hình và fold, tập con 20k) | ĐÚNG |
| I2 | Lọc theo phần dư làm MAE trung bình tệ hơn không lọc ở đa số (mô hình × ngưỡng) | ĐÚNG |
| I3 | Khi lọc theo phần dư làm MAE tệ hơn, MAE của xe ≥ 100.000 EUR tăng theo ở ít nhất 80% trường hợp | ĐÚNG |
| I4 | Mô hình được chọn ở tuần 3 (Random Forest tinh chỉnh) không được lợi từ luật lọc nào (quy tắc 4/5 fold giữ 'không lọc') | ĐÚNG |
| I5 | Với boosting trên toàn train, luật tuần 1 được chấp nhận theo quy tắc 4/5 fold | ĐÚNG |
| I6 | Cùng luật tuần 1 cũng giúp boosting trên tập con 20k (kết luận nhất quán giữa hai cỡ dữ liệu) | KHÔNG ĐÚNG |
| I7 | Khoảng theo phân khúc giữ độ phủ chung trong 89–91% (CV, từng fold dùng hệ số học từ các fold khác) | ĐÚNG |
| I8 | Khoảng theo phân khúc đưa độ phủ của mọi khoảng giá thật về gần 90% hơn khoảng chung (sai lệch trung bình nhỏ hơn) | ĐÚNG |
| I9 | Khoảng theo phân khúc hẹp hơn khoảng chung (độ rộng tương đối trung vị, mọi xe) | ĐÚNG |
| I10 | Mọi khoảng giá thật đạt độ phủ ít nhất 85% với khoảng theo phân khúc | ĐÚNG |
