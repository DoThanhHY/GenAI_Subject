# BÁO CÁO BÀI TẬP LỚN NỀN TẢNG AI TẠO SINH

## PHÂN TÍCH DỮ LIỆU, SINH BÁO CÁO BÁN HÀNG VÀ PHÂN TÍCH CẢM XÚC PHẢN HỒI KHÁCH HÀNG BẰNG mT5-SMALL

---

## THÔNG TIN SINH VIÊN

- **Nhóm:** 12
- **Thành viên:** Nguyễn Thành Trung
- **Vị trí trong nhóm:** Thành viên số 5
- **Môn học:** Nền tảng AI tạo sinh
- **Tên đề tài:** Phân tích dữ liệu và báo cáo: tạo báo cáo, tóm tắt dữ liệu bán hàng và phân tích cảm xúc từ phản hồi khách hàng
- **Dataset:** Brazilian E-Commerce Public Dataset by Olist
- **Mô hình:** `google/mt5-small`
- **Nền tảng:** Google Colab
- **Ngôn ngữ lập trình:** Python
- **Giảng viên hướng dẫn:** `[Điền tên giảng viên]`

---

# TÓM TẮT

Đề tài xây dựng một hệ thống AI tạo sinh đa nhiệm có khả năng phân tích cảm xúc phản hồi khách hàng, sinh báo cáo bán hàng từ dữ liệu có cấu trúc và tóm tắt tình hình kinh doanh. Dataset được sử dụng là Brazilian E-Commerce Public Dataset by Olist, bao gồm dữ liệu đơn hàng, sản phẩm, khách hàng, vận chuyển và đánh giá.

Hệ thống sử dụng Pandas để làm sạch, liên kết dữ liệu và tính toán các KPI. Dữ liệu sau xử lý được chuyển sang định dạng text-to-text để fine-tune mô hình `google/mt5-small`. Một checkpoint duy nhất học ba tác vụ thông qua các tiền tố `phan_tich_cam_xuc:`, `tao_bao_cao:` và `tom_tat:`.

Lần huấn luyện chính thức sử dụng 2.000 review cho mỗi lớp cảm xúc, tổng cộng 6.000 mẫu sentiment cân bằng. Toàn bộ dataset đa nhiệm có **8,008 mẫu**, được chia thành **6,406 mẫu train**, **801 mẫu validation** và **801 mẫu test**. Mô hình được full fine-tuning trong **2 epoch**.

Kết quả sentiment đạt **Accuracy 63.60%**, **Macro F1 61.63%** và **valid output rate 100.00%**. Tác vụ sinh văn bản đạt **ROUGE-1 88.04%**, **ROUGE-2 86.23%**, **ROUGE-L 86.99%**, **ROUGE-Lsum 87.00%** và **number preservation rate 66.62%**.

Phân tích sâu 80 mẫu generation cho thấy summary hoạt động tốt hơn report: **24/36 summary trùng hoàn toàn với target**, trong khi **44/44 report ngắn hơn target**. Nguyên nhân chính là lần train và đánh giá thực tế sử dụng `MAX_TARGET_LENGTH = 144`, chưa đủ cho báo cáo dài có đầy đủ phần phân tích và khuyến nghị.

**Từ khóa:** Generative AI, mT5, Olist, sentiment analysis, text generation, sales report, summarization, multi-task learning.

---

# 1. GIỚI THIỆU

## 1.1. Bối cảnh

Các hệ thống thương mại điện tử tạo ra lượng dữ liệu lớn từ đơn hàng, sản phẩm, thanh toán, vận chuyển và phản hồi khách hàng. Việc tổng hợp thủ công tốn thời gian, khó cập nhật thường xuyên và dễ xảy ra sai sót.

AI tạo sinh có thể chuyển dữ liệu có cấu trúc thành văn bản tự nhiên. Khi kết hợp với công cụ phân tích dữ liệu, mô hình có thể hỗ trợ tạo báo cáo, tóm tắt xu hướng và diễn giải kết quả kinh doanh.

## 1.2. Lý do chọn đề tài

Đề tài thể hiện nhiều nội dung quan trọng của môn học:

- Xử lý dữ liệu thực tế nhiều bảng.
- Phân tích dữ liệu bán hàng.
- Phân tích cảm xúc đa ngôn ngữ.
- Fine-tune mô hình sinh văn bản.
- Học đa nhiệm.
- Đánh giá cả phân loại và sinh văn bản.
- Kiểm tra khả năng giữ nguyên số liệu.
- Triển khai trên Google Colab.

## 1.3. Mục tiêu

1. Phân tích cảm xúc review tiếng Bồ Đào Nha.
2. Sinh nhãn cảm xúc bằng tiếng Việt.
3. Tính KPI bán hàng bằng Pandas.
4. Sinh báo cáo bán hàng bằng tiếng Việt.
5. Tóm tắt tình hình kinh doanh.
6. Dùng một checkpoint cho ba tác vụ.
7. Lưu model để tái sử dụng.
8. Đánh giá bằng nhiều metric.

## 1.4. Phạm vi

- Dataset Olist.
- Dữ liệu giai đoạn 2016–2018.
- Ba lớp cảm xúc.
- Báo cáo theo tháng, bang và danh mục.
- Fine-tuning `google/mt5-small`.
- Đầu ra bằng tiếng Việt.
- Review đầu vào chủ yếu bằng tiếng Bồ Đào Nha.
- Không sử dụng API LLM trả phí.

---

# 2. CƠ SỞ LÝ THUYẾT

## 2.1. AI tạo sinh

AI tạo sinh là nhóm mô hình có khả năng tạo nội dung mới. Trong đề tài, nội dung được tạo gồm nhãn cảm xúc, báo cáo và tóm tắt kinh doanh.

## 2.2. Transformer

Transformer sử dụng attention để mô hình hóa quan hệ giữa các token. Đây là nền tảng của T5 và mT5.

## 2.3. T5 và text-to-text

T5 đưa các tác vụ NLP về một định dạng thống nhất:

```text
văn bản đầu vào → văn bản đầu ra
```

Ví dụ:

```text
phan_tich_cam_xuc: Produto excelente
→ tích cực
```

## 2.4. mT5

mT5 là phiên bản đa ngôn ngữ của T5. `google/mt5-small` được chọn vì:

- Hỗ trợ nhiều ngôn ngữ.
- Có thể xử lý tiếng Bồ Đào Nha.
- Có thể sinh tiếng Việt.
- Phù hợp các tác vụ text-to-text.
- Nhẹ hơn các LLM 7B.
- Có thể fine-tune trên Google Colab.

## 2.5. Kiến trúc encoder–decoder

- Encoder đọc input.
- Decoder sinh output.
- Phù hợp phân loại dưới dạng sinh nhãn.
- Phù hợp tóm tắt.
- Phù hợp sinh báo cáo.

## 2.6. Học đa nhiệm

| Tác vụ | Tiền tố |
|---|---|
| Phân tích cảm xúc | `phan_tich_cam_xuc:` |
| Sinh báo cáo | `tao_bao_cao:` |
| Tóm tắt | `tom_tat:` |

## 2.7. Weak labeling

| Điểm review | Nhãn |
|---:|---|
| 1–2 | tiêu cực |
| 3 | trung tính |
| 4–5 | tích cực |

Weak labeling giúp tạo nhanh dữ liệu nhưng có thể xuất hiện trường hợp số sao không phản ánh hoàn toàn nội dung review.

## 2.8. Sinh báo cáo từ dữ liệu có cấu trúc

Pipeline được tách làm hai phần:

```text
Pandas tính KPI → mT5 diễn giải thành văn bản
```

Mô hình không được giao trực tiếp việc tính toán từ dữ liệu thô, nhờ đó giảm lỗi số học.

---

# 3. GIỚI THIỆU BÀI TOÁN

## 3.1. Tác vụ sentiment

### Input

```text
phan_tich_cam_xuc:
Chỉ trả về một nhãn gồm tích cực, trung tính hoặc tiêu cực.
Phản hồi: O produto chegou rápido.
```

### Output

```text
tích cực
```

## 3.2. Tác vụ report

Input gồm phạm vi và các KPI bán hàng. Output là một báo cáo tiếng Việt.

## 3.3. Tác vụ summary

Input tương tự report nhưng output ngắn hơn, chỉ giữ các KPI quan trọng và một khuyến nghị.

## 3.4. Yêu cầu nghiệp vụ

- Không tự thay đổi số liệu.
- Kết quả sentiment chỉ trả một nhãn.
- Báo cáo bằng tiếng Việt.
- Model có thể lưu và tải lại.
- Có metric đánh giá.

---

# 4. DỮ LIỆU OLIST

## 4.1. Tổng quan

Brazilian E-Commerce Public Dataset by Olist chứa khoảng 100.000 đơn hàng trong giai đoạn 2016–2018.

## 4.2. Các bảng sử dụng

| File | Vai trò |
|---|---|
| `olist_orders_dataset.csv` | Thời gian và trạng thái đơn |
| `olist_order_items_dataset.csv` | Giá, phí vận chuyển, sản phẩm |
| `olist_order_reviews_dataset.csv` | Điểm sao và review |
| `olist_customers_dataset.csv` | Thành phố và bang |
| `olist_products_dataset.csv` | Danh mục sản phẩm |
| `product_category_name_translation.csv` | Tên danh mục tiếng Anh |

## 4.3. Khóa liên kết

- `order_id`
- `customer_id`
- `product_id`

## 4.4. Làm sạch review

1. Điền chuỗi rỗng cho giá trị thiếu.
2. Gộp tiêu đề và nội dung review.
3. Chuẩn hóa khoảng trắng.
4. Loại review quá ngắn.
5. Giới hạn độ dài.
6. Gán nhãn từ review score.

## 4.5. Tránh nhân đôi doanh thu

Order items và review được tổng hợp theo `order_id` trước khi nối với orders và customers.

---

# 5. PHÂN TÍCH DỮ LIỆU VÀ KPI

## 5.1. Các KPI

| KPI | Ý nghĩa |
|---|---|
| `total_orders` | Số đơn duy nhất |
| `revenue` | Tổng giá sản phẩm và phí vận chuyển |
| `total_products` | Tổng sản phẩm |
| `aov` | Giá trị đơn trung bình |
| `cancelled_rate` | Tỷ lệ hủy |
| `average_review` | Điểm review trung bình |
| `positive_rate` | Tỷ lệ tích cực |
| `negative_rate` | Tỷ lệ tiêu cực |
| `average_delivery_days` | Thời gian giao trung bình |
| `late_rate` | Tỷ lệ giao trễ |

## 5.2. Công thức AOV

```text
AOV = Tổng doanh thu / Tổng số đơn hàng
```

## 5.3. Các nguồn KPI

1. Theo tháng toàn hệ thống.
2. Theo tháng và bang.
3. Theo tháng và danh mục sản phẩm.

---

# 6. THIẾT KẾ DATASET ĐA NHIỆM

## 6.1. Cấu trúc

```text
task
input_text
target_text
```

## 6.2. Sentiment

- 2.000 tích cực.
- 2.000 trung tính.
- 2.000 tiêu cực.
- Tổng: **6.000 mẫu**.

## 6.3. Report và summary

Tổng dataset đa nhiệm thực tế có **8,008 mẫu**. Sau khi trừ 6.000 sentiment, còn **2,008 mẫu generation**.

Vì mỗi nhóm KPI tạo một report và một summary, số mẫu được suy ra theo cặp:

- Report: khoảng **1,004 mẫu**.
- Summary: khoảng **1,004 mẫu**.

## 6.4. Chia dữ liệu thực tế

| Tập | Số mẫu | Tỷ lệ |
|---|---:|---:|
| Train | 6,406 | 80.00% |
| Validation | 801 | 10.00% |
| Test | 801 | 10.00% |
| **Tổng** | **8,008** | **100%** |

---

# 7. THIẾT KẾ BÁO CÁO ĐẦU RA

Target report trong lần train thực tế gồm:

- Số đơn và sản phẩm.
- Doanh thu và AOV.
- Điểm đánh giá.
- Tỷ lệ tích cực và tiêu cực.
- Thời gian giao.
- Tỷ lệ giao trễ.
- Tỷ lệ hủy.
- Một khuyến nghị.

Tuy nhiên, target dài và lần train dùng `MAX_TARGET_LENGTH = 144`, vì vậy nhiều target hoặc output report bị cắt trước khi hoàn tất.

Phiên bản cải tiến nên tăng độ dài lên 256 token và tách rõ bốn phần:

1. Tổng quan.
2. Phân tích khách hàng.
3. Phân tích vận hành.
4. Khuyến nghị.

---

# 8. KIẾN TRÚC HỆ THỐNG

```text
Olist CSV
    │
    ▼
Pandas đọc dữ liệu
    │
    ▼
Làm sạch và liên kết
    │
    ├──────────────┐
    ▼              ▼
Review          Dữ liệu bán hàng
    │              │
Gán nhãn       Tính KPI
    │              │
    └──────┬───────┘
           ▼
Dataset đa nhiệm
           │
           ▼
Tokenizer mT5
           │
           ▼
Full fine-tune mT5-small
           │
  ┌────────┼────────┐
  ▼        ▼        ▼
Sentiment Report Summary
```

---

# 9. ỨNG DỤNG MÔ HÌNH VÀ PHƯƠNG PHÁP

## 9.1. Base model

```text
google/mt5-small
```

## 9.2. Phương pháp train

```text
Full fine-tuning
```

## 9.3. Cấu hình thực tế của lần train

| Tham số | Giá trị |
|---|---:|
| Model | `google/mt5-small` |
| Kiến trúc | `encoder-decoder text-to-text` |
| Phương pháp | `full fine-tuning` |
| QUICK_MODE | `False` |
| Epoch | 2 |
| Train batch size | 4 |
| Gradient accumulation | 2 |
| Effective batch size | 8 |
| Learning rate | `0.0003` |
| Max input length | 256 |
| Max target length | 144 |
| Seed | 42 |

## 9.4. Cấu hình sinh trong lần đánh giá

```python
max_new_tokens = 144
num_beams = 2
do_sample = False
repetition_penalty = 1.1
early_stopping = True
```

## 9.5. Cấu hình đề xuất sau cải tiến

```python
MAX_INPUT_LENGTH = 320
MAX_TARGET_LENGTH = 256
max_new_tokens = 256
```

Đây là cấu hình đề xuất, chưa phải cấu hình tạo ra các metric trong báo cáo này.

---

# 10. QUY TRÌNH THỰC NGHIỆM

1. Cài thư viện.
2. Kiểm tra GPU.
3. Mount Google Drive.
4. Tải Olist từ Kaggle.
5. Đọc và làm sạch dữ liệu.
6. Tính KPI.
7. Tạo dataset đa nhiệm.
8. Chia train/validation/test.
9. Tải tokenizer và mT5-small.
10. Token hóa.
11. Tạo `Seq2SeqTrainer`.
12. Train 2 epoch.
13. Đánh giá sentiment.
14. Đánh giá generation.
15. Lưu model, metadata và kết quả.

## 10.1. Thông tin loss

Các file output được cung cấp không chứa:

- Training loss cuối.
- Validation loss tốt nhất.
- Thời gian train.
- Best epoch.

Do đó báo cáo không tự tạo các số liệu này. Cần lấy thêm `trainer_state.json` hoặc lịch sử log từ checkpoint để bổ sung.

---

# 11. KẾT QUẢ ĐÁNH GIÁ

## 11.1. Quy mô dataset

| Thông tin | Kết quả |
|---|---:|
| Tổng mẫu đa nhiệm | 8,008 |
| Mẫu sentiment | 6.000 |
| Mẫu report suy ra theo cặp | 1,004 |
| Mẫu summary suy ra theo cặp | 1,004 |
| Train | 6,406 |
| Validation | 801 |
| Test | 801 |

## 11.2. Kết quả sentiment

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 0.6360 — 63.60% |
| Macro F1 | 0.6163 — 61.63% |
| Valid output rate | 1.0000 — 100.00% |
| F1 lớp tiêu cực | Chưa được lưu |
| F1 lớp trung tính | Chưa được lưu |
| F1 lớp tích cực | Chưa được lưu |
| Confusion Matrix | Chưa được xuất trong file kết quả |

### Nhận xét

- Valid output rate đạt 100%, nghĩa là model luôn sinh một nhãn hợp lệ.
- Accuracy đạt 63,60%.
- Macro F1 đạt 61,63%.
- Macro F1 thấp hơn Accuracy, cho thấy hiệu quả giữa các lớp chưa hoàn toàn đồng đều.
- Cần lưu classification report và confusion matrix ở lần chạy tiếp theo để xác định lớp dễ nhầm nhất.

## 11.3. Kết quả generation

Tập đánh giá generation gồm **80 mẫu**:

- Report: **44 mẫu**.
- Summary: **36 mẫu**.

| Chỉ số | Kết quả |
|---|---:|
| ROUGE-1 | 0.8804 — 88.04% |
| ROUGE-2 | 0.8623 — 86.23% |
| ROUGE-L | 0.8699 — 86.99% |
| ROUGE-Lsum | 0.8700 — 87.00% |
| Number preservation rate | 0.6662 — 66.62% |

## 11.4. Phân tích theo từng tác vụ

| Chỉ số | Report | Summary |
|---|---:|---:|
| Số mẫu đánh giá | 44 | 36 |
| Giữ số liệu trung bình | 83.36% | 46.15% |
| Exact match rate | 0.00% | 66.67% |
| Số exact match | 0/44 | 24/36 |
| Độ dài output/target trung bình | 71.38% | 98.88% |

### Nhận xét

- ROUGE từ 86,23% đến 88,04% là cao.
- Target được tạo theo template ổn định nên ROUGE có thể cao hơn chất lượng thực tế.
- Number preservation toàn bộ chỉ đạt 66,62%.
- Report giữ số tốt hơn summary vì report được yêu cầu nhắc nhiều KPI hơn.
- Summary có number preservation thấp hơn do chủ động lược bớt KPI, không nhất thiết là bịa số.
- 24/36 summary trùng hoàn toàn với target.
- Không report nào exact match.
- 44/44 report ngắn hơn target.
- Report trung bình chỉ dài bằng 71.38% target.
- Giới hạn 144 token là nguyên nhân chính khiến report bị dừng giữa câu hoặc thiếu khuyến nghị.

## 11.5. Đánh giá thủ công

Chưa có file chấm thủ công. Nên chọn ít nhất 20 report và chấm theo thang 1–5:

| Tiêu chí | Điểm |
|---|---:|
| Đúng số liệu | Chưa đánh giá |
| Đủ KPI quan trọng | Chưa đánh giá |
| Mạch lạc | Chưa đánh giá |
| Đúng tiếng Việt | Chưa đánh giá |
| Có phân tích | Chưa đánh giá |
| Có khuyến nghị | Chưa đánh giá |
| Không dừng giữa câu | Chưa đánh giá |

---

# 12. VÍ DỤ KẾT QUẢ THỰC TẾ

## 12.1. Mẫu summary exact match

### Input

```text
tom_tat: Tóm tắt tình hình kinh doanh bằng tiếng Việt trong tối đa 90 từ và đưa ra một khuyến nghị. Phạm vi: tháng 2017-03 tại bang MG; số đơn hàng: 358; doanh thu: 50100.89 BRL; số sản phẩm: 412; giá trị đơn trung bình: 139.95 BRL; tỷ lệ hủy: 2.23%; điểm đánh giá trung bình: 4.23; tỷ lệ tích cực: 81.56%; tỷ lệ tiêu cực: 10.61%; thời gian giao trung bình: 11.67 ngày; tỷ lệ giao trễ: 3.07%.
```

### Target

```text
Trong tháng 2017-03 tại bang MG, doanh thu đạt 50100.89 BRL từ 358 đơn hàng. Điểm đánh giá trung bình đạt 4.23, với 81.56% phản hồi tích cực. Doanh nghiệp nên duy trì chất lượng dịch vụ và tiếp tục theo dõi các chỉ số khách hàng.
```

### Output

```text
Trong tháng 2017-03 tại bang MG, doanh thu đạt 50100.89 BRL từ 358 đơn hàng. Điểm đánh giá trung bình đạt 4.23, với 81.56% phản hồi tích cực. Doanh nghiệp nên duy trì chất lượng dịch vụ và tiếp tục theo dõi các chỉ số khách hàng.
```

### Nhận xét

- Output trùng hoàn toàn target.
- Number preservation rate của mẫu là 46.15%.
- Tỷ lệ này không đạt 100% vì summary chỉ giữ một số KPI quan trọng, không nhắc lại toàn bộ số trong input.

## 12.2. Mẫu report tháng 2018-08

### Input

```text
tao_bao_cao: Viết báo cáo bằng tiếng Việt, giữ nguyên số liệu và có một khuyến nghị. Phạm vi: tháng 2018-08 của danh mục home_appliances; số đơn hàng: 64; doanh thu: 7933.85 BRL; số sản phẩm: 65; giá trị đơn trung bình: 123.97 BRL; tỷ lệ hủy: 1.54%; điểm đánh giá trung bình: 4.22; tỷ lệ tích cực: 83.08%; tỷ lệ tiêu cực: 10.77%; thời gian giao trung bình: 8.89 ngày; tỷ lệ giao trễ: 12.31%.
```

### Target

```text
Trong tháng 2018-08 của danh mục home_appliances, hệ thống ghi nhận 64 đơn hàng và 65 sản phẩm. Tổng doanh thu đạt 7933.85 BRL, giá trị đơn hàng trung bình đạt 123.97 BRL. Điểm đánh giá trung bình là 4.22; phản hồi tích cực chiếm 83.08% và phản hồi tiêu cực chiếm 10.77%. Thời gian giao trung bình là 8.89 ngày, tỷ lệ giao trễ là 12.31% và tỷ lệ hủy là 1.54%. Doanh nghiệp nên duy trì chất lượng dịch vụ và tiếp tục theo dõi các chỉ số khách hàng.
```

### Output

```text
Trong tháng 2018-08 của danh mục home_appliances, hệ thống ghi nhận 64 đơn hàng và 65 sản phẩm. Tổng doanh thu đạt 7933.85 BRL, giá trị đơn hàng trung bình đạt 123.97 BRL. Điểm đánh giá trung bình là 4.22; phản hồi tích cực chiếm 83.08% và phản hồi tiêu cực chiếm 10.77%. Thời gian giao trung bình là 8.89 ngày, tỷ lệ giao trễ
```

### Nhận xét

- Model giữ được 83.33% số liệu đầu vào.
- Output dừng ở cụm “tỷ lệ giao trễ”.
- Model chưa sinh giá trị giao trễ, tỷ lệ hủy và khuyến nghị.
- Đây là ví dụ trực tiếp cho hạn chế của `max_new_tokens = 144`.

## 12.3. Ví dụ sentiment

Output demo sentiment không được lưu trong các file kết quả đã cung cấp. Vì vậy báo cáo không tự tạo ví dụ dự đoán sentiment. Có thể chạy lại PHẦN 19 trong notebook và chèn output thật vào đây.

---

# 13. CÁC KHÁM PHÁ VÀ ĐÓNG GÓP

## 13.1. Một model cho ba tác vụ

Một checkpoint mT5 thực hiện sentiment, report và summary.

## 13.2. Cân bằng sentiment quan trọng

2.000 review mỗi lớp giúp hạn chế thiên lệch về lớp tích cực.

## 13.3. Pandas nên chịu trách nhiệm tính KPI

```text
Pandas tính toán → mT5 diễn giải
```

Cách này đáng tin cậy hơn việc yêu cầu model tự tính từ dữ liệu thô.

## 13.4. Summary phù hợp với model nhỏ hơn report dài

Kết quả cho thấy 66,67% summary exact match, trong khi toàn bộ report đều ngắn hơn target. Điều này cho thấy mT5-small xử lý tốt các đoạn ngắn, nhưng gặp khó khăn với báo cáo dài khi bị giới hạn token.

## 13.5. ROUGE chưa đủ để đánh giá báo cáo

ROUGE cao nhưng report vẫn bị cắt. Vì vậy cần kết hợp:

- ROUGE.
- Number preservation.
- Structure complete rate.
- Extra number rate.
- Đánh giá thủ công.

## 13.6. Độ dài target ảnh hưởng trực tiếp chất lượng

Kết quả thực nghiệm chứng minh 144 token không đủ cho report. Tăng lên 256 token là hướng cải thiện cần ưu tiên.

---

# 14. HẠN CHẾ

1. Nhãn sentiment được suy ra từ số sao.
2. Target report được tạo theo template.
3. Accuracy sentiment mới đạt 63,60%.
4. Macro F1 mới đạt 61,63%.
5. Number preservation chỉ đạt 66,62%.
6. Tất cả report đánh giá đều ngắn hơn target.
7. mT5-small chưa được instruction-tune.
8. Không có training loss và validation loss trong output.
9. Không có F1 từng lớp và confusion matrix trong output.
10. Chưa đánh giá thủ công.
11. Chưa có extra number rate để phát hiện số model tự thêm.
12. Cách chia ngẫu nhiên có nguy cơ để report và summary cùng KPI nằm ở hai tập khác nhau.

---

# 15. HƯỚNG PHÁT TRIỂN

1. Tăng `MAX_INPUT_LENGTH` lên 320.
2. Tăng `MAX_TARGET_LENGTH` và `max_new_tokens` lên 256.
3. Train lại target report bốn phần.
4. Chia dữ liệu theo `group_id`.
5. Lưu `trainer_state.json`.
6. Xuất classification report.
7. Lưu confusion matrix dưới dạng PNG.
8. Bổ sung extra number rate.
9. Bổ sung exact KPI match rate.
10. Bổ sung structure complete rate.
11. Gán nhãn thủ công một phần review.
12. So sánh với mT5-base hoặc Mistral-7B QLoRA.
13. Tăng đa dạng target report.
14. Tích hợp FastAPI và dashboard.

---

# 16. KẾT LUẬN

Mô hình `google/mt5-small` đã được full fine-tuning để thực hiện ba tác vụ trong một checkpoint. Dataset thực tế có 8,008 mẫu, gồm 6.000 mẫu sentiment cân bằng và 2,008 mẫu generation.

Kết quả sentiment đạt Accuracy 63.60%, Macro F1 61.63% và valid output rate 100%. Tác vụ generation đạt ROUGE-L 86.99%, ROUGE-Lsum 87.00% và number preservation 66.62%.

Mô hình hoạt động tốt với summary ngắn, thể hiện qua 24/36 mẫu exact match. Tuy nhiên, 44/44 report đều ngắn hơn target, chứng minh giới hạn 144 token chưa phù hợp với báo cáo dài. Bản hiện tại đủ để chứng minh quy trình fine-tuning đa nhiệm, nhưng cần tăng target lên 256 token và train lại để tạo báo cáo hoàn chỉnh hơn.

---


# 17. NGUỒN KẾ THỪA, PHẦN TỰ PHÁT TRIỂN VÀ ĐÓNG GÓP

## 17.1. Tuyên bố sử dụng mã nguồn, mô hình và công cụ có sẵn

Đề tài không huấn luyện mô hình từ đầu. Nhóm sử dụng checkpoint tiền huấn luyện
`google/mt5-small` từ Hugging Face làm base model, sau đó xây dựng dữ liệu và
full fine-tuning cho ba tác vụ của đề tài.

| Thành phần | Nguồn | Cách sử dụng | Phần nhóm tự phát triển hoặc điều chỉnh |
|---|---|---|---|
| Base model `google/mt5-small` | Hugging Face / Google | Tải trọng số pretrained | Thiết kế ba tác vụ, tiền tố, dữ liệu và fine-tuning đa nhiệm |
| Olist Dataset | Kaggle / Olist | Dữ liệu thương mại điện tử gốc | Làm sạch, nối bảng, chống nhân đôi và tạo KPI |
| Transformers | Hugging Face | Tokenizer, model, Trainer | Cấu hình train, generate và lưu checkpoint |
| Datasets | Hugging Face | Quản lý và token hóa dataset | Chuyển DataFrame thành dataset đa nhiệm |
| Pandas, NumPy | Cộng đồng Python | Xử lý dữ liệu và tính toán | Logic tổng hợp đơn hàng, review và KPI |
| scikit-learn | Cộng đồng Python | Accuracy, F1, classification report, confusion matrix | Chuẩn hóa nhãn và đánh giá ba lớp |
| Evaluate / ROUGE | Hugging Face | Đánh giá độ tương đồng văn bản | Kết hợp với metric giữ số liệu |
| Google Colab | Google | Môi trường GPU | Tổ chức notebook chạy tuần tự và lưu Drive |

## 17.2. Phần nhóm tự xây dựng

Các phần không lấy nguyên từ một dự án có sẵn mà được xây dựng hoặc điều chỉnh
cho đề tài gồm:

1. Quy trình liên kết sáu bảng dữ liệu Olist.
2. Tổng hợp order items và review theo `order_id` trước khi merge.
3. Quy tắc tạo ba nhãn sentiment từ review score.
4. Lấy mẫu cân bằng 2.000 review cho mỗi lớp.
5. Tính KPI theo tháng, tháng-bang và tháng-danh mục.
6. Chuyển ba tác vụ về định dạng text-to-text thống nhất.
7. Thiết kế tiền tố `phan_tich_cam_xuc:`, `tao_bao_cao:` và `tom_tat:`.
8. Xây dựng target report và summary bằng tiếng Việt.
9. Fine-tuning và lưu checkpoint trên Google Drive.
10. Đánh giá kết hợp Accuracy, Macro F1, ROUGE và number preservation.
11. Phân tích sâu output report và summary từ file generation evaluation.
12. Xuất kết quả kỹ thuật sang TXT, Markdown và HTML dễ đọc.

## 17.3. Đóng góp của thành viên số 5

| Hạng mục | Nội dung thực hiện | Sản phẩm bàn giao |
|---|---|---|
| Nghiên cứu mô hình | Tìm hiểu mT5 và kiến trúc text-to-text đa ngôn ngữ | Phần cơ sở lý thuyết trong báo cáo |
| Xử lý dữ liệu | Làm sạch review, tạo nhãn, tính KPI | Các cell xử lý Olist trong notebook |
| Thiết kế dữ liệu | Tạo sentiment, report và summary dataset | Bộ dữ liệu đa nhiệm |
| Huấn luyện | Full fine-tuning `google/mt5-small` | Model và checkpoint |
| Đánh giá | Accuracy, Macro F1, ROUGE, giữ số liệu | JSON, CSV và báo cáo kết quả |
| Phân tích lỗi | Phân tích report bị cắt và summary exact match | Mục nhận xét thực nghiệm |
| Tài liệu | README và phần báo cáo mô hình 5 | TXT, Markdown và LaTeX |

## 17.4. Bảng đóng góp chung của nhóm

Nhóm cần thay các ô còn trống trước khi nộp.

| STT | Thành viên | Mô hình / công việc chính | Sản phẩm bàn giao | Tỷ lệ đóng góp |
|---:|---|---|---|---:|
| 1 | `[Điền]` | Mô hình 1 | `[Điền]` | `[Điền]%` |
| 2 | `[Điền]` | Mô hình 2 | `[Điền]` | `[Điền]%` |
| 3 | `[Điền]` | Mô hình 3 | `[Điền]` | `[Điền]%` |
| 4 | `[Điền]` | Mô hình 4 | `[Điền]` | `[Điền]%` |
| 5 | Nguyễn Thành Trung | mT5-small đa nhiệm | Notebook, model, metric và phần báo cáo mT5 | `[Nhóm thống nhất]%` |
| 6 | `[Điền]` | Mô hình 6 | `[Điền]` | `[Điền]%` |

> Tổng tỷ lệ đóng góp phải bằng 100% và được cả nhóm thống nhất.

---

# 18. QUY TRÌNH SUY LUẬN, DEMO VÀ MINH CHỨNG

## 18.1. Quy trình prediction/inference

### Sentiment

```text
Review tiếng Bồ Đào Nha
→ thêm tiền tố phan_tich_cam_xuc:
→ tokenizer
→ model.generate(max_new_tokens=8)
→ decode
→ chuẩn hóa nhãn
→ tích cực / trung tính / tiêu cực
```

### Report và summary

```text
CSV Olist
→ Pandas tính KPI
→ chuyển KPI thành input_text
→ thêm tiền tố tao_bao_cao: hoặc tom_tat:
→ tokenizer
→ model.generate()
→ decode
→ báo cáo hoặc tóm tắt tiếng Việt
```

## 18.2. Các minh chứng cần có trong thư mục output

Notebook hoàn thiện được bổ sung để xuất các file sau:

| File | Nội dung |
|---|---|
| `sentiment_predictions_mt5.csv` | Nhãn thật, nhãn dự đoán và output gốc |
| `sentiment_classification_report_mt5.csv` | Precision, Recall và F1 từng lớp |
| `confusion_matrix_mt5.csv` | Số liệu ma trận nhầm lẫn |
| `confusion_matrix_mt5.png` | Hình Confusion Matrix |
| `trainer_history_mt5.csv` | Log loss và learning rate |
| `training_curves_mt5.png` | Biểu đồ train/eval loss |
| `generation_quality_extended_mt5.csv` | Metric mở rộng cho từng output |
| `generation_quality_summary_mt5.json` | Tổng hợp metric mở rộng |
| `manual_evaluation_20_samples.csv` | Phiếu chấm thủ công 20 mẫu |
| `demo_inference_mt5.txt` | Kết quả demo inference |

## 18.3. Kịch bản demo đề xuất

1. Mở sẵn notebook và Google Drive.
2. Không chạy lại quá trình train trong buổi trình bày.
3. Tải model đã lưu.
4. Chạy một review tích cực.
5. Chạy một review tiêu cực.
6. Chọn một dòng KPI và sinh report.
7. Chọn cùng KPI và sinh summary.
8. Mở Confusion Matrix và bảng metric.
9. Chỉ ra một report bị cắt để trình bày hạn chế.
10. Kết thúc bằng hướng cải thiện từ 144 lên 256 token.

## 18.4. Dòng kết quả của mô hình 5 cho bảng so sánh sáu mô hình

| Tiêu chí | Mô hình 5 |
|---|---|
| Model | `google/mt5-small` |
| Kiến trúc | Encoder-decoder đa ngôn ngữ |
| Phương pháp train | Full fine-tuning |
| Số tác vụ | 3 |
| Tổng mẫu | 8.008 |
| Accuracy | 63,60% |
| Macro F1 | 61,63% |
| Valid output | 100% |
| ROUGE-1 | 88,04% |
| ROUGE-2 | 86,23% |
| ROUGE-L | 86,99% |
| Number preservation | 66,62% |
| Điểm mạnh | Một checkpoint cho cả phân loại và sinh văn bản |
| Hạn chế | Report dài bị cắt do giới hạn 144 token |

## 18.5. Danh sách hồ sơ bàn giao

| Hạng mục | Trạng thái |
|---|---|
| Notebook Colab | Đã có |
| README hướng dẫn chạy | Đã có |
| Báo cáo Markdown | Đã có |
| Báo cáo LaTeX | Được tạo từ bản hoàn thiện |
| Báo cáo PDF | Được biên dịch từ LaTeX |
| Model và checkpoint | Cần kiểm tra quyền truy cập Drive |
| Metric JSON/CSV | Đã có |
| Confusion Matrix | Chạy notebook bổ sung để xuất |
| Loss curve | Chạy notebook bổ sung để xuất |
| Đánh giá thủ công | Cần tự chấm |
| Bảng so sánh 6 mô hình | Cần số liệu của 5 thành viên còn lại |
| Slides | Nhóm cần hoàn thiện |
| Link GitHub/Colab công khai | Nhóm cần thiết lập |
| Bảng đóng góp 6 thành viên | Nhóm cần thống nhất |
| Xác nhận nhóm 6 người | Cần xác nhận với giảng viên |

---


# 19. FILE ĐẦU RA

## 17.1. File được dùng để điền báo cáo

- `project_metadata_mt5.json`
- `generation_evaluation_mt5.csv`
- `generation_evaluation_mt5.xlsx`

## 17.2. Model

```text
MyDrive/GenAI_Olist_mT5/model/mt5_small_multitask/
```

## 17.3. Checkpoint

```text
MyDrive/GenAI_Olist_mT5/checkpoints/mt5_small/
```

## 17.4. Output

```text
MyDrive/GenAI_Olist_mT5/outputs/
```

---

# 20. TÀI LIỆU THAM KHẢO

1. Linting Xue và cộng sự, **mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer**, 2020.  
   https://arxiv.org/abs/2010.11934

2. Google, **google/mt5-small Model Card**.  
   https://huggingface.co/google/mt5-small

3. Olist, **Brazilian E-Commerce Public Dataset by Olist**.  
   https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

4. Hugging Face, **Trainer and Seq2SeqTrainer Documentation**.  
   https://huggingface.co/docs/transformers/main_classes/trainer

5. Colin Raffel và cộng sự, **Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer**.  
   https://arxiv.org/abs/1910.10683

---

# PHỤ LỤC A — CẤU HÌNH THỰC TẾ

```python
QUICK_MODE = False

MODEL_NAME = "google/mt5-small"

NUM_EPOCHS = 2
MAX_INPUT_LENGTH = 256
MAX_TARGET_LENGTH = 144

TRAIN_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 3e-4

EVAL_SENTIMENT_SAMPLES = 500
EVAL_GENERATION_SAMPLES = 80

SEED = 42
```

---

# PHỤ LỤC B — CẤU HÌNH CẢI TIẾN ĐỀ XUẤT

```python
MAX_INPUT_LENGTH = 320
MAX_TARGET_LENGTH = 256
max_new_tokens = 256
```

---

# PHỤ LỤC C — CHECKLIST

- [x] Train với `QUICK_MODE = False`.
- [x] Có 2.000 review mỗi lớp.
- [x] Train 2 epoch.
- [x] Có Accuracy.
- [x] Có Macro F1.
- [x] Có ROUGE.
- [x] Có number preservation rate.
- [x] Có 80 mẫu generation.
- [ ] Có training loss theo epoch.
- [ ] Có validation loss theo epoch.
- [ ] Có F1 từng lớp.
- [ ] Có confusion matrix được lưu.
- [ ] Có đánh giá thủ công.
- [ ] Train lại với 256 target token.
