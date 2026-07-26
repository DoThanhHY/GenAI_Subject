# Hướng Dẫn Sử Dụng Mô Hình mT5 Đa Nhiệm Sau Huấn Luyện (Fine-Tuned mT5-Small)

Tài liệu này hướng dẫn cách nạp (load) và chạy dự đoán (inference) với mô hình đa nhiệm dựa trên `google/mt5-small` đã được tinh chỉnh (fine-tune) để thực hiện ba tác vụ: Phân tích cảm xúc phản hồi (tiếng Bồ Đào Nha sang tiếng Việt), Sinh báo cáo bán hàng từ KPI, và Tóm tắt hiệu suất kinh doanh.

---

## 📥 Link Tải Mô Hình & Dữ Liệu Sau Huấn Luyện
Vì tệp trọng số mô hình có dung lượng lớn (1.2 GB) vượt quá giới hạn của GitHub, bạn vui lòng tải thư mục mô hình và kết quả tại liên kết dưới đây:

*   **[Link Tải Mô Hình & Outputs (Google Drive)](https://drive.google.com/drive/folders/1xCIkwk9Frj2d5pmEe5fy2C1kB0HM5OVY?usp=sharing)**

> [!IMPORTANT]
> Sau khi tải xuống, vui lòng giải nén và đặt thư mục **`mt5_small_multitask`** vào trong thư mục **`model/`** của dự án để code chạy đúng đường dẫn:
> `model/mt5_small_multitask/`

---

## 1. Cấu trúc thư mục mô hình
Mô hình sau huấn luyện được lưu trữ trong thư mục `mt5_small_multitask/` gồm các file chính sau:
*   `model.safetensors`: File lưu trọng số (weights) của mô hình.
*   `config.json` & `generation_config.json`: Cấu hình mô hình và cấu hình tham số sinh văn bản.
*   `spiece.model` & `tokenizer.json`: Dữ liệu từ vựng và bộ tách từ (tokenizer) đi kèm.
*   `tokenizer_config.json` & `special_tokens_map.json`: Cấu hình cho bộ tokenizer.

---

## 2. Cài đặt môi trường
Để chạy mô hình trên môi trường cục bộ (local) hoặc Colab mới, bạn cần cài đặt các thư viện Python cơ bản của Hugging Face:

```bash
pip install transformers >=4.45 torch sentencepiece
```

---

## 3. Hướng dẫn nạp mô hình (Load Model)
Sử dụng thư viện `transformers` của Hugging Face để tải mô hình và bộ tokenizer từ thư mục đã lưu:

```python
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Đường dẫn tới thư mục chứa mô hình sau khi giải nén
MODEL_DIR = "./model/mt5_small_multitask" 

# Tải tokenizer và model
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

# Chuyển mô hình sang GPU nếu có hỗ trợ
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

print(f"Đã nạp mô hình thành công trên thiết bị: {device}")
```

---

## 4. Định dạng Prompt đầu vào cho 3 tác vụ
Mô hình được huấn luyện theo kiến trúc **Text-to-Text (Sequence-to-Sequence)** sử dụng tiền tố tác vụ (task prefix). Đầu vào của bạn phải tuân thủ đúng cấu trúc định dạng dưới đây:

### Tác vụ 1: Phân tích cảm xúc (`phan_tich_cam_xuc`)
*   **Mô tả:** Nhận đầu vào là bình luận/đánh giá của khách hàng (chủ yếu bằng tiếng Bồ Đào Nha) và trả về nhãn cảm xúc tương ứng bằng tiếng Việt (`tích cực`, `trung tính`, hoặc `tiêu cực`).
*   **Cấu trúc Prompt:**
    ```text
    phan_tich_cam_xuc: Chỉ trả về một nhãn gồm tích cực, trung tính hoặc tiêu cực. Phản hồi: [Nội dung phản hồi của khách hàng]
    ```
*   **Ví dụ:**
    `phan_tich_cam_xuc: Chỉ trả về một nhãn gồm tích cực, trung tính hoặc tiêu cực. Phản hồi: O produto chegou rápido e é excelente.`

---

### Tác vụ 2: Sinh báo cáo bán hàng (`tao_bao_cao`)
*   **Mô tả:** Chuyển các chỉ số KPI bán hàng được tính toán bằng Pandas thành một bài báo cáo phân tích bằng tiếng Việt hoàn chỉnh, giữ nguyên số liệu đầu vào và đề xuất khuyến nghị phù hợp.
*   **Cấu trúc Prompt:**
    ```text
    tao_bao_cao: Viết báo cáo bằng tiếng Việt, giữ nguyên số liệu và có một khuyến nghị. Phạm vi: [Phạm vi thời gian/khu vực]; số đơn hàng: [Số đơn]; doanh thu: [Số tiền] BRL; số sản phẩm: [Số lượng]; giá trị đơn trung bình: [Số tiền] BRL; tỷ lệ hủy: [Phần trăm]%; điểm đánh giá trung bình: [Số sao]; tỷ lệ tích cực: [Phần trăm]%; tỷ lệ tiêu cực: [Phần trăm]%; thời gian giao trung bình: [Số ngày] ngày; tỷ lệ giao trễ: [Phần trăm]%.
    ```
*   **Ví dụ:**
    `tao_bao_cao: Viết báo cáo bằng tiếng Việt, giữ nguyên số liệu và có một khuyến nghị. Phạm vi: tháng 2018-02 trên toàn hệ thống; số đơn hàng: 6000; doanh thu: 950000.00 BRL; số sản phẩm: 7200; giá trị đơn trung bình: 158.33 BRL; tỷ lệ hủy: 1.20%; điểm đánh giá trung bình: 4.35; tỷ lệ tích cực: 82.00%; tỷ lệ tiêu cực: 9.00%; thời gian giao trung bình: 11.40 ngày; tỷ lệ giao trễ: 8.50%.`

---

### Tác vụ 3: Tóm tắt hiệu suất kinh doanh (`tom_tat`)
*   **Mô tả:** Tóm tắt ngắn gọn tình hình kinh doanh từ các chỉ số KPI bán hàng trong tối đa 90 từ bằng tiếng Việt kèm theo một khuyến nghị ngắn.
*   **Cấu trúc Prompt:**
    ```text
    tom_tat: Tóm tắt tình hình kinh doanh bằng tiếng Việt trong tối đa 90 từ và đưa ra một khuyến nghị. Phạm vi: [Phạm vi thời gian/khu vực]; số đơn hàng: [Số đơn]; doanh thu: [Số tiền] BRL; số sản phẩm: [Số lượng]; giá trị đơn trung bình: [Số tiền] BRL; tỷ lệ hủy: [Phần trăm]%; điểm đánh giá trung bình: [Số sao]; tỷ lệ tích cực: [Phần trăm]%; tỷ lệ tiêu cực: [Phần trăm]%; thời gian giao trung bình: [Số ngày] ngày; tỷ lệ giao trễ: [Phần trăm]%.
    ```
*   **Ví dụ:**
    `tom_tat: Tóm tắt tình hình kinh doanh bằng tiếng Việt trong tối đa 90 từ và đưa ra một khuyến nghị. Phạm vi: tháng 2018-02 trên toàn hệ thống; số đơn hàng: 6000; doanh thu: 950000.00 BRL; số sản phẩm: 7200; giá trị đơn trung bình: 158.33 BRL; tỷ lệ hủy: 1.20%; điểm đánh giá trung bình: 4.35; tỷ lệ tích cực: 82.00%; tỷ lệ tiêu cực: 9.00%; thời gian giao trung bình: 11.40 ngày; tỷ lệ giao trễ: 8.50%.`

---

## 5. Script chạy kiểm tra (Full Python Inference Code)

Đoạn script dưới đây minh họa cách đưa các câu prompt thuộc 3 tác vụ khác nhau vào mô hình để sinh văn bản kết quả:

```python
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_DIR = "./model/mt5_small_multitask"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device)
model.eval()

def generate_text(prompt, max_length=180):
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        max_length=256, 
        truncation=True
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            num_beams=4,              # Sử dụng beam search để cải thiện chất lượng sinh từ
            repetition_penalty=2.5,   # Hạn chế lặp từ
            length_penalty=1.0,       # Cân bằng độ dài câu sinh ra
            early_stopping=True
        )
        
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ----------------------------------------------------
# CHẠY THỬ NGHIỆM CHO TỪNG TÁC VỤ
# ----------------------------------------------------

# 1. Phân tích cảm xúc
prompt_sentiment = (
    "phan_tich_cam_xuc: Chỉ trả về một nhãn gồm tích cực, trung tính hoặc tiêu cực. "
    "Phản hồi: O produto é bom, mas o prazo de entrega estourou."
)
print("1. CẢM XÚC:", generate_text(prompt_sentiment, max_length=8))

# 2. Sinh báo cáo
prompt_report = (
    "tao_bao_cao: Viết báo cáo bằng tiếng Việt, giữ nguyên số liệu và có một khuyến nghị. "
    "Phạm vi: tháng 2018-02 trên toàn hệ thống; số đơn hàng: 6000; doanh thu: 950000.00 BRL; "
    "số sản phẩm: 7200; giá trị đơn trung bình: 158.33 BRL; tỷ lệ hủy: 1.20%; "
    "điểm đánh giá trung bình: 4.35; tỷ lệ tích cực: 82.00%; tỷ lệ tiêu cực: 9.00%; "
    "thời gian giao trung bình: 11.40 ngày; tỷ lệ giao trễ: 8.50%."
)
print("\n2. BÁO CÁO:\n", generate_text(prompt_report, max_length=180))

# 3. Tóm tắt
prompt_summary = (
    "tom_tat: Tóm tắt tình hình kinh doanh bằng tiếng Việt trong tối đa 90 từ và đưa ra một khuyến nghị. "
    "Phạm vi: tháng 2018-02 trên toàn hệ thống; số đơn hàng: 6000; doanh thu: 950000.00 BRL; "
    "số sản phẩm: 7200; giá trị đơn trung bình: 158.33 BRL; tỷ lệ hủy: 1.20%; "
    "điểm đánh giá trung bình: 4.35; tỷ lệ tích cực: 82.00%; tỷ lệ tiêu cực: 9.00%; "
    "thời gian giao trung bình: 11.40 ngày; tỷ lệ giao trễ: 8.50%."
)
print("\n3. TÓM TẮT:\n", generate_text(prompt_summary, max_length=90))
```

---

## 6. Một số lưu ý quan trọng (Best Practices)
*   **Độ dài tối đa đầu ra (`max_new_tokens`):**
    *   Tác vụ phân tích cảm xúc: Chỉ cần đặt khoảng `8` đến `12` token để mô hình sinh nhãn nhanh.
    *   Tác vụ sinh báo cáo (`tao_bao_cao`): Đặt tối thiểu `144` đến `180` token. Do báo cáo bán hàng thường chứa nhiều nội dung phân tích chi tiết, nếu đặt giá trị này quá nhỏ sẽ khiến câu văn của mô hình bị cắt cụt giữa chừng.
    *   Tác vụ tóm tắt (`tom_tat`): Nên đặt khoảng `80` đến `100` token.
*   **Tránh lặp từ:** Việc đặt tham số `repetition_penalty` từ `2.0` đến `2.5` giúp loại bỏ hoàn toàn hiện tượng lặp lại cụm từ hoặc số liệu của mô hình mT5-small khi sinh văn bản tiếng Việt dài.
*   **Giữ nguyên số liệu:** Mô hình mT5 chỉ đóng vai trò diễn giải ngôn ngữ tự nhiên. Do đó các số liệu đầu vào (tỷ lệ hủy, doanh thu, số sản phẩm,...) cần được tính toán chính xác trước từ Pandas và đưa đầy đủ vào chuỗi Prompt.
