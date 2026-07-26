================================================================================
HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY CHƯƠNG TRÌNH
ĐỀ TÀI: PHÂN TÍCH DỮ LIỆU, SINH BÁO CÁO, KHUYẾN NGHỊ
VÀ PHÂN TÍCH CẢM XÚC TỪ DỮ LIỆU OLIST
MÔ HÌNH: Qwen/Qwen2.5-0.5B-Instruct + LoRA
THÀNH VIÊN SỐ 6: CHU ĐĂNG TUẤN
================================================================================

1. GIỚI THIỆU
-------------------------------------------------------------------------------

Chương trình xây dựng một hệ thống GenAI đa nhiệm dựa trên mô hình:

Qwen/Qwen2.5-0.5B-Instruct

Mô hình được tinh chỉnh bằng LoRA để thực hiện ba tác vụ:

1. Phân tích cảm xúc phản hồi khách hàng:
   - tích cực
   - trung tính
   - tiêu cực

2. Sinh báo cáo kinh doanh từ KPI đã được Pandas tính toán.

3. Sinh đúng ba khuyến nghị kinh doanh dựa trên KPI.

Ngoài mô hình Qwen, chương trình sử dụng baseline:

TF-IDF + Logistic Regression

Baseline dùng để so sánh kết quả phân loại cảm xúc với mô hình Qwen.

Notebook chính trong project:

CDT_GenAI_Olist_Qwen2_5_0_5B_LoRAipynb.json

Lưu ý:
File trên có cấu trúc notebook Jupyter mặc dù phần mở rộng hiện tại là .json.
Có thể đổi tên thành:

CDT_GenAI_Olist_Qwen2_5_0_5B_LoRA.ipynb

để mở trực tiếp bằng Google Colab.

Chương trình không sử dụng API trả phí.
Mô hình được tải từ Hugging Face và fine-tune bằng LoRA trên Google Colab.


2. THÔNG TIN THÀNH VIÊN
-------------------------------------------------------------------------------

Nhóm: 12
Thành viên số 6: Chu Đăng Tuấn
Vai trò: Xây dựng mô hình Qwen2.5-0.5B-Instruct đa nhiệm bằng LoRA,
đánh giá sentiment, sinh báo cáo và khuyến nghị.


3. YÊU CẦU MÔI TRƯỜNG
-------------------------------------------------------------------------------

3.1. Tài khoản

- Tài khoản Google.
- Google Drive để lưu dữ liệu, checkpoint, adapter và kết quả.
- Không cần OpenAI API key.
- Không cần Ollama.
- Không cần Kaggle API nếu dữ liệu đã được đặt trong Google Drive.

3.2. Nền tảng

Khuyến nghị:

- Google Colab.
- GPU NVIDIA T4 hoặc GPU tương đương.
- Python 3.
- Google Drive còn tối thiểu khoảng 5 GB dung lượng trống.

Nếu không có GPU, phần EDA và baseline vẫn chạy được, nhưng LoRA fine-tuning
Qwen trên CPU sẽ rất chậm.

3.3. Thư viện chính

- transformers
- datasets
- accelerate
- peft
- evaluate
- rouge_score
- scikit-learn
- joblib
- pandas
- numpy
- matplotlib
- torch

Nếu Colab báo xung đột torchao, chạy:

!pip uninstall -y torchao

Sau đó restart runtime rồi chạy lại notebook.


4. CẤU TRÚC THƯ MỤC
-------------------------------------------------------------------------------

Cấu trúc thực tế trong file ZIP:

GenAI/
├── CDT_GenAI_Olist_Qwen2_5_0_5B_LoRAipynb.json
├── data/
│   ├── raw/
│   │   ├── olist_orders_dataset.csv
│   │   ├── olist_order_items_dataset.csv
│   │   ├── olist_order_reviews_dataset.csv
│   │   ├── olist_customers_dataset.csv
│   │   ├── olist_products_dataset.csv
│   │   ├── olist_order_payments_dataset.csv
│   │   ├── olist_sellers_dataset.csv
│   │   ├── olist_geolocation_dataset.csv
│   │   └── product_category_name_translation.csv
│   └── processed/
│       ├── order_level_dataset.csv
│       ├── train_multitask.csv
│       ├── validation_multitask.csv
│       └── test_multitask.csv
├── models/
│   └── qwen25_05b_lora/
│       ├── adapter_model.safetensors
│       ├── adapter_config.json
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── các file tokenizer khác
└── outputs/
    ├── experiment_metrics.json
    ├── generation_results.csv
    ├── demo_output.txt
    └── trainer/
        ├── checkpoint-608/
        ├── checkpoint-1216/
        └── checkpoint-1824/


5. DỮ LIỆU ĐẦU VÀO
-------------------------------------------------------------------------------

Các file chính mà notebook sử dụng:

- olist_orders_dataset.csv
- olist_order_items_dataset.csv
- olist_order_reviews_dataset.csv
- olist_customers_dataset.csv
- olist_products_dataset.csv
- product_category_name_translation.csv

Dữ liệu được làm sạch và tích hợp thành:

data/processed/order_level_dataset.csv

Mỗi dòng trong file này tương ứng với một order_id duy nhất.

Các đặc trưng chính:

- purchase_month
- delivery_days
- delay_days
- is_late
- order_total_value
- sentiment_label
- review_has_comment


6. XÂY DỰNG NHÃN CẢM XÚC
-------------------------------------------------------------------------------

Nhãn được suy ra từ review_score:

- 1–2 sao: tiêu cực
- 3 sao: trung tính
- 4–5 sao: tích cực

Đây là weak labeling vì nhãn được suy ra từ số sao, không phải do con người
đọc và gán nhãn trực tiếp.


7. CÁC TÁC VỤ ĐA NHIỆM
-------------------------------------------------------------------------------

7.1. Sentiment

Input:
Review tiếng Bồ Đào Nha.

Instruction:
Phân loại thành đúng một trong ba nhãn:
tiêu cực, trung tính hoặc tích cực.

Output:
Một nhãn cảm xúc.

7.2. Report

Input:
KPI gồm số đơn hàng, giá trị sản phẩm, AOV, thời gian giao hàng,
tỷ lệ giao trễ, điểm đánh giá và tỷ lệ cảm xúc.

Output:
Báo cáo kinh doanh ngắn bằng tiếng Việt.

7.3. Recommendation

Input:
Cùng tập KPI đã được tính bằng Pandas.

Output:
Đúng ba khuyến nghị kinh doanh.


8. CHIA DỮ LIỆU
-------------------------------------------------------------------------------

Dữ liệu được chia theo group_id để các mẫu report và recommendation
của cùng một KPI scope không bị phân tán sang nhiều tập.

Kết quả thực tế:

- Train: 9,723 mẫu
  + Sentiment: 9,603
  + Report: 60
  + Recommendation: 60

- Validation: 1,221 mẫu
  + Sentiment: 1,195
  + Report: 13
  + Recommendation: 13

- Test: 1,214 mẫu
  + Sentiment: 1,202
  + Report: 6
  + Recommendation: 6

Tổng dữ liệu:

12,158 mẫu.


9. BASELINE
-------------------------------------------------------------------------------

Mô hình baseline:

TF-IDF + Logistic Regression

Cấu hình:

- N-gram: unigram và bigram.
- min_df = 2.
- max_df = 0.95.
- max_features = 30,000.
- class_weight = balanced.
- max_iter = 1,500.
- random_state = 42.

Kết quả thực tế:

- Accuracy: 0.7812
- Macro F1: 0.6377


10. MÔ HÌNH QWEN VÀ LORA
-------------------------------------------------------------------------------

Base model:

Qwen/Qwen2.5-0.5B-Instruct

Kiến trúc:

Decoder-only causal language model.

Phương pháp:

Supervised fine-tuning bằng LoRA.

Cấu hình LoRA thực tế:

- r = 8
- lora_alpha = 16
- lora_dropout = 0.05
- bias = none
- task_type = CAUSAL_LM

Các module được gắn LoRA:

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

Mô hình chỉ lưu adapter LoRA, không lưu lại toàn bộ base model.


11. CẤU HÌNH HUẤN LUYỆN CHÍNH THỨC
-------------------------------------------------------------------------------

Theo notebook và trainer state thực tế:

- QUICK_MODE = False
- Epoch = 3
- Train batch size = 4
- Eval batch size = 4
- Gradient accumulation steps = 4
- Effective batch size xấp xỉ = 16
- Learning rate = 0.0001
- Weight decay = 0.01
- Warmup ratio = 0.05
- Logging steps = 20
- Evaluation strategy = mỗi epoch
- Save strategy = mỗi epoch
- Load best model at end = True
- Metric chọn model tốt nhất = eval_loss
- Mixed precision = FP16 khi có GPU
- Random seed = 42
- Max sequence length = 512 token

Checkpoint được lưu tại:

outputs/trainer/checkpoint-608
outputs/trainer/checkpoint-1216
outputs/trainer/checkpoint-1824

Best checkpoint:

checkpoint-1824

Best validation loss:

0.082045


12. TRAINING PROGRESS
-------------------------------------------------------------------------------

Validation loss thực tế:

- Epoch 1: 0.085468
- Epoch 2: 0.083090
- Epoch 3: 0.082045

Validation loss giảm qua ba epoch, cho thấy model vẫn cải thiện nhẹ
và checkpoint cuối là checkpoint tốt nhất.


13. KẾT QUẢ PHÂN TÍCH CẢM XÚC
-------------------------------------------------------------------------------

Qwen2.5-0.5B-Instruct + LoRA:

- Accuracy: 0.8536
- Macro F1: 0.6556
- Valid output rate: 1.0000

So với baseline:

- Baseline Accuracy: 0.7812
- Qwen Accuracy: 0.8536
- Baseline Macro F1: 0.6377
- Qwen Macro F1: 0.6556

Nhận xét:

- Qwen có Accuracy cao hơn baseline.
- Macro F1 của Qwen chỉ cao hơn baseline ở mức nhỏ.
- Chênh lệch giữa Accuracy và Macro F1 cho thấy hiệu quả giữa ba lớp
  chưa đồng đều.
- Valid output rate 100% cho thấy model luôn sinh được nhãn hợp lệ.


14. KẾT QUẢ SINH VĂN BẢN
-------------------------------------------------------------------------------

ROUGE toàn bộ:

- ROUGE-1: 0.9351
- ROUGE-2: 0.8758
- ROUGE-L: 0.8992
- ROUGE-Lsum: 0.8992

Number preservation rate toàn bộ:

0.4461

Tập generation test thực tế:

- Report: 6 mẫu.
- Recommendation: 6 mẫu.

Phân tích theo tác vụ:

- Report:
  + Exact match: 1.0000
  + Number preservation trung bình: 0.8923

- Recommendation:
  + Exact match: 0.6667
  + Number preservation trung bình: 0.0000

Lưu ý quan trọng:

Number preservation của recommendation bằng 0 không nhất thiết là lỗi.
Target recommendation không yêu cầu nhắc lại các con số KPI, nên metric này
không phù hợp để đánh giá recommendation.

Do đó:

- Number preservation nên dùng chủ yếu cho task report.
- Recommendation nên được đánh giá bằng relevance, actionability và factuality.


15. DEMO THỰC TẾ
-------------------------------------------------------------------------------

File:

outputs/demo_output.txt

Kết quả báo cáo thực tế:

Trong phạm vi toàn bộ dữ liệu, hệ thống ghi nhận 99441 đơn hàng với tổng
giá trị sản phẩm 13591643.70. Giá trị đơn hàng trung bình là 136.68.
Thời gian giao hàng trung bình đạt 12.56 ngày và tỷ lệ giao trễ là 8.11%.
Điểm đánh giá trung bình là 4.09. Phản hồi tích cực chiếm 77.11%,
trong khi phản hồi tiêu cực chiếm 14.64%.

Kết quả khuyến nghị thực tế:

1. Tiếp tục duy trì hiệu quả giao hàng và theo dõi sớm các đơn có nguy cơ trễ.
2. Duy trì hoạt động chăm sóc khách hàng và phản hồi sớm các đánh giá
   chưa hài lòng.
3. Khai thác các danh mục có điểm đánh giá cao để xây dựng chiến dịch bán hàng.


16. CÁCH TẢI LẠI MODEL
-------------------------------------------------------------------------------

Trong phiên Colab mới:

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "/content/drive/MyDrive/GenAI/models/qwen25_05b_lora"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR
).to("cuda")

model.eval()


17. CÁC FILE KẾT QUẢ NÊN NỘP
-------------------------------------------------------------------------------

- Notebook Qwen đã chạy.
- README.txt.
- Báo cáo thành viên số 6.
- data/processed/train_multitask.csv.
- data/processed/validation_multitask.csv.
- data/processed/test_multitask.csv.
- models/qwen25_05b_lora/.
- outputs/experiment_metrics.json.
- outputs/generation_results.csv.
- outputs/demo_output.txt.
- Hình training loss và validation loss.
- Confusion matrix baseline.
- Confusion matrix Qwen.
- Các biểu đồ EDA.


18. LỖI THƯỜNG GẶP
-------------------------------------------------------------------------------

18.1. Lỗi torchao không tương thích

Lỗi:

Found an incompatible version of torchao

Cách sửa:

!pip uninstall -y torchao

Sau đó:

Runtime → Restart session

18.2. CUDA available: False

Chưa có GPU hoặc Colab chưa cấp GPU.

18.3. Out of memory

Giảm:

- TRAIN_BATCH_SIZE từ 4 xuống 2.
- MAX_LENGTH từ 512 xuống 384 hoặc 256.

Có thể tăng gradient accumulation để giữ effective batch size.

18.4. File notebook có phần mở rộng .json

Đổi tên:

CDT_GenAI_Olist_Qwen2_5_0_5B_LoRAipynb.json

thành:

CDT_GenAI_Olist_Qwen2_5_0_5B_LoRA.ipynb


19. HẠN CHẾ
-------------------------------------------------------------------------------

- Nhãn sentiment được suy ra từ số sao.
- Dữ liệu report và recommendation nhỏ hơn nhiều so với sentiment.
- Target report và recommendation được sinh bằng template.
- Qwen 0.5B có giới hạn về lập luận.
- Recommendation có thể sinh đúng ngữ pháp nhưng chọn sai nhánh điều kiện.
- Number preservation không phù hợp cho recommendation.
- Chưa có đánh giá thủ công đầy đủ.
- Mô hình lưu dưới dạng LoRA adapter nên cần base model để inference.


20. TÀI LIỆU THAM KHẢO
-------------------------------------------------------------------------------

- Qwen2.5-0.5B-Instruct:
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

- PEFT / LoRA:
  https://huggingface.co/docs/peft

- Hugging Face Trainer:
  https://huggingface.co/docs/transformers/main_classes/trainer

- Olist Dataset:
  https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

================================================================================
KẾT THÚC README
================================================================================
