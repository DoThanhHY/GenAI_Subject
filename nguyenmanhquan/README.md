# DỰ ÁN: Phân tích dữ liệu và báo cáo (Generative AI)

## 1. Giới thiệu Đề tài
- Môn học: Nền tảng AI tạo sinh (Generative AI)
- Chủ đề: Phân tích dữ liệu bán hàng Olist E-commerce, đánh giá cảm xúc từ phản hồi khách hàng và tự động sinh báo cáo.
- Dataset: Olist Brazilian E-Commerce Public Dataset

## 2. Cấu trúc thư mục
- `DataSet`: Chứa 8 file CSV nguyên bản của Olist gồm: olist_customers_dataset.csv, olist_geolocation_dataset.csv, olist_orders_dataset.csv, olist_order_items_dataset.csv, olist_order_payments_dataset.csv, olist_order_reviews_dataset.csv, olist_products_dataset.csv, olist_sellers_dataset.csv.
- `Nhom12_NguyenManhQuan_GenAI.ipynb`: File source code Google Colab chứa toàn bộ quy trình làm sạch dữ liệu, huấn luyện AI và sinh biểu đồ.
- `Bao_Cao_Phan_Tich.md`: File báo cáo tự động do script Python sinh ra.

## 3. Hướng dẫn cài đặt và chạy Code
Do dự án sử dụng tài nguyên GPU, khuyến nghị chạy trên Google Colab.
1. Tải file `Nhom12_NguyenManhQuan_GenAI.ipynb` lên Google Colab.
2. Thiết lập Runtime -> Hardware Accelerator -> T4 GPU.
3. Tải bộ dữ liệu gốc tại Kaggle: [Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Giải nén và Upload 8 file CSV vào mục Files của Colab.
4. Bấm "Run All" để chạy từ trên xuống dưới. Các bước bao gồm:
   - Cài đặt thư viện (transformers, datasets, pandas).
   - Chuẩn bị dữ liệu và Tokenization.
   - Fine-tuning mô hình mT5-small.
   - Nối bảng dữ liệu Pandas tính tổng doanh thu.
   - Sinh biểu đồ phân tích cảm xúc và báo cáo Markdown.

## 4. Công nghệ sử dụng
- Ngôn ngữ: Python 3
- Thư viện AI: Hugging Face (transformers, datasets), PyTorch
- Thư viện Xử lý dữ liệu: Pandas, Scikit-learn
- Thư viện Trực quan hóa: Matplotlib
- Mô hình: google/mt5-small (Multilingual Text-to-Text Transfer Transformer)

## 5. Kết quả chính
- Tổng doanh thu toàn hệ thống: ~13.2 triệu BRL.
- Ngành hàng doanh thu cao nhất: Sức khỏe & Làm đẹp (health_beauty).
- Ngành hàng bị phàn nàn nhiều nhất: Nội thất (bed_bath_table) - Đóng vai trò là cảnh báo quan trọng trong quản trị rủi ro vận hành.
