# SalesSentimentAI

SalesSentimentAI là dự án **FastAPI + React TypeScript** cho bài toán phân tích dữ liệu bán hàng và cảm xúc phản hồi khách hàng.

Hệ thống hỗ trợ:

- phân tích dữ liệu bán hàng từ CSV/XLSX bằng `pandas`/`numpy`;
- tự phát hiện schema, KPI, xu hướng và anomaly;
- phân tích cảm xúc phản hồi khách hàng bằng mô hình cục bộ;
- chỉ gọi LLM một lần ở bước cuối để sửa các case confidence thấp và viết narrative report;
- huấn luyện offline từ Brazilian E-Commerce Public Dataset by Olist;
- không train lại mô hình khi người dùng upload file CSV/XLSX mới.

---

## 1. Yêu cầu môi trường

Cài sẵn các công cụ sau trước khi chạy dự án:

| Công cụ                | Phiên bản khuyến nghị | Mục đích                          |
| ---------------------- | --------------------- | --------------------------------- |
| Python                 | `>=3.11,<3.13`        | Chạy FastAPI backend, pipeline ML |
| Node.js                | `>=20` khuyến nghị    | Chạy React/Vite frontend          |
| npm                    | đi kèm Node.js        | Cài dependency frontend           |
| Git                    | mới nhất              | Clone/quản lý source code         |
| Docker, Docker Compose | tùy chọn              | Chạy bằng container               |

Kiểm tra nhanh:

```bash
python --version
node --version
npm --version
git --version
docker --version
```

> Ghi chú: phần backend dùng nhiều thư viện ML như `torch`, `transformers`, `datasets`, `scikit-learn`, nên lần cài đặt đầu tiên có thể mất vài phút.

---

## 2. Cấu trúc thư mục chính

```text
SalesSentimentAI/
├── backend/                       # FastAPI + Python 3.11
├── frontend/                      # React + TypeScript + Vite
├── data/
│   ├── raw/olist/                 # 9 file CSV Olist gốc
│   ├── interim/olist/             # dữ liệu sạch + translation cache
│   ├── processed/olist_sentiment_en/
│   └── uploads/                   # file người dùng upload khi chạy app
├── models/
│   ├── english-sentiment/         # model sentiment fine-tuned
│   └── registry/registry.json     # registry trỏ tới model production
├── BAO_CAO_GENAI.md               # báo cáo
└── README.md
```

---

## 3. Cài đặt và chạy backend

Backend nằm trong thư mục `backend/`, dùng FastAPI và Python package metadata trong `pyproject.toml`.

### 3.1. Tạo virtual environment

Từ thư mục gốc dự án:

```bash
cd backend
python -m venv .venv
```

Kích hoạt môi trường ảo:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat
```

### 3.2. Cài dependency backend

Cài đầy đủ dependency runtime và dev:

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

Nếu chỉ muốn cài dependency chạy ứng dụng, không cần tool test/lint:

```bash
pip install -e .
```

### 3.3. Tạo file cấu hình môi trường backend

Backend đọc biến môi trường từ file `backend/.env`. Có thể tạo file tối thiểu như sau:

```bash
cat > .env <<'EOF'
APP_NAME=SalesSentimentAI API
APP_ENV=development
API_V1_PREFIX=/api/v1
CORS_ORIGINS=http://localhost:5173
MODEL_REGISTRY_PATH=../models/registry/registry.json
NARRATIVE_MODEL=haiku
MAX_LLM_FALLBACK_ITEMS=100
EOF
```

Ý nghĩa các biến chính:

| Biến                     | Giá trị mặc định                   | Mô tả                                          |
| ------------------------ | ---------------------------------- | ---------------------------------------------- |
| `APP_NAME`               | `SalesSentimentAI API`             | Tên ứng dụng FastAPI                           |
| `APP_ENV`                | `development`                      | Môi trường chạy                                |
| `API_V1_PREFIX`          | `/api/v1`                          | Prefix cho API                                 |
| `CORS_ORIGINS`           | `http://localhost:5173`            | Origin frontend được phép gọi API              |
| `MODEL_REGISTRY_PATH`    | `../models/registry/registry.json` | Đường dẫn registry model                       |
| `NARRATIVE_MODEL`        | `haiku`                            | Tên/cấu hình model dùng cho narrative fallback |
| `MAX_LLM_FALLBACK_ITEMS` | `100`                              | Số item tối đa gửi qua fallback LLM            |

### 3.4. Chạy backend development server

Vẫn ở thư mục `backend/` và đã kích hoạt `.venv`:

```bash
uvicorn app.main:app --reload
```

Backend mặc định chạy tại:

```text
http://localhost:8000
```

Kiểm tra health check:

```bash
curl http://localhost:8000/api/v1/health
```

Hoặc mở trên trình duyệt:

```text
http://localhost:8000/api/v1/health
```

Tài liệu API tự động của FastAPI:

```text
http://localhost:8000/docs
```

---

## 4. Cài đặt và chạy frontend

Frontend nằm trong thư mục `frontend/`, dùng React, TypeScript và Vite.

Mở terminal mới tại thư mục gốc dự án:

```bash
cd frontend
```

### 4.1. Cài dependency frontend

Khuyến nghị dùng `npm ci` nếu có `package-lock.json` để cài đúng phiên bản đã khóa:

```bash
npm ci
```

Nếu cần cập nhật lockfile hoặc môi trường không dùng được `npm ci`, dùng:

```bash
npm install
```

### 4.2. Tạo file cấu hình môi trường frontend

Frontend đọc API base URL từ biến `VITE_API_BASE_URL`. Tạo file `frontend/.env.local`:

```bash
cat > .env.local <<'EOF'
VITE_API_BASE_URL=http://localhost:8000/api/v1
EOF
```

Nếu không tạo file này, frontend vẫn dùng mặc định:

```text
http://localhost:8000/api/v1
```

### 4.3. Chạy frontend development server

```bash
npm run dev
```

Frontend mặc định chạy tại:

```text
http://localhost:5173
```

Mở trình duyệt và truy cập URL trên. Khi chạy local, cần bật cả hai service:

1. Backend: `http://localhost:8000`
2. Frontend: `http://localhost:5173`

---

## 5. Chạy toàn bộ ứng dụng ở local

Mở 2 terminal riêng biệt.

### Terminal 1: backend

```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload
```

### Terminal 2: frontend

```bash
cd frontend
npm run dev
```

Sau đó truy cập:

```text
http://localhost:5173
```

Luồng kiểm tra nhanh:

1. Mở frontend.
2. Upload file CSV/XLSX bán hàng.
3. Kiểm tra dashboard KPI, biểu đồ, anomaly.
4. Chạy phân tích sentiment nếu file có cột phản hồi khách hàng.
5. Sinh báo cáo narrative/export nếu cần.

---

## 6. Build production

### 6.1. Build frontend

```bash
cd frontend
npm run build
```

Kết quả build nằm trong:

```text
frontend/dist/
```

Xem thử bản build production:

```bash
npm run preview
```

### 6.2. Kiểm tra frontend lint

```bash
cd frontend
npm run lint
```

### 6.3. Kiểm tra backend test

```bash
cd backend
source .venv/bin/activate
pytest
```

---

## 7. Pipeline Olist offline

Pipeline Olist là luồng quản trị/offline để chuẩn bị dữ liệu, dịch dữ liệu, chia tập, huấn luyện và đánh giá model sentiment. Luồng này **không chạy lại khi người dùng upload file CSV/XLSX mới**.

### 7.1. Dữ liệu đầu vào

Đặt 9 file CSV gốc của Brazilian E-Commerce Public Dataset by Olist trong:

```text
data/raw/olist/
```

Các file thường gồm:

```text
olist_customers_dataset.csv
olist_geolocation_dataset.csv
olist_order_items_dataset.csv
olist_order_payments_dataset.csv
olist_order_reviews_dataset.csv
olist_orders_dataset.csv
olist_products_dataset.csv
olist_sellers_dataset.csv
product_category_name_translation.csv
```

### 7.2. Chạy pipeline

Từ thư mục `backend/`, sau khi đã kích hoạt virtual environment:

```bash
cd backend
source .venv/bin/activate
```

Chạy các bước theo thứ tự:

```bash
python scripts/prepare_olist.py \
  --input ../data/raw/olist/olist_order_reviews_dataset.csv \
  --output ../data/interim/olist/reviews_cleaned_pt.parquet
```

```bash
python scripts/translate_olist.py \
  --config app/ml/training/configs/olist_sentiment_en.yaml
```

```bash
python scripts/split_olist.py \
  --config app/ml/training/configs/olist_sentiment_en.yaml
```

```bash
python scripts/train_olist_sentiment.py \
  --config app/ml/training/configs/olist_sentiment_en.yaml
```

```bash
python scripts/evaluate_olist_sentiment.py \
  --config app/ml/training/configs/olist_sentiment_en.yaml
```

Tóm tắt pipeline:

```text
prepare → translate → split → train → evaluate
```

### 7.3. Nhãn cảm xúc Olist

Dự án dùng weak labels/proxy labels từ số sao review:

| `review_score` | Nhãn       |
| -------------- | ---------- |
| 1–2            | `negative` |
| 3              | `neutral`  |
| 4–5            | `positive` |

Hệ thống giữ cả `text_pt` và `text_en` để truy vết chất lượng bản dịch.

---
