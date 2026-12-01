# Web demo — cửa hàng mô phỏng (H&M và Amazon Beauty)

Demo mô phỏng một cửa hàng trực tuyến để minh hoạ khuyến nghị của NeuMF-F so với các mô hình đối chứng. Demo chỉ
**suy diễn** trên checkpoint seed 42 của đánh giá cuối: không huấn luyện lại, không sửa code huấn luyện (`src/`,
`scripts/`) mà chỉ import hàm từ đó. Số liệu trên demo là kết quả đã chấm được hiển thị lại, không phải một lần chấm tập
kiểm thử mới.

## 1. Chuẩn bị

Demo **không đọc `data/raw/`**. Demo cần các tệp do bước chuẩn bị dữ liệu sinh ra (mục 3 của
[README dự án](../README.md)); bước đó chỉ chạy một lần khi còn dữ liệu gốc:

```bash
pip install -r requirements.txt
python run.py sample-hm      # mẫu phát triển
python run.py v2-data        # mẫu kiểm định, đặc trưng, dữ liệu đã lọc, thông tin sản phẩm và khách
python run.py amazon-data    # tuỳ chọn: dữ liệu Amazon Beauty
```

| Bộ dữ liệu | Tệp demo đọc |
|---|---|
| H&M | `outputs/data/mau_kiem_dinh.csv.gz` + `manifest.json`; `data/processed/hm/catalog_v2.npz`, `daily_sales_v2.npz`, `customers.csv.gz`, `articles.csv.gz` |
| Amazon | `outputs/amazon/data/*.csv.gz` + `manifest.json`; `data/processed/amazon/catalog.npz`, `daily_reviews.npz`, `items.csv.gz` |
| Cả hai | Kết quả đánh giá cuối `outputs/*/final/` (`data.json`, checkpoint `seed42/`, đã có trong git) |

Máy đã chuẩn bị dữ liệu trước ngày 01/12/2026 thì sinh thêm `articles.csv.gz`, `customers.csv.gz` bằng
`python scripts/3_features.py --subsets-only`; sau đó có thể xoá `data/raw/hm/`.

Ảnh sản phẩm (`demo/static/images/`) không được commit. Tải một lần (cần mạng); thiếu ảnh thì demo hiện ô thay thế:

```bash
python demo/scripts/download_hm_images.py       # H&M, qua Kaggle API (khoảng 6.700 ảnh)
python demo/scripts/download_amazon_images.py   # Amazon (khoảng 6.000 ảnh, chừng 50 MB)
# hoặc, khi có sẵn thư mục images/ gốc của H&M:
HM_IMAGES_DIR=/duong/dan/h-and-m/images python demo/scripts/copy_images.py
```

## 2. Chạy

```bash
python run.py demo           # hoặc: python -m demo
```

- Mở **http://localhost:8000**. Lần nạp đầu mất khoảng 30 giây (dựng lại dữ liệu, nạp checkpoint), sau đó được cache.
- Chọn bộ dữ liệu trên thanh đầu trang (`?ds=hm` hoặc `?ds=amazon`); nút mặt trời / mặt trăng đổi giao diện sáng / tối.
- Mở thẳng một khách: `http://localhost:8000/?user=KH0028&b=NeuMF&k=10#/shop`.
- Nạp lại kết quả mà không khởi động lại: `curl -X POST http://localhost:8000/api/reload`.
- Dừng bằng `Ctrl+C`. Nếu cổng 8000 đang bận, demo tự dùng cổng trống kế tiếp và in địa chỉ ra màn hình. Giải phóng cổng
  8000 trên Windows: `netstat -ano | findstr :8000` rồi `taskkill /PID <pid> /F`.

## 3. Các màn hình

| Màn hình | Nội dung |
|---|---|
| **Giới thiệu đề tài** | Bài toán, quy mô thực nghiệm và một khách ví dụ: lịch sử mua, top-10 của NeuMF-F và NeuMF, món khách mua sau mốc. Khách ví dụ được chọn tự động: NeuMF-F trúng, NeuMF trượt, hạng tính lại trùng hạng đã lưu |
| **Cửa hàng** (mặc định) | Chọn khách (ví dụ, ngẫu nhiên, tìm theo mã, khách mới); xem lịch sử mua; hai danh sách top-K của NeuMF-F và một mô hình đối chứng đặt cạnh nhau; nút **Xem khách đã mua gì** tô xanh món khách mua sau mốc; thẻ chi tiết sản phẩm kèm sản phẩm tương tự (ItemKNN); mục **Khách có gu giống** (UserKNN) |
| **Kết quả đánh giá** | NeuMF-F so với từng mô hình trong họ kiểm định (NDCG@10, chênh lệch, kết luận kiểm định); xếp hạng các mô hình; ablation từng nhóm đặc trưng |
| **Bảng số liệu đầy đủ** | Đọc trực tiếp các tệp CSV trong `outputs/*/final/`: kết quả 5 seed, theo K, họ 10 so sánh, độ phủ, chi phí huấn luyện, ablation; thêm Hybrid-CBCF (dấu *) và họ so sánh bổ sung |

Có 14 mô hình: NeuMF-F, LateFusion-F, GMF-F, MLP-F, NeuMF, GMF, MLP, BPR-MF, UserKNN, ItemKNN, MostPopular-Recent,
Content, Most Popular và Hybrid-CBCF (bổ sung). Mặc định so sánh NeuMF-F với NeuMF.

Khách có sản phẩm đích mang mã ngắn `KH0001`, `KH0002`, … Khách mẫu (NeuMF-F đúng, NeuMF sai): H&M `KH0028`, `KH0303`;
Amazon `KH0376`, `KH0039`.

## 4. Cách chấm — khớp với đánh giá cuối

- **Kiểm tra dữ liệu.** Demo chỉ nạp khi MD5 dữ liệu trong `outputs/v2/final/data.json` khớp
  `outputs/data/manifest.json`, và số khách, số cặp dựng lại khớp `data.json`; lệch thì báo lỗi thay vì nạp checkpoint với
  ánh xạ ID sai.
- **Sản phẩm.** Một sản phẩm H&M là một mẫu thiết kế (`product_code`, gộp mọi màu; tên và ảnh lấy theo màu có
  `article_id` nhỏ nhất); một sản phẩm Amazon là một `asin`.
- **Lịch sử và đáp án.** Lịch sử là mọi lần mua trước mốc kiểm thử 29/07/2020 (H&M); sản phẩm đích là món khách mua lần
  đầu trong giai đoạn kiểm thử; ứng viên là sản phẩm có dữ liệu huấn luyện, trừ món khách đã mua.
- **Xếp hạng.** Xếp theo điểm giảm dần, hoà điểm phá bằng cùng khoá tất định như lúc đánh giá. HR, NDCG, Recall,
  Precision tính ở K = 10, 15, 20.
- **Luôn có gợi ý.** Khách chưa có trong dữ liệu đã học nhận danh sách Most Popular (nhãn "Gợi ý phổ biến"); khách có
  lịch sử nhưng không có sản phẩm đích vẫn nhận gợi ý của mô hình, chỉ không có chỉ số.
- **Đối chiếu.** Với mỗi khách, demo so hạng tính lại với `seed42/per_user.csv.gz` đã lưu và hiện kèm số đã lưu. Mô hình
  chỉ dùng ID trùng hạng trên mọi máy. Các mô hình dùng vector văn bản (bốn mô hình có đặc trưng, Content, Hybrid-CBCF)
  phụ thuộc tệp đặc trưng mỗi máy tự dựng, nên có thể lệch nhẹ; khi lệch, demo hiện số đã lưu kèm lý do. Hybrid-CBCF
  được chấm trên máy chỉ có CPU nên trên máy GPU chỉ trùng hạng ở 1.146/3.165 khách H&M và 1.617/2.644 khách Amazon.

## 5. Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DEMO_V2_DIR` | `outputs/v2/final` | Thư mục kết quả H&M (vd. `outputs/v2/dry_run` cho bản chạy thử) |
| `DEMO_IMAGES_DIR` | `demo/static/images` | Thư mục ảnh máy chủ phục vụ |
| `HM_IMAGES_DIR` | (không có) | Thư mục ảnh gốc H&M, dùng cho `copy_images.py` |

## 6. Cấu trúc mã và API

```text
demo/
├── backend/
│   ├── main.py              ứng dụng FastAPI, phục vụ frontend/
│   ├── routes.py            các endpoint /api/*
│   ├── data_context.py      dựng dữ liệu, nạp checkpoint, bảng sản phẩm và khách
│   ├── inference.py         xếp hạng toàn bộ ứng viên cho một khách
│   └── metrics_io.py        đọc tệp kết quả cho trang số liệu
├── frontend/                index.html, app.js, style.css, vendor/ (Chart.js, chạy được khi không có mạng)
├── scripts/                 tải / chép ảnh sản phẩm, đo hiệu năng (benchmark_demo.py)
└── tests/test_demo.py
```

| Endpoint | Chức năng |
|---|---|
| `GET /api/datasets` | Các bộ dữ liệu và trạng thái nạp |
| `GET /api/context` | Thông tin mẫu, giá trị K, các mô hình khả dụng |
| `POST /api/reload` | Xoá cache, nạp lại |
| `GET /api/users/search`, `/random`, `/showcase`, `/facets` | Tìm, lọc, chọn ngẫu nhiên khách và khách ví dụ |
| `GET /api/users/{id}/history` | Hồ sơ và lịch sử mua của khách |
| `GET /api/users/{id}/recommend?model=&k=` | Top-K, hạng từng sản phẩm đích, HR/NDCG/Recall@K |
| `GET /api/users/{id}/neighbors` | Khách tương đồng theo UserKNN |
| `GET /api/items/{item_idx}/similar` | Chi tiết sản phẩm và sản phẩm tương tự theo ItemKNN |
| `GET /api/results`, `/api/dashboard` | Dữ liệu trang Kết quả đánh giá và Bảng số liệu |
| `GET /api/example` | Khách ví dụ của trang Giới thiệu |
| `GET /api/image/{article_id}` | Ảnh sản phẩm hoặc ô thay thế |

Mọi endpoint (trừ `/api/datasets`) nhận thêm `?dataset=hm|amazon`, mặc định `hm`.
