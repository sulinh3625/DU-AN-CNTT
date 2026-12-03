# Mã nguồn đồ án NeuMF-F

**Đề tài:** Xây dựng mô hình khuyến nghị lai kết hợp nhân tử hoá ma trận và mạng nơ-ron sâu.

Mô hình đề xuất **NeuMF-F** giữ khung NeuMF (nhánh GMF và nhánh MLP, hợp nhất sớm) và bổ sung đặc trưng cho khách và sản
phẩm: thuộc tính và mô tả văn bản của sản phẩm, thông tin khách, doanh số và thời gian (tính theo thời điểm, không dùng
thông tin tương lai). Mô hình được so sánh với 13 mô hình đối chứng trên dữ liệu H&M, sau đó kiểm chứng lại trên Amazon
Beauty 2014.

Phương pháp, kết quả chi tiết và tiến độ: [`../tong_hop.md`](../tong_hop.md). Mọi lệnh dưới đây chạy từ thư mục
`neumf_project/`.

## Mục lục

1. [Kết quả chính](#1-kết-quả-chính)
2. [Cài đặt](#2-cài-đặt)
3. [Dữ liệu](#3-dữ-liệu)
4. [Chạy thực nghiệm](#4-chạy-thực-nghiệm)
5. [Kiểm thử](#5-kiểm-thử)
6. [Demo](#6-demo)
7. [Cấu trúc thư mục](#7-cấu-trúc-thư-mục)
8. [Quá trình phát triển](#8-quá-trình-phát-triển)

---

## 1. Kết quả chính

| Bộ dữ liệu | Kết quả |
|---|---|
| H&M (mẫu kiểm định) | NeuMF-F đứng 2/14 (NDCG@10 = 0,04003), tốt hơn có ý nghĩa 7/9 đối thủ trong họ kiểm định; không khác biệt có ý nghĩa với GMF-F và LateFusion-F (0,04093, cao nhất) |
| Amazon Beauty | Lợi ích của đặc trưng vẫn còn; LateFusion-F tốt hơn NeuMF-F có ý nghĩa (NeuMF-F thấp hơn 12,5%) |
| Đóng góp của đặc trưng | NeuMF-F hơn NeuMF chỉ dùng ID 43,8% trên H&M và 65,7% trên Amazon, đều có ý nghĩa |

Thiết lập đánh giá: 14 mô hình, 5 seed, họ 10 so sánh đăng ký trước có hiệu chỉnh Holm, xếp hạng toàn bộ ứng viên
(*full ranking*), bốn độ đo HR, NDCG, Recall, Precision ở K = 10, 15, 20. Kết quả đầy đủ:
`outputs/v2/final/ket_qua.txt` (H&M) và `outputs/amazon/final/ket_qua.txt` (Amazon).

## 2. Cài đặt

Yêu cầu: Python 3.11 trở lên (đã chạy với 3.12, 3.13), RAM 16 GB. GPU NVIDIA không bắt buộc.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Có GPU thì cài PyTorch bản CUDA trước `requirements.txt`, ví dụ
`pip install torch --index-url https://download.pytorch.org/whl/cu124`. Cấu hình để `device: auto` nên tự dùng GPU nếu
có.

## 3. Dữ liệu

Dữ liệu gốc chỉ cần ở **bước chuẩn bị**. Bước này ghi mọi thứ mô hình và demo cần vào `data/processed/` và
`outputs/*/data/`; sau đó huấn luyện, đánh giá và demo không đọc `data/raw/` nữa.

**H&M:** tải 3 file của cuộc thi Kaggle
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)
vào `data/raw/hm/` (cần chấp nhận luật cuộc thi trên Kaggle trước khi tải).

```bash
pip install kaggle   # cần ~/.kaggle/kaggle.json
kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f transactions_train.csv -p data/raw/hm
# làm tương tự với articles.csv, customers.csv
```

Không dùng bản `.xlsx` vì Excel cắt ở 1.048.576 dòng (`customers.csv` đúng có 1.371.980 khách; code báo lỗi nếu thiếu).

Chuẩn bị (chạy một lần):

```bash
python run.py sample-hm     # mẫu phát triển (khối 0)
python run.py v2-data       # mẫu kiểm định (khối 2), đặc trưng, dữ liệu đã lọc + MD5
```

| Tệp sinh ra | Nội dung | Dùng cho |
|---|---|---|
| `data/processed/hm/mau_phat_trien.csv`, `mau_kiem_dinh.csv` | Giao dịch của hai mẫu khách | Bước lọc dữ liệu |
| `outputs/data/<mẫu>.csv.gz` + `manifest.json` | Dữ liệu đã lọc (gộp màu, k-core) kèm MD5 | Mọi mô hình, demo |
| `data/processed/hm/catalog_v2.npz`, `daily_sales_v2.npz` | Đặc trưng sản phẩm, doanh số theo ngày | Mô hình có đặc trưng, demo |
| `data/processed/hm/customers.csv.gz` | Thông tin khách của hai mẫu | Mô hình có đặc trưng, tuổi khách trên demo |
| `data/processed/hm/articles.csv.gz` | Tên, loại, màu, mô tả sản phẩm | Hiển thị sản phẩm trên demo |

Máy đã có `data/processed/hm/` từ trước ngày 01/12/2026 chỉ cần sinh thêm hai tệp `articles.csv.gz`, `customers.csv.gz`
(không dựng lại catalog): `python scripts/3_features.py --subsets-only`.

Mẫu lấy theo băm `customer_id` với khoá cố định nên chạy lại luôn ra cùng một tập khách (MD5 ghi trong
`audit/PREREG_v2.md` mục 1). Khối 1 đã bị mở trong lúc phát triển nên không dùng. Thư mục `data/` không được commit.

**Amazon Beauty** (chỉ cần cho phần kiểm chứng): tải `reviews_Beauty_5.json.gz` và `meta_Beauty.json.gz` từ
`http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/` vào `data/raw/amazon/`, rồi chạy
`python run.py amazon-data`.

## 4. Chạy thực nghiệm

Tập kiểm thử của mỗi bộ dữ liệu đã được mở **một lần** (ghi ở `audit/test_access_log.csv`): H&M ngày 10/10/2026, Amazon
ngày 10–11/10/2026, mô hình bổ sung Hybrid-CBCF ngày 13/10/2026. Không chạy lại các lệnh đánh giá cuối.

| Bước | Lệnh | Việc | Thời gian |
|---|---|---|---|
| 1 | `python run.py v2-tune --resume` | Tinh chỉnh trên tập xác thực của mẫu phát triển | khoảng 7 giờ (CPU 4 nhân) |
| 2 | `python run.py v2-dry-run` | Chạy thử trọn đường ống, không mở tập kiểm thử | khoảng 1 giờ |
| 3 | `python run.py v2-final --reason "..."` | Đánh giá cuối trên tập kiểm thử của mẫu kiểm định | khoảng 7,5 giờ (RTX 3050 Laptop) |
| 4 | `python run.py v2-report` | Tính lại kiểm định, bảng, hình, macro LaTeX từ kết quả đã lưu | vài phút |
| 5 | `python run.py check-report` | Đối chiếu câu chữ báo cáo với số liệu | dưới 1 phút |

- **Amazon:** `amazon-dry-run`, `amazon-final`, `amazon-report`. Không tinh chỉnh lại: mọi mô hình dùng cấu hình đã chọn
  trên H&M (`audit/v2/best_configs.json`). Script đọc bộ dữ liệu từ biến `NEUMF_CONFIG` (mặc định `configs/v2.yaml`);
  các lệnh `amazon-*` tự đặt biến này.
- **Hybrid-CBCF (bổ sung sau đánh giá cuối):** `bosung-tune`, `bosung-dry-run`, `bosung-final`, `amazon-bosung-final`.
  Kết quả ở `outputs/*/final/bosung/`; các tệp của 14 mô hình đăng ký trước không đổi.
- **Báo cáo:** `7_report.py` ghi bảng, hình và macro số liệu vào `../Report DACNTT/`; số trong báo cáo đọc qua macro.
- Xem toàn bộ lệnh: `python run.py -h`.

**Quy trình chống thiên lệch:**

- Mọi quyết định (chọn cấu hình) làm trên tập xác thực của **mẫu phát triển**; kết luận lấy trên **mẫu kiểm định**, một
  nhóm khách không giao với mẫu phát triển.
- Kế hoạch đăng ký trước: `audit/PREREG_v2.md` (H&M), `audit/PREREG_amazon.md` (Amazon), `audit/PREREG_bosung.md`
  (Hybrid-CBCF). Thay đổi kế hoạch ghi ở mục "lệch kế hoạch" của từng tệp.
- Mỗi cấu hình tinh chỉnh ghi vào `audit/v2/tuning_log.csv` kèm mã băm mã nguồn. `5_final.py` từ chối chạy khi kế hoạch
  chưa commit, có thay đổi chưa commit, tinh chỉnh chưa đủ, mã băm khác lúc tinh chỉnh hoặc seed đã mở tập kiểm thử.
  Mã đã được dọn và mở rộng sau đánh giá cuối nên mã băm hiện tại khác `0f1ea1eec5a86c31`; chạy lại cần
  `--allow-code-change` và phải ghi vào mục lệch kế hoạch.

## 5. Kiểm thử

```bash
python -m pytest -q -p no:cacheprovider   # tests/ (110 test), không cần dữ liệu thật
python -m pytest demo/tests -q            # demo (21 test); test nạp checkpoint bỏ qua khi chưa chuẩn bị dữ liệu
```

Ngày 01/12/2026: `tests/` 110/110 qua, `demo/tests` 21/21 qua, kể cả khi không có `data/raw/hm/`.

**Tái lập trên máy khác.** Mô hình không dùng vector văn bản cho đúng từng hạng đã lưu khi chấm lại, kể cả checkpoint
tạo trên GPU chấm lại trên CPU. Vector văn bản nằm trong `catalog_v2.npz` (Amazon: `catalog.npz`), mỗi máy tự dựng bằng
TF-IDF và TruncatedSVD; phiên bản thư viện khác cho vector khác. Vì vậy bốn mô hình có đặc trưng, Content và
Hybrid-CBCF chỉ khớp tuyệt đối khi dùng đúng tệp đặc trưng của máy đã chạy đánh giá cuối. Demo đối chiếu từng kết quả
với hạng đã lưu và báo khi lệch.

## 6. Demo

```bash
python run.py demo     # http://localhost:8000
```

Demo là một web shop mô phỏng trên H&M và Amazon Beauty, dùng đúng checkpoint của đánh giá cuối (seed 42) và không huấn
luyện lại. Demo cần các tệp đã chuẩn bị ở mục 3, không cần `data/raw/`. Ảnh sản phẩm trong `demo/static/images/` không
được commit: tải bằng `demo/scripts/download_hm_images.py` và `demo/scripts/download_amazon_images.py`. Chi tiết:
[demo/README.md](demo/README.md).

Khách mẫu (NeuMF-F khuyến nghị đúng, NeuMF sai): H&M `KH0028`, `KH0303`; Amazon `KH0376`, `KH0039`. Mở thẳng bằng
`http://localhost:8000/?user=KH0028&b=NeuMF#/shop`.

## 7. Cấu trúc thư mục

```text
neumf_project/
├── configs/      v2.yaml (H&M), amazon.yaml (Amazon Beauty)
├── data/         raw/ (dữ liệu gốc), processed/ (mẫu, đặc trưng, thông tin sản phẩm và khách) — không commit
├── src/
│   ├── data_pipeline/   đọc dữ liệu (adapters/), k-core, mẫu âm, đặc trưng theo thời điểm, chia giai đoạn đánh giá
│   ├── models/          GMF, MLP, NeuMF; NeuMF-F, GMF-F, MLP-F; LateFusion-F; Content, MostPopular-Recent
│   ├── baselines/       Random, Most Popular, BPR-MF, ItemKNN, UserKNN, Hybrid-CBCF
│   ├── training/        vòng lặp huấn luyện, dừng sớm
│   └── evaluation/      xếp hạng toàn bộ, độ đo, chấm theo kế hoạch đánh giá
├── scripts/      các bước của đường ống (bảng dưới)
├── audit/        kế hoạch đăng ký trước, nhật ký tinh chỉnh, nhật ký mở tập kiểm thử
├── outputs/      dữ liệu đã lọc, kết quả đánh giá cuối và checkpoint seed 42 (H&M: v2/, Amazon: amazon/)
├── demo/         web demo (FastAPI + HTML tĩnh)
├── tests/        kiểm thử tự động
└── run.py        lệnh tắt cho toàn bộ đường ống
```

| Script | Việc |
|---|---|
| `1_sample.py` | Lấy mẫu khách theo khối: khối 0 là mẫu phát triển, khối 2 là mẫu kiểm định |
| `2_prepare.py` | Gộp màu theo `product_code`, lọc k-core trước mốc kiểm thử, ghi dữ liệu đã lọc kèm MD5 |
| `3_features.py` | Đặc trưng sản phẩm (thuộc tính, vector văn bản), doanh số theo ngày; chép thông tin sản phẩm và khách sang `data/processed/` |
| `4_tune.py` | Tinh chỉnh trên tập xác thực của mẫu phát triển (chỉ H&M) |
| `5_final.py` | Đánh giá cuối trên tập kiểm thử (có khoá kiểm thử); `--dry-run`: chạy thử |
| `6_bosung.py` | Mô hình lai truyền thống Hybrid-CBCF: `tune` (tập xác thực), `final` (tập kiểm thử) |
| `7_report.py` | Kiểm định thống kê, bảng theo K, bảng, hình, macro LaTeX, `ket_qua.txt` |
| `8_check_report.py` | Đối chiếu câu chữ báo cáo và tài liệu với số liệu |
| `common.py` | Nạp dữ liệu, dựng, huấn luyện, chấm mô hình; dùng chung cho các script và demo |

Các tệp trong `audit/` và `outputs/` được code đọc, ghi trực tiếp; không sửa tay. Tên script đổi ngày 27/11/2026, nhưng
`audit/PREREG*.md`, `audit/test_access_log.csv` và `results.json` vẫn ghi tên cũ (ví dụ `23_final_v2` nay là
`5_final`, `v2_common` nay là `common`) vì đó là vết của lúc chạy.

## 8. Quá trình phát triển

| Thời gian | Giai đoạn | Nội dung chính |
|---|---|---|
| 07–08/2026 | Khởi tạo | Lập đề cương sơ bộ và đề cương chi tiết của đồ án |
| 09/2026 | Phát triển ban đầu (chỉ dùng ID) | Dựng đường ống NeuMF (GMF, MLP) trên hai bộ DataCo và H&M, sau đó chọn H&M; thêm BPR-MF, ItemKNN, UserKNN, late fusion; đăng ký kế hoạch đánh giá đầu tiên (`audit/PREREG.md`), khoá tập kiểm thử, test chống rò rỉ thời gian; demo bản đầu |
| 03–04/10/2026 | Kế hoạch đánh giá bản đầu | Thêm đặc trưng, ra đời NeuMF-F và họ 14 mô hình, 10 so sánh (`audit/PREREG_v2_cu.md`); đánh giá trên khối 1 |
| 09–11/10/2026 | Kế hoạch đánh giá bản cuối | Sản phẩm tính theo `product_code`; ứng viên là sản phẩm đã có người mua; mẫu kiểm định mới (khối 2); tinh chỉnh lại; đánh giá cuối trên H&M, sau đó kiểm chứng trên Amazon Beauty |
| 13/10/2026 | Bổ sung | Mô hình lai truyền thống Hybrid-CBCF theo góp ý của giảng viên hướng dẫn, có kế hoạch đăng ký riêng |
| 10–12/2026 | Hoàn thiện | Dọn mã, bỏ phần của giai đoạn đầu; demo có ảnh thật, luôn có gợi ý cho khách mới, chọn K = 10, 15, 20; đặt lại tên script theo thứ tự chạy; demo và mô hình chỉ đọc dữ liệu đã chuẩn bị (không cần dữ liệu gốc); rà soát số liệu với báo cáo |

**Vì sao bỏ giai đoạn phát triển ban đầu.** NeuMF chỉ dùng ID không vượt được BPR-MF đã tinh chỉnh (0/8 so sánh có ý
nghĩa). Bên cạnh đó, lọc k-core có dùng dữ liệu của giai đoạn kiểm thử, và tập kiểm thử đã bị xem nhiều lần trước khi
ra quyết định. Hướng mới là bổ sung đặc trưng cho mô hình lai và đánh giá trên một mẫu khách độc lập.

**Vì sao có kế hoạch bản cuối.** Sau lần đánh giá trên khối 1, theo góp ý của giảng viên, bài toán đổi sang gợi ý theo
mẫu thiết kế (`product_code`) và bỏ sản phẩm chưa có người mua khỏi tập ứng viên. Vì các thay đổi này được quyết định
sau khi đã xem kết quả khối 1, khối 1 không còn dùng để kết luận; mô hình được tinh chỉnh lại và đánh giá cuối trên khối
2 với kế hoạch commit trước khi dựng tập kiểm thử. Mã và kết quả của hai giai đoạn trước nằm trong lịch sử git (commit
`c4bb0c1`; mã commit cũ ghi trong `audit/` và `outputs/` đối chiếu ở `audit/doi_ma_commit.csv`).

| Tiêu chí | Giai đoạn đầu | Bản cuối |
|---|---|---|
| Mô hình lai | NeuMF chỉ dùng ID | NeuMF-F có đặc trưng |
| Số mô hình so sánh | 7 | 14 (thêm Hybrid-CBCF ở phân tích bổ sung) |
| Thống kê | 3 seed, 8 so sánh | 5 seed, 10 so sánh đăng ký trước |
| Bộ dữ liệu | H&M | H&M, kiểm chứng trên Amazon Beauty |
| Độ tin cậy | Tập kiểm thử xem nhiều lần | Mẫu kiểm định độc lập, mở tập kiểm thử một lần, khoá bằng mã băm mã nguồn |
| Kết quả | Mô hình lai không hơn đối chứng nào | NeuMF-F hơn 7/9 đối chứng trên H&M; đặc trưng có ích trên cả hai bộ |
