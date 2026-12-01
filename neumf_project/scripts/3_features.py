"""Dựng cache đặc trưng cho giao thức v2 (chạy một lần, khoảng 2–3 phút; không đụng nhãn kiểm thử nào):

python scripts/3_features.py
python run.py amazon-data          # Amazon Beauty (NEUMF_CONFIG=configs/amazon.yaml), kèm 2_prepare.py"""
from __future__ import annotations

import argparse
import time

import pandas as pd

import common as V
from src.data_pipeline.features import (build_catalog, build_daily_sales, save_catalog,  # noqa: E402
                                        save_daily_sales)

PROJECT_ROOT = V.PROJECT_ROOT
RAW = PROJECT_ROOT / "data" / "raw" / "hm"
OUT = PROJECT_ROOT / "data" / "processed" / "hm"
CATALOG = OUT / "catalog_v2.npz"
SALES = OUT / "daily_sales_v2.npz"
ARTICLES = OUT / "articles.csv.gz"
CUSTOMERS = OUT / "customers.csv.gz"
ARTICLE_COLUMNS = ["article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
                   "index_group_name", "colour_group_name", "detail_desc"]
CUSTOMER_COLUMNS = ["customer_id", "age", "club_member_status", "fashion_news_frequency", "FN", "Active"]


def save_raw_subsets() -> None:
    """Chép phần articles.csv và customers.csv mà mô hình và demo cần sang data/processed/hm/, để sau bước này không
    còn đọc data/raw/hm/: thông tin sản phẩm (cột hiển thị) và thông tin khách của hai mẫu."""
    pd.read_csv(RAW / "articles.csv", dtype={"article_id": "string"}, usecols=ARTICLE_COLUMNS).to_csv(ARTICLES,
                                                                                                    index=False)
    cust = pd.read_csv(RAW / "customers.csv", dtype={"customer_id": "string"}, usecols=CUSTOMER_COLUMNS)
    if len(cust) < 1_200_000:
        raise SystemExit(f"customers.csv chỉ có {len(cust):,} khách — bản đầy đủ có 1.371.980 (có thể đã bị Excel cắt)")
    ids = set()
    for p in V.CFG["samples"].values():
        ids.update(pd.read_csv(PROJECT_ROOT / p, usecols=["customer_id"], dtype="string")["customer_id"])
    cust[cust["customer_id"].isin(ids)].to_csv(CUSTOMERS, index=False)
    print(f"đã ghi {ARTICLES.name}, {CUSTOMERS.name} ({cust['customer_id'].isin(ids).sum():,} khách của hai mẫu)")


def build_amazon(text_dim: int, t0: float) -> None:
    from src.data_pipeline.adapters.amazon import build_features

    f = V.CFG["features"]
    cat, ds, info = build_features(PROJECT_ROOT / V.CFG["samples"]["dev"], PROJECT_ROOT / f["meta"], V.CFG["day0"],
                                   text_dim=text_dim)
    out = PROJECT_ROOT / f["catalog"]
    out.parent.mkdir(parents=True, exist_ok=True)
    save_catalog(cat, out)
    save_daily_sales(ds, PROJECT_ROOT / f["sales"])
    info.to_csv(PROJECT_ROOT / f["items"], index=True)
    known = {c: int((cat.cats[:, k] > 0).sum()) for k, c in enumerate(("thương hiệu", "danh mục 1", "danh mục 2",
                                                                        "danh mục 3", "giá"))}
    print(f"catalog Amazon: {len(cat.article_ids):,} sản phẩm, có " + ", ".join(f"{c} {n:,}" for c, n in known.items())
          + f"; văn bản {cat.text.shape[1]} chiều | đánh giá: {ds.counts.sum():,} trong {ds.n_days} ngày tính từ "
          f"{V.CFG['day0']} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-dim", type=int, default=64)
    ap.add_argument("--subsets-only", action="store_true",
                    help="chỉ ghi articles.csv.gz, customers.csv.gz (không dựng lại catalog và doanh số)")
    args = ap.parse_args()
    t0 = time.time()
    if V.DATASET == "amazon":
        build_amazon(args.text_dim, t0)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    save_raw_subsets()
    if args.subsets_only:
        return
    cat = build_catalog(RAW / "articles.csv", text_dim=args.text_dim)
    save_catalog(cat, CATALOG)
    print(f"catalog: {len(cat.article_ids):,} sản phẩm, {len(cat.cardinalities)} thuộc tính, văn bản "
          f"{cat.text.shape[1]} chiều ({time.time() - t0:.0f}s)", flush=True)
    ds = build_daily_sales(RAW / "transactions_train.csv", cat)
    save_daily_sales(ds, SALES)
    sold = int((ds.first_day < ds.n_days).sum())
    print(f"doanh số: {ds.counts.sum():,} giao dịch, {ds.n_days} ngày, {sold:,} sản phẩm từng bán, "
          f"{ds.counts.nnz:,} cặp (sản phẩm, ngày) ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
