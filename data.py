"""Tải và làm sạch bộ dữ liệu Online Retail II (UCI, giấy phép CC BY 4.0)."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATA_DIR = Path(__file__).parent / "data"


def load_raw():
    cache = DATA_DIR / "raw.parquet"
    if not cache.exists():
        DATA_DIR.mkdir(exist_ok=True)
        archive = DATA_DIR / "online_retail_II.zip"
        if not archive.exists():
            archive.write_bytes(urllib.request.urlopen(URL, timeout=300).read())
        with zipfile.ZipFile(archive) as z:
            sheets = pd.read_excel(io.BytesIO(z.read(z.namelist()[0])), sheet_name=None,
                                   dtype={"Invoice": str, "StockCode": str, "Description": str})
        pd.concat(sheets.values()).to_parquet(cache, index=False)
    return pd.read_parquet(cache)


def clean(raw):
    """Giữ giao dịch mua hàng hợp lệ của khách có mã."""
    df = raw.rename(columns={"Customer ID": "customer", "InvoiceDate": "date"}).drop_duplicates()
    df = df[df.customer.notna()]
    df = df[~df.Invoice.str.startswith("C")]          # hóa đơn hủy
    df = df[(df.Quantity > 0) & (df.Price > 0)]
    df = df[df.StockCode.str.match(r"^\d{5}")]        # bỏ phí vận chuyển, điều chỉnh...
    return df.assign(customer=df.customer.astype(int), amount=df.Quantity * df.Price)
