"""Đặc trưng RFM của khách hàng, chỉ dùng dữ liệu trước một mốc thời gian."""
import pandas as pd

FEATURES = ["recency", "frequency", "monetary", "tenure", "avg_gap", "n_products", "orders_90d"]


def rfm(df, cutoff):
    past = df[df.date < cutoff]
    orders = past.groupby(["customer", "Invoice"]).date.min().reset_index()
    g, o = past.groupby("customer"), orders.groupby("customer")
    out = pd.DataFrame({
        "recency": (cutoff - g.date.max()).dt.days,
        "frequency": o.size(),
        "monetary": g.amount.sum(),
        "tenure": (cutoff - g.date.min()).dt.days,
        "n_products": g.StockCode.nunique(),
    })
    out["avg_gap"] = out.tenure / out.frequency
    recent = orders[orders.date >= cutoff - pd.Timedelta(days=90)]
    out["orders_90d"] = recent.groupby("customer").size().reindex(out.index, fill_value=0)
    return out[FEATURES]


def will_buy(df, customers, start, days=90):
    """Nhãn: khách có mua trong [start, start + days) hay không."""
    window = df[(df.date >= start) & (df.date < start + pd.Timedelta(days=days))]
    return pd.Series(customers.isin(window.customer.unique()).astype(int), index=customers)
