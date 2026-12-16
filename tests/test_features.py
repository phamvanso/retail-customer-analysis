import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from features import rfm, will_buy

CUT = pd.Timestamp("2011-06-01")
DF = pd.DataFrame({
    "customer": [1, 1, 1, 2],
    "Invoice": ["a", "a", "b", "c"],
    "StockCode": ["x", "y", "x", "x"],
    "date": pd.to_datetime(["2011-05-01", "2011-05-01", "2011-07-01", "2011-01-01"]),
    "amount": [10.0, 5.0, 999.0, 7.0],
})


def test_features_ignore_everything_after_the_cutoff():
    t = rfm(DF, CUT)
    assert t.loc[1, "monetary"] == 15 and t.loc[1, "frequency"] == 1
    assert t.loc[1, "recency"] == 31


def test_label_only_looks_inside_the_window():
    y = will_buy(DF, rfm(DF, CUT).index, CUT, 90)
    assert y.to_dict() == {1: 1, 2: 0}
    assert will_buy(DF, y.index, CUT, 10).to_dict() == {1: 0, 2: 0}
