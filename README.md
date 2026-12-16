# Phân nhóm khách hàng và dự đoán mua lại

**Dữ liệu:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI, CC BY 4.0), giao dịch thật của một cửa hàng ở Anh, 12/2009 đến 12/2011. Sau khi bỏ hóa đơn hủy, dòng trùng, dòng thiếu mã khách: 776.577 dòng, 5.852 khách.

## 1. Phân nhóm bằng K-means trên RFM

| Nhóm | Số khách | Lần mua cuối (trung vị) | Số đơn | % khách | % doanh thu |
|---|---|---|---|---|---|
| Trung thành | 1.110 | 15 ngày | 13 | 19,0 | 71,6 |
| Từng mua nhiều, đang rời đi | 1.468 | 157 ngày | 5 | 25,1 | 18,5 |
| Mới hoặc mua ít, còn hoạt động | 1.220 | 23 ngày | 3 | 20,8 | 5,9 |
| Đã rời đi | 2.054 | 398 ngày | 1 | 35,1 | 4,1 |

Silhouette cao nhất ở k=2 (0,438) nhưng chỉ tách mua nhiều và mua ít; chọn k=4 (0,365), tốt nhất trong các k từ 3 đến 8.

## 2. Dự đoán khách có mua lại trong 90 ngày

Chia theo thời gian: học với mốc 13/06/2011, kiểm tra với mốc 11/09/2011. Đặc trưng chỉ lấy từ trước mốc để không lộ thông tin tương lai.

| Mô hình | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 |
|---|---|---|---|---|
| Quy tắc: mua trong 90 ngày qua | | 0,763 | 0,686 | **0,627** |
| Logistic Regression | 0,820 | 0,791 | 0,762 | 0,556 |
| Random Forest | 0,827 | 0,794 | 0,772 | 0,556 |
| **Gradient Boosting (được chọn)** | **0,828** | **0,800** | **0,774** | 0,556 |

**Nhận xét**
- Chọn 20% khách có điểm cao nhất thì 84% mua lại thật, so với 44% nếu chọn ngẫu nhiên.
- Quy tắc đơn giản có F1 cao hơn ở ngưỡng 0,5: tỷ lệ mua lại tăng từ 32% (train) lên 44% (test) do mùa cuối năm, nên ngưỡng 0,5 quá chặt. Mô hình có ích để xếp hạng khách; muốn phân loại thì phải chỉnh ngưỡng.
- Đặc trưng quan trọng nhất là số ngày từ lần mua cuối.

**Chạy:** `pip install -r requirements.txt`, `python analyze.py`, `pytest`

**Ghi chú:** dự án có dùng Claude Code hỗ trợ viết mã.
