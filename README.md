# 📈 BB + SMA v3 — Web App Tối ưu hóa Danh mục Đầu tư (Streamlit)

Ứng dụng web tương tác được xây dựng bằng **Streamlit** dựa trên notebook **`BB_SMA_v3_Colab_FINAL (1).ipynb`** và bộ dữ liệu **`HOSE_2020_2023.csv`**.

Hệ thống thực hiện trọn bộ quy trình giao dịch định lượng:
- Lọc cổ phiếu theo tín hiệu **Bollinger Bands (`%B`)** kết hợp xu hướng **SMA Crossover / Spread**.
- Áp dụng **Bộ lọc xu hướng thị trường chung (Market Regime Filter)** dựa trên chỉ số Equal-Weight toàn rổ và đường `SMA 200` (hoặc `SMA 100` / tùy chỉnh).
- Tối ưu tỷ trọng danh mục **Minimum Variance** bằng ma trận hiệp phương sai co rút **Ledoit-Wolf Shrinkage** (`scipy.optimize.minimize` — `SLSQP`).
- Mô phỏng **Backtest tái cân bằng hàng tháng (T+1 Open)**, kiểm tra thanh khoản (`Volume = 0` / thiếu giá `Open`), và giải chính xác phí giao dịch hai chiều bằng `brentq`.
- **Grid Search** trên tập **Train (In-Sample)** (chế độ nhanh 16 tổ hợp hoặc đầy đủ 128 tổ hợp).
- **Kiểm thử ràng buộc tự động (Assert Tests)** và xuất báo cáo **Excel đa sheet** (`.xlsx`) + **JSON cấu hình**.

---

## ✨ Tính năng chính

| Tab | Chức năng |
|---|---|
| **📊 Tổng quan & So sánh** | KPI Train/Test, biểu đồ đường cong tài sản (Base 100) & Drawdown tương tác (Plotly), bảng so sánh 4 phương án (`v3 + bộ lọc (MV)`, `v3 không lọc (MV)`, `v3 + bộ lọc (EW)`, `Chỉ số EW Toàn rổ`), chỉ tiêu bổ sung (Sortino, Calmar, Win Rate), bản đồ nhiệt lợi nhuận theo tháng. |
| **📈 Tín hiệu & Cổ phiếu** | Biểu đồ trạng thái Market Regime (`RISK-ON` / `RISK-OFF`), danh sách Top cổ phiếu đạt tín hiệu mua mới nhất kèm tỷ trọng MV, biểu đồ kỹ thuật từng mã (Close, Bollinger Bands, SMA Fast/Slow, `%B`). |
| **💼 Danh mục & Tái cân bằng** | Cơ cấu danh mục kỳ gần nhất (biểu đồ Donut), công cụ mô phỏng phân bổ vốn thực tế, biểu đồ cột chồng biến động tỷ trọng theo thời gian và nhật ký tái cân bằng toàn lịch sử. |
| **🔍 Tối ưu Grid Search** | Quét 16 tổ hợp (nhanh) hoặc 128 tổ hợp (đầy đủ) trên tập Train, hiển thị Top 10 cấu hình tốt nhất, biểu đồ phân tán Sharpe vs Max Drawdown, nút áp dụng ngay cấu hình Top #1. |
| **🔄 So sánh Bộ lọc Regime** | Thử nghiệm độ nhạy bộ lọc thị trường (ví dụ: `SMA 200` vs `SMA 100` vs không lọc) giống phần mở rộng trong notebook. |
| **🧪 Kiểm thử & Xuất báo cáo** | Chạy bộ Assert Tests tự động, kiểm tra chất lượng dữ liệu đầu vào, tải về **`BB_SMA_Portfolio_Results.xlsx`** (đa sheet) và **`strategy_config.json`**. |

---

## 📂 Cấu trúc thư mục GitHub đề xuất

Khi tải lên GitHub để deploy lên Streamlit Community Cloud, bạn nên đặt các file như sau:

```text
APP-TRADING-G2/
├── app.py                   # Mã nguồn chính của web app Streamlit
├── requirements.txt         # Danh sách thư viện Python cần thiết
├── README.md                # Tài liệu hướng dẫn sử dụng & deploy
└── HOSE_2020_2023.csv       # (Tùy chọn) Dữ liệu mẫu để app tự nạp sẵn khi mở
```

> **Lưu ý:** Nếu bạn **không** muốn đưa `HOSE_2020_2023.csv` lên GitHub, ứng dụng vẫn hoạt động bình thường nhờ nút **Tải lên file dữ liệu giá (.csv)** ở thanh Sidebar bên trái. Ngoài ra app còn hỗ trợ tải thêm file **Universe lịch sử (Membership)** gồm 2 cột `date, ticker` để hạn chế Survivorship Bias.

---

## 💻 Chạy ứng dụng trên máy local

1. **Cài đặt Python** (khuyến nghị Python 3.10 hoặc 3.11+).
2. **Mở Terminal / PowerShell** tại thư mục dự án và cài thư viện:
   ```bash
   pip install -r requirements.txt
   ```
3. **Khởi chạy Streamlit**:
   ```bash
   streamlit run app.py
   ```
4. Trình duyệt sẽ tự động mở tại địa chỉ `http://localhost:8501`.

---

## 🚀 Hướng dẫn tải lên GitHub & Deploy trên Streamlit Community Cloud

### Bước 1: Tạo Repository trên GitHub
1. Đăng nhập [GitHub](https://github.com) → nhấn **New repository**.
2. Đặt tên repo (ví dụ: `bb-sma-portfolio-optimizer`), chọn **Public** (hoặc Private nếu tài khoản Streamlit hỗ trợ), nhấn **Create repository**.
3. Chọn **Add file → Upload files**, kéo thả các file sau vào:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `HOSE_2020_2023.csv` *(khuyến nghị tải kèm để app chạy ngay mà không cần upload tay — dung lượng ~7.6 MB, nằm dưới giới hạn 25 MB upload qua trình duyệt và 100 MB của GitHub)*
4. Nhấn **Commit changes**.

### Bước 2: Deploy trên Streamlit Community Cloud (Miễn phí)
1. Truy cập [share.streamlit.io](https://share.streamlit.io) và đăng nhập bằng tài khoản **GitHub**.
2. Nhấn **Create app** → chọn **Yep, I have an app**.
3. Điền thông tin:
   - **Repository:** `<tên-user-github>/bb-sma-portfolio-optimizer`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Nhấn **Deploy!** và chờ khoảng 1–2 phút để hệ thống cài đặt thư viện từ `requirements.txt`.
5. Sau khi hoàn tất, bạn sẽ có một đường link công khai dạng `https://<ten-app>.streamlit.app` để chia sẻ và sử dụng trực tiếp!

---

## 📊 Cấu hình tối ưu tham chiếu từ Notebook

Kết quả Full Grid Search **128 tổ hợp** trên tập Train (`2020-01-02 → 2022-10-20`, 700 phiên) từ dữ liệu `HOSE_2020_2023.csv`:

```python
StrategyConfig(
    bb_period=14,
    bb_std=2.5,
    sma_fast=10,
    sma_slow=50,
    pctb_min=0.8,
    pctb_max=1.0,
    weight_bb=0.7,
    top_n=5,
    max_weight=0.25,
    lookback=126,
)
```

| Giai đoạn | Phương án | Return | CAGR | Volatility | Sharpe | MaxDrawdown |
|---|---|---:|---:|---:|---:|---:|
| Training (IS) | `v3 + bộ lọc (MV)` | +165.63% | +42.15% | 23.48% | **1.6168** | -21.68% |
| Training (IS) | `Chỉ số EW (Toàn rổ)` | +109.20% | +30.44% | 28.94% | 1.0651 | -49.51% |
| Testing (OOS) | `v3 + bộ lọc (MV)` | +2.29% | +1.92% | 19.29% | **0.1950** | -18.67% |
| Testing (OOS) | `Chỉ số EW (Toàn rổ)` | +35.03% | +28.69% | 31.60% | 0.9570 | -27.40% |

---

## 📌 Yêu cầu định dạng dữ liệu CSV

File CSV đầu vào cần tối thiểu các cột (không phân biệt chữ hoa/thường):
- `date`: ngày giao dịch (mặc định `%m/%d/%Y`, có thể chọn `auto`, `%Y-%m-%d`, hoặc `%d/%m/%Y` trong Sidebar).
- `ticker`: mã cổ phiếu (tự động chuyển in hoa & xóa khoảng trắng).
- `adj_open`, `adj_close` *(ưu tiên)* hoặc `open`, `close` *(tự động fallback nếu thiếu cột `adj_`)*.
- `volume` *(tùy chọn — nếu có sẽ bật kiểm tra chặn giao dịch khi `volume = 0`)*.

---

## ⚠️ Tuyên bố miễn trừ trách nhiệm

Ứng dụng này phục vụ mục đích **nghiên cứu, học tập và mô phỏng định lượng** trên dữ liệu lịch sử. Kết quả backtest trong quá khứ không đảm bảo hiệu suất trong tương lai và không cấu thành khuyến nghị đầu tư tài chính.
