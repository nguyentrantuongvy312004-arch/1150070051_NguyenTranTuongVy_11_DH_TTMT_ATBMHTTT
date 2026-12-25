# Phát hiện URL lừa đảo bằng mô hình Stacking có giải thích và cảnh báo minh bạch

Đồ án cuối kỳ môn An toàn bảo mật hệ thống thông tin.

- **Sinh viên:** Nguyễn Trần Tường Vy
- **MSSV:** 1150070051
- **Lớp:** 11_TTMT

## Giới thiệu

Đồ án xây dựng mô hình phát hiện URL lừa đảo (phishing) và nêu lý do cho mỗi cảnh báo.

- **Mô hình:** Stacking 2 tầng. Tầng 1 gồm Random Forest, XGBoost và LightGBM. Tầng 2 là Logistic Regression.
- **So sánh:** cài lại gần đúng 11 mô hình của các bài báo đã khảo sát, chạy trên cùng dữ liệu, có kiểm định thống kê.
- **Giải thích:** dùng SHAP để chỉ ra những đặc trưng khiến một URL bị cảnh báo.

## Cấu trúc thư mục

| Thư mục | Nội dung |
| --- | --- |
| `data/` | Dữ liệu PhiUSIIL (`phiusiil.zip`), code tự giải nén khi chạy |
| `src/` | Mã nguồn Python |
| `hinhanh/` | 12 hình kết quả (h1 đến h12) |
| `ketqua/` | Các bảng số liệu (`.csv`, mở bằng Excel) |
| `tailieu/` | Báo cáo Word và slide PowerPoint |
| `requirements.txt` | Danh sách thư viện cần cài |

## Dữ liệu

PhiUSIIL Phishing URL Dataset: 235.795 URL, gồm 134.850 URL hợp lệ và 100.945 URL lừa đảo.

- Nguồn: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- Bài báo: Prasad & Chandra (2024), https://doi.org/10.1016/j.cose.2023.103545

## Kết quả chính (tập kiểm tra 47.074 URL)

| Mô hình Stacking | F1 | Báo nhầm (FPR) | Bỏ sót (FNR) |
| --- | --- | --- | --- |
| Bộ A: đủ 50 đặc trưng | 100% | 0% | 0% |
| Bộ B: bỏ 3 đặc trưng "lối tắt" | 99,92% | 0,026% | 0,119% |

Bộ A đạt 100% vì dữ liệu có vài đặc trưng gần như lộ sẵn đáp án (chỉ một cột `URLSimilarityIndex` đã đúng 99,67%). Vì vậy bộ B phản ánh năng lực của mô hình sát hơn.

## Cách chạy (VS Code)

1. Cài Python 3.12 và VS Code. Trên Windows, khi cài Python nhớ tick ô "Add Python to PATH".
2. Trong VS Code chọn **File → Open Folder**, mở thư mục chứa file `README.md` này.
3. Mở **Terminal → New Terminal** và cài thư viện (chỉ làm một lần):

   Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Chạy lần lượt theo đúng thứ tự:

| Lệnh | Công việc | Thời gian (máy 4 nhân) |
| --- | --- | --- |
| `python src/01_du_lieu.py` | Tổng quan, làm sạch và trực quan hóa dữ liệu | 1 phút |
| `python src/02_huan_luyen.py` | Huấn luyện mô hình Stacking, đường cong huấn luyện | 10 phút |
| `python src/03_so_sanh.py` | So sánh 10 mô hình học máy, 10-fold | 20-30 phút |
| `python src/03b_hoc_sau.py` | So sánh 4 mô hình học sâu | 10-15 phút |
| `python src/04_thong_ke.py` | Kiểm định thống kê, biểu đồ so sánh, SHAP | 2 phút |

File `src/common.py` là phần dùng chung, không cần chạy riêng. Chạy lại sẽ ghi đè lên hình trong `hinhanh/` và bảng trong `ketqua/`. Số liệu có thể lệch rất nhỏ tùy máy và phiên bản thư viện, riêng nhóm học sâu có thể lệch nhiều hơn.

## Lỗi hay gặp

- `python is not recognized`: cài lại Python và tick "Add Python to PATH".
- `running scripts is disabled on this system` khi gõ lệnh activate: gõ `Set-ExecutionPolicy -Scope Process Bypass` rồi gõ lại lệnh activate.
- `ModuleNotFoundError`: chưa bật `.venv` hoặc chưa chạy `pip install -r requirements.txt`.
- `04_thong_ke.py` báo thiếu file: cần chạy xong 02, 03 và 03b trước.
