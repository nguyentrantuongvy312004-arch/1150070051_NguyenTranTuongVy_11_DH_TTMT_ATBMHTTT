"""Phần dùng chung: tải dữ liệu, làm sạch, chia tập, hàm đo kết quả."""
import zipfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

URL_ZIP = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
GOC = Path(__file__).resolve().parent.parent      # thư mục gốc của đồ án, nên chạy từ đâu cũng đúng đường dẫn
DATA, HINH, OUT = GOC / "data", GOC / "hinhanh", GOC / "ketqua"   # dữ liệu, hình (.png), bảng và mô hình
for thu_muc in (DATA, HINH, OUT):
    thu_muc.mkdir(exist_ok=True)
CSV, ZIP = DATA / "PhiUSIIL_Phishing_URL_Dataset.csv", DATA / "phiusiil.zip"
XANH, CAM, XAM = "#257de0", "#f47230", "#6b6b6b"   # xanh = hợp lệ, cam = lừa đảo
TEXT = ["FILENAME", "URL", "Domain", "TLD", "Title"]
SHORTCUT = ["URLSimilarityIndex", "LineOfCode", "IsHTTPS"]   # cột "lối tắt" tìm được ở Bước 4
SEED = 42


def load_data():
    """Giải nén (tải về nếu chưa có) và làm sạch PhiUSIIL. Trả về df, bộ đặc trưng A, B và nhóm đặc trưng chỉ-URL."""
    if not CSV.exists():
        if not ZIP.exists():
            print("Đang tải dữ liệu từ UCI (15 MB)...")
            urllib.request.urlretrieve(URL_ZIP, ZIP)
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(DATA)
    df = pd.read_csv(CSV, encoding_errors="replace")
    df = df.drop_duplicates(subset="URL", keep="first").reset_index(drop=True)
    df["y"] = 1 - df["label"]          # đổi lại cho dễ hiểu: y = 1 là LỪA ĐẢO, 0 là hợp lệ
    feat_a = [c for c in df.columns if c not in TEXT + ["label", "y"]]
    feat_b = [c for c in feat_a if c not in SHORTCUT]
    # đặc trưng chỉ tính từ chuỗi URL (không cần tải trang) - dùng cho mô hình của Sahingoz
    feat_url = [c for c in feat_b if c.startswith(("URL", "Domain", "IsDomainIP", "TLD", "CharCont", "NoOfSubDomain",
                "HasObfuscation", "NoOfObfuscated", "Obfuscation", "NoOfLetters", "LetterRatio", "NoOfDegits",
                "DegitRatio", "NoOfEquals", "NoOfQMark", "NoOfAmpersand", "NoOfOtherSpecial", "SpacialChar"))]
    return df, feat_a, feat_b, feat_url


def split(df):
    """Chia 80% huấn luyện / 20% kiểm tra, giữ tỉ lệ nhãn, cố định random_state để lặp lại được."""
    return train_test_split(df, test_size=0.2, stratify=df["y"], random_state=SEED)


def danh_gia(y_true, p, t_ms=None):
    """Các thước đo, coi lừa đảo là lớp dương. p = xác suất lừa đảo."""
    y_pred = (np.asarray(p) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    r = dict(accuracy=accuracy_score(y_true, y_pred), precision=precision_score(y_true, y_pred, zero_division=0),
             recall=recall_score(y_true, y_pred), f1=f1_score(y_true, y_pred), auc=roc_auc_score(y_true, p),
             FPR_bao_nham=fp / (fp + tn), FNR_bo_sot=fn / (fn + tp), TP=tp, FP=fp, TN=tn, FN=fn)
    if t_ms is not None:
        r["ms_moi_url"] = t_ms
    return r
