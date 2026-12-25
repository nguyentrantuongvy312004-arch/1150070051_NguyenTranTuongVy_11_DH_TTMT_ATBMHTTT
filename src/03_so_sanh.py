"""Bước 6 (phần 1): cài lại mô hình học máy của các bài đã khảo sát, so với mô hình của nhóm
bằng kiểm định chéo 10-fold trên tập train (bộ A và B), rồi đánh giá trên tập test.
Chạy: python src/03_so_sanh.py   (khoảng 20-30 phút trên máy 4 nhân)"""
import time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.linear_model import SGDClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from common import *
from importlib import import_module
tao_mo_hinh = import_module("02_huan_luyen").tao_mo_hinh
warnings.filterwarnings("ignore")

# Mỗi mô hình: (tên hiển thị, bài báo, hàm tạo, nhóm đặc trưng dùng). Đây là bản CÀI LẠI GẦN ĐÚNG theo
# mô tả trong bài, không phải code gốc của tác giả.
def mo_hinh_so_sanh():
    return [
        ("SSNN (MLP tự điều chỉnh)", "Mohammad và cs. 2014",
         lambda: make_pipeline(StandardScaler(), MLPClassifier((64,), learning_rate="adaptive", early_stopping=True,
                                                               max_iter=100, random_state=SEED)), "all"),
        ("RF đặc trưng heuristic", "Rao & Pais 2018",
         lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED), "all"),
        ("RF đặc trưng NLP của URL", "Sahingoz và cs. 2019",
         lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED), "url"),
        ("OFS-NN (chọn đặc trưng + MLP)", "Zhu và cs. 2019",
         lambda: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=20),
                               MLPClassifier((64, 32), early_stopping=True, max_iter=100, random_state=SEED)), "all"),
        ("Bagging-ExtraTrees (BET)", "Alsariera và cs. 2020",
         lambda: BaggingClassifier(ExtraTreesClassifier(n_estimators=30, random_state=SEED), n_estimators=10,
                                   n_jobs=-1, random_state=SEED), "all"),
        ("Lọc đặc trưng + RF", "Hannousse & Yahiouche 2021",
         lambda: make_pipeline(SelectKBest(f_classif, k=30),
                               RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)), "all"),
        ("Học tăng dần (SGD)", "Prasad & Chandra 2024",
         lambda: make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=SEED)), "all"),
        ("XGBoost đơn lẻ", "(so sánh nội bộ)",
         lambda: XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                               eval_metric="logloss", n_jobs=-1, random_state=SEED), "all"),
        ("LightGBM đơn lẻ", "(so sánh nội bộ)",
         lambda: LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, verbose=-1, random_state=SEED), "all"),
        ("Stacking (nhóm đề xuất)", "Nhóm",
         lambda: tao_mo_hinh(inner_cv=3), "all"),
    ]


if __name__ == "__main__":
    df, FEAT_A, FEAT_B, FEAT_URL = load_data()
    train, test = split(df)
    bo = {"A": FEAT_A, "B": FEAT_B}
    # cho nhanh: kiểm định chéo 10-fold trên mẫu 25% của tập train (~47 nghìn URL, giữ tỉ lệ nhãn)
    cv_set = train.groupby("y", group_keys=False).sample(frac=0.25, random_state=SEED)
    folds = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(cv_set, cv_set.y))
    cv_rows, test_rows, xac_suat = [], [], {}
    for ten_bo, feats_bo in bo.items():
        for ten, bai, tao, nhom in mo_hinh_so_sanh():
            feats = feats_bo if nhom == "all" else FEAT_URL
            t0 = time.time()
            for k, (i_tr, i_va) in enumerate(folds):          # 10-fold trên tập train
                m = tao().fit(cv_set.iloc[i_tr][feats], cv_set.y.iloc[i_tr])
                p = m.predict_proba(cv_set.iloc[i_va][feats])[:, 1]
                cv_rows.append(dict(bo=ten_bo, mo_hinh=ten, bai=bai, fold=k, **danh_gia(cv_set.y.iloc[i_va], p)))
            m = tao().fit(train[feats], train.y)                 # huấn luyện lại trên toàn train -> test
            t1 = time.time(); p = m.predict_proba(test[feats])[:, 1]; t_ms = (time.time() - t1) / len(test) * 1000
            xac_suat[(ten_bo, ten)] = p
            test_rows.append(dict(bo=ten_bo, mo_hinh=ten, bai=bai, so_cot=len(feats), **danh_gia(test.y, p, t_ms)))
            print(f"[{ten_bo}] {ten:32s} xong sau {time.time()-t0:5.0f}s | F1 test = {test_rows[-1]['f1']:.5f}", flush=True)
            pd.DataFrame(cv_rows).to_csv(f"{OUT}/bang_cv10_ml.csv", index=False)
            pd.DataFrame(test_rows).to_csv(f"{OUT}/bang_test_ml.csv", index=False)
            pd.to_pickle(xac_suat, f"{OUT}/xac_suat_test_ml.pkl")
    print("Xong. Chạy tiếp: python src/03b_hoc_sau.py rồi python src/04_thong_ke.py")
