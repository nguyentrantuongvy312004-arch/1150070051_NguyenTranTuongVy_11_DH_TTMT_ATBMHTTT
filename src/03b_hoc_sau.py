"""Bước 6 (phần 2): cài lại các mô hình HỌC SÂU đọc trực tiếp chuỗi URL.
Học sâu tốn thời gian nên chỉ huấn luyện 1 lần trên train, đánh giá trên test (không làm 10-fold).
Bộ B: bỏ phần "http://"/"https://" ở đầu URL, vì đó chính là lối tắt IsHTTPS.
Chạy: python src/03b_hoc_sau.py   (khoảng 10-15 phút trên CPU)"""
import os, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras import layers, Model, Input
from sklearn.preprocessing import StandardScaler
from common import *
tf.random.set_seed(SEED); np.random.seed(SEED)
MAXLEN, EPOCHS, BATCH = 120, 3, 512
N_TRAIN = 60000   # cho nhanh: học sâu chỉ huấn luyện trên 60 nghìn URL lấy ngẫu nhiên từ tập train


def ma_hoa(urls, vocab):
    """Biến mỗi URL thành dãy số: mỗi ký tự -> một mã, cắt/đệm cho đủ MAXLEN ký tự."""
    X = np.zeros((len(urls), MAXLEN), dtype="int32")
    for i, u in enumerate(urls):
        ids = [vocab.get(ch, 1) for ch in u[:MAXLEN]]
        X[i, :len(ids)] = ids
    return X


def lstm_bahnsen(V):          # Bahnsen và cs. 2017: embedding ký tự + LSTM
    x = Input((MAXLEN,)); h = layers.Embedding(V, 64, mask_zero=True)(x); h = layers.LSTM(64)(h)  # mask_zero: bỏ qua phần đệm 0 ở cuối URL
    return Model(x, layers.Dense(1, activation="sigmoid")(h))


def cnn_aljofey(V):           # Aljofey và cs. 2020: CNN mức ký tự nhiều lớp tích chập
    x = Input((MAXLEN,)); h = layers.Embedding(V, 64)(x)
    for f in (128, 128, 64):
        h = layers.Conv1D(f, 3, activation="relu", padding="same")(h); h = layers.MaxPooling1D(2)(h)
    h = layers.GlobalMaxPooling1D()(h); h = layers.Dropout(0.3)(layers.Dense(64, activation="relu")(h))
    return Model(x, layers.Dense(1, activation="sigmoid")(h))


def cnn_wei(V):               # Wei và cs. 2020: CNN gọn nhẹ (chạy được trên điện thoại)
    x = Input((MAXLEN,)); h = layers.Embedding(V, 32)(x)
    h = layers.GlobalMaxPooling1D()(layers.Conv1D(64, 5, activation="relu")(h))
    return Model(x, layers.Dense(1, activation="sigmoid")(h))


def dnn_lstm_ozcan(V, n_feat):  # Ozcan và cs. 2021: lai LSTM (ký tự) + DNN (đặc trưng)
    x1, x2 = Input((MAXLEN,)), Input((n_feat,))
    h1 = layers.LSTM(64)(layers.Embedding(V, 64, mask_zero=True)(x1))
    h2 = layers.Dense(64, activation="relu")(layers.Dense(128, activation="relu")(x2))
    h = layers.Dense(64, activation="relu")(layers.Concatenate()([h1, h2]))
    return Model([x1, x2], layers.Dense(1, activation="sigmoid")(h))


if __name__ == "__main__":
    df, FEAT_A, FEAT_B, _ = load_data()
    train, test = split(df)
    train = train.sample(N_TRAIN, random_state=SEED)
    models = [("LSTM ký tự", "Bahnsen và cs. 2017", lstm_bahnsen), ("CNN ký tự", "Aljofey và cs. 2020", cnn_aljofey),
              ("CNN gọn nhẹ", "Wei và cs. 2020", cnn_wei), ("Lai DNN-LSTM", "Ozcan và cs. 2021", dnn_lstm_ozcan)]
    rows, hist_rows, xac_suat = [], [], {}
    for ten_bo, feats in [("A", FEAT_A), ("B", FEAT_B)]:
        bo_scheme = (lambda s: s.str.replace(r"^https?://", "", regex=True)) if ten_bo == "B" else (lambda s: s)
        u_tr, u_te = bo_scheme(train.URL), bo_scheme(test.URL)
        chars = sorted(set("".join(u_tr)))
        vocab = {c: i + 2 for i, c in enumerate(chars)}      # 0 = đệm, 1 = ký tự lạ
        Xtr, Xte = ma_hoa(u_tr, vocab), ma_hoa(u_te, vocab)
        sc = StandardScaler().fit(train[feats]); Ftr, Fte = sc.transform(train[feats]), sc.transform(test[feats])
        for ten, bai, build in models:
            lai = ten.startswith("Lai")
            m = build(len(vocab) + 2, len(feats)) if lai else build(len(vocab) + 2)
            m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
            t0 = time.time()
            h = m.fit([Xtr, Ftr] if lai else Xtr, train.y.values, epochs=EPOCHS, batch_size=BATCH,
                      validation_split=0.1, verbose=2)
            t_fit = time.time() - t0
            for e in range(EPOCHS):
                hist_rows.append(dict(bo=ten_bo, mo_hinh=ten, epoch=e + 1, **{k: v[e] for k, v in h.history.items()}))
            t1 = time.time(); p = m.predict([Xte, Fte] if lai else Xte, batch_size=2048, verbose=0).ravel()
            t_ms = (time.time() - t1) / len(test) * 1000
            xac_suat[(ten_bo, ten)] = p
            rows.append(dict(bo=ten_bo, mo_hinh=ten, bai=bai, so_cot=len(feats) if lai else 0,
                             giay_huan_luyen=round(t_fit), **danh_gia(test.y, p, t_ms)))
            print(f"[{ten_bo}] {ten:15s} F1 test = {rows[-1]['f1']:.5f} ({t_fit:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/bang_test_hoc_sau.csv", index=False)
            pd.DataFrame(hist_rows).to_csv(f"{OUT}/bang_lich_su_hoc_sau.csv", index=False)
            pd.to_pickle(xac_suat, f"{OUT}/xac_suat_test_hoc_sau.pkl")
