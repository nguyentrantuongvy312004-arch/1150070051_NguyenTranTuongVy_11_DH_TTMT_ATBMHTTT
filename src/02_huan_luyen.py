"""Bước 5: kiến trúc mô hình stacking, huấn luyện trên bộ A và B, đường cong huấn luyện.
Chạy: python src/02_huan_luyen.py   (khoảng 5-10 phút)"""
import time, warnings, joblib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from common import *
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})


def tao_mo_hinh(inner_cv=5):
    """MÔ HÌNH CỦA NHÓM: stacking 2 tầng.
    Tầng 1: Random Forest + XGBoost + LightGBM (3 kiểu học khác nhau bù lỗi cho nhau).
    Tầng 2: Logistic Regression học cách kết hợp xác suất của tầng 1."""
    tang1 = [
        ("rf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)),
        ("xgb", XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, subsample=0.8,
                              colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=SEED)),
        ("lgbm", LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=SEED)),
    ]
    return StackingClassifier(tang1, final_estimator=LogisticRegression(max_iter=1000),
                              cv=StratifiedKFold(inner_cv, shuffle=True, random_state=SEED),
                              stack_method="predict_proba")


def ve_kien_truc():
    fig, ax = plt.subplots(figsize=(8, 4.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.4, 6)
    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
    def mui_ten(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#333"))
    box(0.1, 2.4, 1.9, 1.2, "URL + trang web\n50 đặc trưng (bộ A)\nhoặc 47 (bộ B)", "#eef4fc")
    for t, y in [("Random Forest\n200 cây", 4.4), ("XGBoost\n400 cây, sâu 6", 2.5), ("LightGBM\n400 cây, 63 lá", 0.6)]:
        box(3.2, y, 2.1, 1.0, t, "#dbe9fa"); mui_ten(2.05, 3.0, 3.15, y + 0.5); mui_ten(5.35, y + 0.5, 6.45, 3.0)
    box(6.5, 2.4, 1.6, 1.2, "Logistic\nRegression\n(tầng 2)", "#fde3d4")
    box(8.6, 2.4, 1.3, 1.2, "Xác suất\nlừa đảo\n+ lý do (SHAP)", "#f6f6f6"); mui_ten(8.15, 3.0, 8.55, 3.0)
    ax.text(4.25, 5.7, "Tầng 1: 3 mô hình cơ sở", ha="center", fontsize=9, weight="bold")
    ax.text(7.3, 4.0, "Tầng 2: mô hình meta", ha="center", fontsize=9, weight="bold")
    ax.text(5.0, -0.3, "Tầng 2 học từ dự đoán out-of-fold (5-fold) của tầng 1 để không học vẹt",
            ha="center", fontsize=8, color=XAM)
    fig.savefig(f"{HINH}/h6_kien_truc.png", bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    df, FEAT_A, FEAT_B, _ = load_data()
    train, test = split(df)
    ve_kien_truc()

    # 1) Huấn luyện mô hình cuối cùng trên toàn bộ tập train, đánh giá trên test
    kq = []
    for ten, feats in [("A", FEAT_A), ("B", FEAT_B)]:
        m = tao_mo_hinh(); t0 = time.time(); m.fit(train[feats], train.y); t_fit = time.time() - t0
        t0 = time.time(); p = m.predict_proba(test[feats])[:, 1]; t_ms = (time.time() - t0) / len(test) * 1000
        kq.append(dict(bo_dac_trung=ten, so_cot=len(feats), giay_huan_luyen=round(t_fit, 1),
                       trong_so_tang2_rf_xgb_lgbm=str(np.round(m.final_estimator_.coef_[0], 2)), **danh_gia(test.y, p, t_ms)))
        joblib.dump((m, feats), f"{OUT}/mo_hinh_stacking_{ten}.joblib", compress=3)
        print(f"Bộ {ten}: xong sau {t_fit:.0f} giây")
    pd.DataFrame(kq).round(5).to_csv(f"{OUT}/bang_huan_luyen_stacking.csv", index=False)
    print(pd.DataFrame(kq).round(5).T)

    # 2) Đường cong huấn luyện: log-loss theo số cây của 2 mô hình boosting (bộ B)
    tr, va = train_test_split(train, test_size=0.15, stratify=train.y, random_state=1)
    xgb = tao_mo_hinh().estimators[1][1].fit(tr[FEAT_B], tr.y, eval_set=[(tr[FEAT_B], tr.y), (va[FEAT_B], va.y)], verbose=False)
    lgb = tao_mo_hinh().estimators[2][1].fit(tr[FEAT_B], tr.y, eval_set=[(tr[FEAT_B], tr.y), (va[FEAT_B], va.y)],
                                             eval_metric="binary_logloss")
    ex, el = xgb.evals_result(), list(lgb.evals_result_.values())
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, (ten, a, b) in zip(axs, [("XGBoost", ex["validation_0"]["logloss"], ex["validation_1"]["logloss"]),
                                     ("LightGBM", el[0]["binary_logloss"], el[1]["binary_logloss"])]):
        ax.plot(a, color=XANH, lw=2, label="Tập huấn luyện"); ax.plot(b, color=CAM, lw=2, label="Tập kiểm định")
        ax.set_yscale("log"); ax.set_xlabel("Số cây"); ax.set_title(ten, fontsize=10)
    axs[0].set_ylabel("Log-loss (thấp = tốt, thang log)"); axs[1].legend(frameon=False)
    fig.suptitle("Đường cong huấn luyện trên bộ B", fontsize=10); fig.tight_layout()
    fig.savefig(f"{HINH}/h7_duong_cong_boosting.png"); plt.close()
    pd.DataFrame({"so_cay": range(1, 401), "xgb_train": ex["validation_0"]["logloss"], "xgb_val": ex["validation_1"]["logloss"],
                  "lgbm_train": el[0]["binary_logloss"], "lgbm_val": el[1]["binary_logloss"]}).to_csv(
        f"{OUT}/bang_duong_cong_boosting.csv", index=False)

    # 3) Learning curve: F1 theo số lượng dữ liệu huấn luyện (LightGBM, bộ B, 5-fold)
    sizes, s_tr, s_va = learning_curve(
        LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=SEED),
        train[FEAT_B], train.y, train_sizes=[0.01, 0.03, 0.1, 0.3, 1.0],
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="f1", n_jobs=1)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for s, c, n in [(s_tr, XANH, "Huấn luyện"), (s_va, CAM, "Kiểm định chéo")]:
        ax.plot(sizes, s.mean(1), "o-", color=c, lw=2, ms=6, label=n)
        ax.fill_between(sizes, s.mean(1) - s.std(1), s.mean(1) + s.std(1), color=c, alpha=0.15)
    ax.set_xscale("log"); ax.set_xlabel("Số URL huấn luyện (thang log)"); ax.set_ylabel("F1")
    ax.set_title("Learning curve (LightGBM, bộ B)", fontsize=10); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{HINH}/h8_learning_curve.png"); plt.close()
    lc = pd.DataFrame({"so_url": sizes, "f1_train": s_tr.mean(1), "f1_cv": s_va.mean(1), "lech_chuan_cv": s_va.std(1)})
    lc.round(5).to_csv(f"{OUT}/bang_learning_curve.csv", index=False); print(lc.round(4))
